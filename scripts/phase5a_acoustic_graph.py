"""Phase 5A development-only acoustic event graph construction.

Predicted graphs are built from raw development waveforms and frozen, locally
cached AST outputs only. Provisional annotations are loaded after prediction
for evaluation and for a separately labelled oracle diagnostic graph. They are
never passed to the predicted graph builder or detector.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

try:
    from jsonschema import Draft7Validator
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("Phase 5A requires jsonschema") from exc

try:
    from scripts.phase2_common import jsonl_read, read_audio, sha256_file
    from scripts.phase3a_clap_baseline import DEFAULT_HF_CACHE, PROJECT, load_development_inputs
    from scripts.phase3b_audio_text_baselines import checkpoint_manifest, label_for
except ModuleNotFoundError:  # pragma: no cover
    from phase2_common import jsonl_read, read_audio, sha256_file
    from phase3a_clap_baseline import DEFAULT_HF_CACHE, PROJECT, load_development_inputs
    from phase3b_audio_text_baselines import checkpoint_manifest, label_for


SCHEMA_VERSION = "audioquest.acoustic_graph.v1"
TARGET_SPLIT = "development"
AST_MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
AST_MODEL_LICENSE = "BSD-3-Clause"
AST_MODEL_CARD_URL = "https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593"
AST_SNAPSHOT_CACHE_META = PROJECT / "tmp" / "phase3b_audio_text" / "audio_text_cache_meta.json"
GRAPH_SCHEMA_PATH = PROJECT / "schemas" / "audioquest_acoustic_graph_v1.schema.json"
COMP_ROOT = PROJECT / "datasets" / "processed" / "audioquest_comp_pilot"
DEFAULT_OUTPUT_ROOT = PROJECT / "tmp" / "phase5a_acoustic_graph"
DEFAULT_WINDOW_SECONDS = 5.0
DEFAULT_HOP_SECONDS = 2.5
DEFAULT_TOP_LABELS = 20
DEFAULT_SCORE_THRESHOLD = 0.10
DEFAULT_NMS_IOU = 0.50
DEFAULT_MAX_PROPOSALS_PER_CLASS = 8
DEFAULT_MATCHING_IOU = 0.30
DEFAULT_BATCH_SIZE = 8

PILOT_CLASSES = (
    "Alarm_bell_ringing",
    "Blender",
    "Cat",
    "Dishes",
    "Dog",
    "Electric_shaver_toothbrush",
    "Frying",
    "Running_water",
    "Speech",
    "Vacuum_cleaner",
)

# Conservative AudioSet-to-pilot mapping. Generic labels are intentionally not
# mapped when they do not establish the supported DESED class identity.
AUDIOSET_PATTERNS: dict[str, tuple[str, ...]] = {
    "Alarm_bell_ringing": ("alarm bell", "church bell", "bell ringing", "bell"),
    "Blender": ("blender",),
    "Cat": ("cat", "meow", "cat communication"),
    "Dishes": ("dishes", "dish", "pots and pans", "cutlery"),
    "Dog": ("dog", "bark", "dog communication"),
    "Electric_shaver_toothbrush": ("electric toothbrush", "electric shaver", "toothbrush"),
    "Frying": ("frying", "sizzle", "food sizzling"),
    "Running_water": ("running water", "water tap", "faucet", "water flowing"),
    "Speech": ("speech", "conversation", "talking", "narration"),
    "Vacuum_cleaner": ("vacuum cleaner", "vacuum"),
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def json_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def jsonl_dump(records: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def interval_iou(left_start: float, left_end: float, right_start: float, right_end: float) -> float:
    intersection = max(0.0, min(left_end, right_end) - max(left_start, right_start))
    union = max(left_end, right_end) - min(left_start, right_start)
    return intersection / union if union > 0 else 0.0


def make_windows(waveform: np.ndarray, sample_rate: int, window_seconds: float, hop_seconds: float) -> list[tuple[int, float, float, np.ndarray]]:
    if sample_rate <= 0 or window_seconds <= 0 or hop_seconds <= 0:
        raise ValueError("Window configuration must be positive")
    window_size = int(round(window_seconds * sample_rate))
    hop_size = int(round(hop_seconds * sample_rate))
    if len(waveform) < window_size:
        padded = np.zeros(window_size, dtype=np.float32)
        padded[: len(waveform)] = waveform
        return [(0, 0.0, len(waveform) / sample_rate, padded)]
    windows: list[tuple[int, float, float, np.ndarray]] = []
    for index, start in enumerate(range(0, len(waveform) - window_size + 1, hop_size)):
        end = min(len(waveform), start + window_size)
        windows.append((index, start / sample_rate, end / sample_rate, waveform[start:end].copy()))
    return windows


def normalize_label(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(label).lower()).strip()


def _contains_label_pattern(normalized_label: str, normalized_pattern: str, strict: bool) -> bool:
    if not strict:
        return normalized_pattern in normalized_label
    label_tokens = normalized_label.split()
    pattern_tokens = normalized_pattern.split()
    width = len(pattern_tokens)
    return any(label_tokens[index : index + width] == pattern_tokens for index in range(max(0, len(label_tokens) - width + 1)))


def map_audioset_label(label: str, strict: bool = False) -> tuple[str | None, str]:
    normalized = normalize_label(label)
    matches = [
        class_name
        for class_name, patterns in AUDIOSET_PATTERNS.items()
        if any(_contains_label_pattern(normalized, normalize_label(pattern), strict) for pattern in patterns)
    ]
    if len(matches) == 1:
        return matches[0], "heuristic_supported"
    if len(matches) > 1:
        return None, "ambiguous"
    return None, "unmapped"


def _processor_inputs(processor: Any, values: list[np.ndarray], sample_rate: int) -> Any:
    try:
        return processor(audio=values, sampling_rate=sample_rate, return_tensors="pt", padding=True)
    except TypeError:
        try:
            return processor(audios=values, sampling_rate=sample_rate, return_tensors="pt", padding=True)
        except TypeError:
            return processor(raw_speech=values, sampling_rate=sample_rate, return_tensors="pt", padding=True)


def load_local_ast_model() -> tuple[Any, Any, Any, dict[str, Any]]:
    """Load the Phase 3B AST checkpoint without downloading or substituting it."""
    if not AST_SNAPSHOT_CACHE_META.exists():
        raise RuntimeError("Phase 5A requires the existing Phase 3B AST cache metadata")
    cache_meta = json.loads(AST_SNAPSHOT_CACHE_META.read_text(encoding="utf-8"))
    revision = str(cache_meta["snapshot_revision"])
    snapshot_path = DEFAULT_HF_CACHE / "models--MIT--ast-finetuned-audioset-10-10-0.4593" / "snapshots" / revision
    if not snapshot_path.exists():
        raise RuntimeError(f"Existing AST snapshot is not locally cached: {snapshot_path}")
    try:
        import torch
        from transformers import AutoModelForAudioClassification, AutoProcessor
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Phase 5A requires the existing transformers and torch environment") from exc
    processor = AutoProcessor.from_pretrained(snapshot_path, local_files_only=True)
    model = AutoModelForAudioClassification.from_pretrained(snapshot_path, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    binary_files, checkpoint_size, checkpoint_manifest_hash = checkpoint_manifest(snapshot_path)
    info = {
        "model_id": AST_MODEL_ID,
        "license": AST_MODEL_LICENSE,
        "model_card_url": AST_MODEL_CARD_URL,
        "snapshot_revision": revision,
        "checkpoint_files": binary_files,
        "checkpoint_size_bytes": checkpoint_size,
        "checkpoint_sha256_manifest": checkpoint_manifest_hash,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "label_count": len(getattr(model.config, "id2label", {})),
        "sample_rate": int(getattr(getattr(processor, "feature_extractor", None), "sampling_rate", 16000)),
        "device": str(device),
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "weights_downloaded_in_phase5a": False,
    }
    return processor, model, torch, info


def infer_window_predictions(
    clips: list[dict[str, Any]],
    processor: Any,
    model: Any,
    torch: Any,
    model_sample_rate: int,
    window_seconds: float,
    hop_seconds: float,
    top_labels: int,
    batch_size: int,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    """Run AST on raw windows and return per-window top-label scores."""
    device = next(model.parameters()).device
    labels = getattr(model.config, "id2label", {})
    window_records: list[dict[str, Any]] = []
    for clip in clips:
        waveform, actual_sr = read_audio(PROJECT / clip["audio_path"], target_sr=model_sample_rate)
        if actual_sr != model_sample_rate:
            raise RuntimeError(f"Unexpected sample rate for {clip['audio_id']}")
        for window_index, start, end, values in make_windows(waveform, actual_sr, window_seconds, hop_seconds):
            window_records.append(
                {
                    "audio_id": clip["audio_id"],
                    "window_index": window_index,
                    "start_seconds": start,
                    "end_seconds": end,
                    "values": values,
                }
            )
    started = time.perf_counter()
    output: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for offset in range(0, len(window_records), batch_size):
        batch = window_records[offset : offset + batch_size]
        inputs = _processor_inputs(processor, [item["values"] for item in batch], model_sample_rate)
        inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits
            probabilities = torch.sigmoid(logits)
            top_values, top_indices = torch.topk(probabilities, k=min(top_labels, probabilities.shape[-1]), dim=-1)
        for item, scores, indices in zip(batch, top_values.detach().cpu().numpy(), top_indices.detach().cpu().numpy()):
            top = [
                {"source_label": label_for(labels, int(index)), "score": float(score)}
                for score, index in zip(scores, indices)
            ]
            output[item["audio_id"]].append(
                {
                    "window_index": item["window_index"],
                    "start_seconds": item["start_seconds"],
                    "end_seconds": item["end_seconds"],
                    "top_labels": top,
                }
            )
    return {audio_id: sorted(records, key=lambda item: item["window_index"]) for audio_id, records in output.items()}, time.perf_counter() - started


def _candidate_windows(window_predictions: Sequence[dict[str, Any]], score_threshold: float, mapping_mode: str = "legacy_substring_v1") -> dict[str, list[dict[str, Any]]]:
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for window in window_predictions:
        candidates: list[dict[str, Any]] = []
        for label in window.get("top_labels", []):
            mapped_class, mapping_status = map_audioset_label(label["source_label"], strict=mapping_mode == "strict_token_v1")
            candidate = {
                "source_label": label["source_label"],
                "score": float(label["score"]),
                "mapped_class": mapped_class,
                "mapping_status": mapping_status,
            }
            candidates.append(candidate)
            if mapped_class and mapping_status == "heuristic_supported" and float(label["score"]) >= score_threshold:
                by_class[mapped_class].append(
                    {
                        **candidate,
                        "window_index": int(window["window_index"]),
                        "start_seconds": float(window["start_seconds"]),
                        "end_seconds": float(window["end_seconds"]),
                        "candidate_labels": candidates,
                    }
                )
    return by_class


def _select_nonredundant(candidates: list[dict[str, Any]], nms_iou: float, max_proposals: int) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for candidate in sorted(candidates, key=lambda item: (-item["score"], item["start_seconds"], item["window_index"])):
        if all(
            interval_iou(candidate["start_seconds"], candidate["end_seconds"], item["start_seconds"], item["end_seconds"]) < nms_iou
            for item in selected
        ):
            selected.append(candidate)
        if len(selected) >= max_proposals:
            break
    return sorted(selected, key=lambda item: (item["start_seconds"], item["end_seconds"], item["mapped_class"]))


def build_audio_graph(
    audio_id: str,
    waveform: np.ndarray,
    sample_rate: int,
    *,
    window_predictions: Sequence[dict[str, Any]],
    split: str = TARGET_SPLIT,
    model: dict[str, Any] | None = None,
    configuration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a predicted graph from detector predictions, never gold events."""
    if not audio_id or sample_rate <= 0:
        raise ValueError("audio_id and sample_rate are required")
    duration = len(waveform) / float(sample_rate)
    if duration <= 0:
        raise ValueError("waveform must contain samples")
    config = configuration or {}
    by_class = _candidate_windows(
        window_predictions,
        float(config.get("score_threshold", DEFAULT_SCORE_THRESHOLD)),
        str(config.get("mapping_mode", "legacy_substring_v1")),
    )
    nodes: list[dict[str, Any]] = []
    for class_name in sorted(by_class):
        selected = _select_nonredundant(
            by_class[class_name],
            float(config.get("nms_iou", DEFAULT_NMS_IOU)),
            int(config.get("max_proposals_per_class", DEFAULT_MAX_PROPOSALS_PER_CLASS)),
        )
        for candidate in selected:
            start = max(0.0, min(duration, candidate["start_seconds"]))
            end = max(start, min(duration, candidate["end_seconds"]))
            if not end > start:
                continue
            support = [
                {
                    "window_index": item["window_index"],
                    "start_seconds": item["start_seconds"],
                    "end_seconds": item["end_seconds"],
                    "score": item["score"],
                }
                for item in by_class[class_name]
                if interval_iou(start, end, item["start_seconds"], item["end_seconds"]) > 0
            ]
            event_id = f"{audio_id}:pred-{len(nodes):04d}"
            nodes.append(
                {
                    "event_id": event_id,
                    "event_class": class_name,
                    "source_label": candidate["source_label"],
                    "candidate_labels": candidate["candidate_labels"],
                    "start_seconds": round(start, 6),
                    "end_seconds": round(end, 6),
                    "duration_seconds": round(end - start, 6),
                    "confidence": round(float(candidate["score"]), 8),
                    "raw_score": round(float(candidate["score"]), 8),
                    "window_support": support,
                    "uncertainty": {
                        "identity": {"status": "mapped_heuristically", "candidate_count": len(candidate["candidate_labels"])},
                        "boundary": {
                            "status": "window_limited_uncalibrated",
                            "onset_uncertainty_seconds": None,
                            "offset_uncertainty_seconds": None,
                        },
                        "existence": {
                            "status": "uncalibrated_detector_score",
                            "probability": None,
                            "raw_score": round(float(candidate["score"]), 8),
                        },
                    },
                    "source": "pretrained_ast_raw_audio_window",
                }
            )
    return {
        "schema_version": SCHEMA_VERSION,
        "graph_kind": "predicted_acoustic_graph",
        "audio_id": audio_id,
        "split": split,
        "duration_seconds": round(duration, 6),
        "sample_rate": int(sample_rate),
        "nodes": nodes,
        "presence_state": {
            "status": "deferred_D01",
            "detector_failure_is_not_absence": True,
            "reason": "Coherent class-presence integration and missed-event residuals require D01 approval and calibration.",
        },
        "provenance": {
            "source": "raw_development_audio_only",
            "model": model,
            "configuration": config,
            "reference_annotations_used_as_model_input": False,
            "generation_seed": None,
        },
    }


def build_oracle_graph(annotation: dict[str, Any]) -> dict[str, Any]:
    """Build a separate oracle-only graph for downstream-error isolation."""
    duration = float(annotation["duration_seconds"])
    nodes: list[dict[str, Any]] = []
    for event in annotation.get("events", []):
        start = float(event["start_seconds"])
        end = float(event["end_seconds"])
        nodes.append(
            {
                "event_id": f"{annotation['audio_id']}:oracle-{event['event_id']}",
                "event_class": event["event_class"],
                "source_label": event["event_class"],
                "candidate_labels": [
                    {"source_label": event["event_class"], "score": 1.0, "mapped_class": event["event_class"], "mapping_status": "heuristic_supported"}
                ],
                "start_seconds": start,
                "end_seconds": end,
                "duration_seconds": end - start,
                "confidence": 1.0,
                "raw_score": 1.0,
                "window_support": [],
                "uncertainty": {
                    "identity": {"status": "mapped_heuristically", "candidate_count": 1},
                    "boundary": {"status": "oracle_exact_provisional", "onset_uncertainty_seconds": 0.0, "offset_uncertainty_seconds": 0.0},
                    "existence": {"status": "oracle_provisional_presence", "probability": 1.0, "raw_score": 1.0},
                },
                "source": "provisional_annotation_oracle",
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "graph_kind": "oracle_diagnostic_graph",
        "audio_id": annotation["audio_id"],
        "split": annotation["split"],
        "duration_seconds": duration,
        "sample_rate": int(annotation["sample_rate"]),
        "nodes": nodes,
        "presence_state": {
            "status": "oracle_provisional",
            "detector_failure_is_not_absence": True,
            "reason": "Oracle graph is diagnostic only and derived from provisional annotations after prediction.",
            "class_states": {class_name: "present_provisional" for class_name in {event["event_class"] for event in annotation.get("events", [])}},
        },
        "provenance": {
            "source": "provisional_annotations_oracle_only",
            "model": None,
            "configuration": {"oracle_only": True},
            "reference_annotations_used_as_model_input": False,
            "generation_seed": None,
        },
    }


def _match_nodes(predicted: list[dict[str, Any]], gold: list[dict[str, Any]], threshold: float) -> list[tuple[dict[str, Any], dict[str, Any], float]]:
    pairs: list[tuple[float, int, int]] = []
    for pi, prediction in enumerate(predicted):
        for gi, reference in enumerate(gold):
            if prediction["event_class"] != reference["event_class"]:
                continue
            overlap = interval_iou(prediction["start_seconds"], prediction["end_seconds"], reference["start_seconds"], reference["end_seconds"])
            if overlap >= threshold:
                pairs.append((overlap, pi, gi))
    used_predictions: set[int] = set()
    used_gold: set[int] = set()
    matches: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    for overlap, pi, gi in sorted(pairs, key=lambda item: (-item[0], predicted[item[1]]["event_id"], str(gold[item[2]].get("event_id", item[2])))):
        if pi in used_predictions or gi in used_gold:
            continue
        used_predictions.add(pi)
        used_gold.add(gi)
        matches.append((predicted[pi], gold[gi], overlap))
    return matches


def _safe_prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate_graphs(predicted_graphs: list[dict[str, Any]], gold_annotations: list[dict[str, Any]], matching_iou: float) -> dict[str, Any]:
    gold_by_id = {item["audio_id"]: item for item in gold_annotations}
    all_matches: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    tp = fp = fn = 0
    per_clip: list[dict[str, Any]] = []
    for graph in sorted(predicted_graphs, key=lambda item: item["audio_id"]):
        annotation = gold_by_id[graph["audio_id"]]
        predicted = graph["nodes"]
        gold = annotation.get("events", [])
        matches = _match_nodes(predicted, gold, matching_iou)
        all_matches.extend(matches)
        tp += len(matches)
        fp += len(predicted) - len(matches)
        fn += len(gold) - len(matches)
        per_clip.append({"audio_id": graph["audio_id"], "reasoning_category": annotation["reasoning_category"], "predicted": len(predicted), "gold": len(gold), "matched": len(matches)})

    def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
        ids = {record["audio_id"] for record in records}
        local_matches = [item for item in all_matches if item[0]["event_id"].split(":")[0] in ids]
        local_pred = sum(item["predicted"] for item in records)
        local_gold = sum(item["gold"] for item in records)
        local_tp = len(local_matches)
        local_prf = _safe_prf(local_tp, local_pred - local_tp, local_gold - local_tp)
        ious = [item[2] for item in local_matches]
        onset_errors = [abs(item[0]["start_seconds"] - item[1]["start_seconds"]) for item in local_matches]
        offset_errors = [abs(item[0]["end_seconds"] - item[1]["end_seconds"]) for item in local_matches]
        duration_errors = [abs(item[0]["duration_seconds"] - (item[1]["end_seconds"] - item[1]["start_seconds"])) for item in local_matches]
        return {
            "clip_count": len(records),
            "gold_event_count": local_gold,
            "predicted_event_count": local_pred,
            "matched_event_count": local_tp,
            "event_detection": local_prf,
            "mean_interval_iou": float(np.mean(ious)) if ious else None,
            "mean_onset_error_seconds": float(np.mean(onset_errors)) if onset_errors else None,
            "mean_offset_error_seconds": float(np.mean(offset_errors)) if offset_errors else None,
            "mean_duration_error_seconds": float(np.mean(duration_errors)) if duration_errors else None,
            "onset_within_0_5_seconds": sum(error <= 0.5 for error in onset_errors) / len(onset_errors) if onset_errors else None,
            "offset_within_0_5_seconds": sum(error <= 0.5 for error in offset_errors) / len(offset_errors) if offset_errors else None,
        }

    per_clip_by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in per_clip:
        per_clip_by_category[record["reasoning_category"]].append(record)
    class_names = sorted(
        {node["event_class"] for graph in predicted_graphs for node in graph["nodes"]}
        | {event["event_class"] for annotation in gold_annotations for event in annotation.get("events", [])}
    )
    by_class: dict[str, dict[str, Any]] = {}
    for class_name in class_names:
        predicted_count = sum(sum(node["event_class"] == class_name for node in graph["nodes"]) for graph in predicted_graphs)
        gold_count = sum(sum(event["event_class"] == class_name for event in annotation.get("events", [])) for annotation in gold_annotations)
        class_matches = [item for item in all_matches if item[0]["event_class"] == class_name]
        by_class[class_name] = {
            "predicted_event_count": predicted_count,
            "gold_event_count": gold_count,
            "matched_event_count": len(class_matches),
            "event_detection": _safe_prf(len(class_matches), predicted_count - len(class_matches), gold_count - len(class_matches)),
            "mean_interval_iou": float(np.mean([item[2] for item in class_matches])) if class_matches else None,
        }
    return {
        "matching_iou_threshold": matching_iou,
        "overall": summarize(per_clip),
        "by_reasoning_category": {category: summarize(records) for category, records in sorted(per_clip_by_category.items())},
        "by_event_class": by_class,
        "per_clip": sorted(per_clip, key=lambda item: item["audio_id"]),
    }


def load_development_annotations(audio_ids: set[str]) -> list[dict[str, Any]]:
    records = [record for record in jsonl_read(COMP_ROOT / "audio_annotations.jsonl") if record.get("split") == TARGET_SPLIT and record.get("audio_id") in audio_ids]
    if len(records) != 100 or any(record.get("split") != TARGET_SPLIT for record in records):
        raise ValueError("Phase 5A evaluation requires exactly 100 development annotations")
    return sorted(records, key=lambda record: record["audio_id"])


def validate_graphs(graphs: list[dict[str, Any]]) -> None:
    schema = json.loads(GRAPH_SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft7Validator(schema)
    for graph in graphs:
        errors = sorted(validator.iter_errors(graph), key=lambda error: list(error.path))
        if errors:
            raise ValueError("Invalid acoustic graph: " + "; ".join(error.message for error in errors[:3]))
        for node in graph["nodes"]:
            if not 0 <= node["start_seconds"] < node["end_seconds"] <= graph["duration_seconds"]:
                raise ValueError(f"Invalid interval in {node['event_id']}")


def run_phase5a(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    *,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    hop_seconds: float = DEFAULT_HOP_SECONDS,
    top_labels: int = DEFAULT_TOP_LABELS,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    nms_iou: float = DEFAULT_NMS_IOU,
    max_proposals_per_class: int = DEFAULT_MAX_PROPOSALS_PER_CLASS,
    matching_iou: float = DEFAULT_MATCHING_IOU,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, Any]:
    if not 0 < score_threshold <= 1 or not 0 <= nms_iou <= 1 or not 0 < matching_iou <= 1:
        raise ValueError("Threshold settings are invalid")
    clips, _, _ = load_development_inputs()
    if len(clips) != 100 or any(clip["split"] != TARGET_SPLIT for clip in clips):
        raise ValueError("Phase 5A is restricted to exactly 100 development clips")
    processor, model, torch, model_info = load_local_ast_model()
    window_predictions, inference_seconds = infer_window_predictions(
        clips, processor, model, torch, model_info["sample_rate"], window_seconds, hop_seconds, top_labels, batch_size
    )
    configuration = {
        "window_seconds": window_seconds,
        "hop_seconds": hop_seconds,
        "top_labels": top_labels,
        "score_threshold": score_threshold,
        "nms_iou": nms_iou,
        "max_proposals_per_class": max_proposals_per_class,
        "matching_iou_threshold": matching_iou,
        "batch_size": batch_size,
        "mapping_version": "phase5a_audioset_to_desed10_v1",
        "threshold_status": "development_only_provisional_not_calibrated",
        "D01_presence_state": "deferred_no_coherent_presence_or_absence_inference",
        "D05_detector_decision": "AST_reused_from_Phase3B_with_heuristic_mapping_only",
    }
    config_hash = hashlib.sha256(canonical_json(configuration).encode("utf-8")).hexdigest()
    model_info = {**model_info, "configuration_sha256": config_hash}
    predicted_graphs: list[dict[str, Any]] = []
    for clip in clips:
        waveform, actual_sr = read_audio(PROJECT / clip["audio_path"], target_sr=model_info["sample_rate"])
        predicted_graphs.append(
            build_audio_graph(
                clip["audio_id"],
                waveform,
                actual_sr,
                window_predictions=window_predictions.get(clip["audio_id"], []),
                split=TARGET_SPLIT,
                model=model_info,
                configuration=configuration,
            )
        )
    validate_graphs(predicted_graphs)
    annotations = load_development_annotations({clip["audio_id"] for clip in clips})
    oracle_graphs = [build_oracle_graph(annotation) for annotation in annotations]
    validate_graphs(oracle_graphs)
    evaluation = evaluate_graphs(predicted_graphs, annotations, matching_iou)
    output_root.mkdir(parents=True, exist_ok=True)
    jsonl_dump(predicted_graphs, output_root / "predicted_acoustic_graphs.jsonl")
    jsonl_dump(oracle_graphs, output_root / "oracle_diagnostic_graphs.jsonl")
    jsonl_dump(
        [
            {"audio_id": audio_id, "window_predictions": predictions}
            for audio_id, predictions in sorted(window_predictions.items())
        ],
        output_root / "window_predictions.jsonl",
    )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "created_at": now(),
        "status": "PHASE_5A_DEVELOPMENT_ONLY_COMPLETE_PENDING_CALIBRATION_AND_HUMAN_REVIEW",
        "normative_reference": "docs/RRD.pdf",
        "rrd_review": {"pages_read": 25, "requirements": ["R03", "R11", "R12", "D01", "D05", "build_audio_graph"]},
        "scope": {"split": TARGET_SPLIT, "clip_count": len(clips), "heldout_accessed": False, "gold_used_as_predicted_model_input": False, "recipes_used_as_predicted_model_input": False},
        "model": model_info,
        "configuration": configuration,
        "configuration_sha256": config_hash,
        "inference_seconds": inference_seconds,
        "predicted_graph_count": len(predicted_graphs),
        "predicted_node_count": sum(len(graph["nodes"]) for graph in predicted_graphs),
        "oracle_graph_count": len(oracle_graphs),
        "oracle_node_count": sum(len(graph["nodes"]) for graph in oracle_graphs),
        "evaluation": evaluation,
        "presence_policy": "Detector failure is not evidence of ABSENT; presence integration is deferred under D01.",
        "artifacts": {"predicted_graphs": "predicted_acoustic_graphs.jsonl", "oracle_graphs": "oracle_diagnostic_graphs.jsonl", "window_predictions": "window_predictions.jsonl"},
        "limitations": [
            "AST AudioSet scores are uncalibrated and are not probabilities.",
            "Five-second windows provide coarse onset and offset estimates.",
            "The AudioSet-to-DESED mapping is heuristic and does not establish all class identities.",
            "No human review was fabricated or used; annotations remain provisional.",
            "D01 coherent presence-state integration and D05 thresholds remain approval-gated.",
        ],
    }
    json_dump(summary, output_root / "phase5a_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and evaluate Phase 5A acoustic event graphs on development audio only")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--window-seconds", type=float, default=DEFAULT_WINDOW_SECONDS)
    parser.add_argument("--hop-seconds", type=float, default=DEFAULT_HOP_SECONDS)
    parser.add_argument("--top-labels", type=int, default=DEFAULT_TOP_LABELS)
    parser.add_argument("--score-threshold", type=float, default=DEFAULT_SCORE_THRESHOLD)
    parser.add_argument("--nms-iou", type=float, default=DEFAULT_NMS_IOU)
    parser.add_argument("--max-proposals-per-class", type=int, default=DEFAULT_MAX_PROPOSALS_PER_CLASS)
    parser.add_argument("--matching-iou", type=float, default=DEFAULT_MATCHING_IOU)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()
    summary = run_phase5a(
        args.output_root,
        window_seconds=args.window_seconds,
        hop_seconds=args.hop_seconds,
        top_labels=args.top_labels,
        score_threshold=args.score_threshold,
        nms_iou=args.nms_iou,
        max_proposals_per_class=args.max_proposals_per_class,
        matching_iou=args.matching_iou,
        batch_size=args.batch_size,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
