"""Phase 5A-R2: development-only frame_mn10 SED evaluation.

This module evaluates the locally cached ONNX mirror of frame_mn10 on exactly
the 100 development clips. It does not use annotations or composition recipes
as model inputs. Reference annotations are loaded only after inference for
clearly separated evaluation metrics.

The checkpoint remains outside version control. This script records its
checksum, input/output contract, mapping policy, temporal thresholds and
runtime in an ignored local result directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    import onnxruntime as ort
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("Phase 5A-R2 requires onnxruntime") from exc

try:
    from scripts.phase2_common import read_audio
    from scripts.phase3a_clap_baseline import PROJECT, load_development_inputs
    from scripts.phase5a_acoustic_graph import (
        GRAPH_SCHEMA_PATH,
        PILOT_CLASSES,
        build_audio_graph,
        evaluate_graphs,
        load_development_annotations,
        map_audioset_label,
        validate_graphs,
    )
except ModuleNotFoundError:  # pragma: no cover
    from phase2_common import read_audio
    from phase3a_clap_baseline import PROJECT, load_development_inputs
    from phase5a_acoustic_graph import (
        GRAPH_SCHEMA_PATH,
        PILOT_CLASSES,
        build_audio_graph,
        evaluate_graphs,
        load_development_annotations,
        map_audioset_label,
        validate_graphs,
    )


OUTPUT_ROOT = PROJECT / "tmp" / "phase5a_r2_frame_mn10"
MODEL_ROOT = PROJECT / "tmp" / "phase5a_r2_models" / "frame_mn10_sed_onnx"
MODEL_PATH = MODEL_ROOT / "frame_mn10.onnx"
LABELS_PATH = MODEL_ROOT / "labels.json"
LICENSE_PATH = MODEL_ROOT / "LICENSE"
EXPECTED_MODEL_SHA256 = "b81b1fe44bdffec6b39bfdae535cceb2164a14fc26acb788203b42b543598ab0"
MODEL_CARD_URL = "https://huggingface.co/Abhinavbilla/frame-mn10-sed-onnx"
UPSTREAM_URL = "https://github.com/fschmid56/PretrainedSED"
FRAME_SECONDS = 0.040
SCORE_THRESHOLDS = (0.10, 0.20, 0.30, 0.50)
TEMPORAL_IOU_THRESHOLDS = (0.10, 0.30, 0.50, 0.70)
CLIP_SCORE_THRESHOLD = 0.20


def json_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def jsonl_dump(records: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_candidate() -> tuple[Any, list[str], dict[str, Any]]:
    """Load and verify the local candidate without downloading or replacing it."""
    for path in (MODEL_PATH, LABELS_PATH, LICENSE_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required local candidate artifact is missing: {path}")
    actual_sha = sha256_file(MODEL_PATH)
    if actual_sha != EXPECTED_MODEL_SHA256:
        raise ValueError(f"frame_mn10 checksum mismatch: expected {EXPECTED_MODEL_SHA256}, got {actual_sha}")
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    if not isinstance(labels, list) or len(labels) != 447 or not all(isinstance(label, str) for label in labels):
        raise ValueError("frame_mn10 labels.json must contain exactly 447 strings")
    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or inputs[0].name != "waveform":
        raise ValueError(f"Unexpected frame_mn10 input contract: {[(item.name, item.shape) for item in inputs]}")
    if len(outputs) != 1 or outputs[0].name != "scores":
        raise ValueError(f"Unexpected frame_mn10 output contract: {[(item.name, item.shape) for item in outputs]}")
    info = {
        "name": "frame_mn10",
        "checkpoint_path": str(MODEL_PATH),
        "checkpoint_sha256": actual_sha,
        "checkpoint_size_bytes": MODEL_PATH.stat().st_size,
        "parameter_count_reported": 3_830_000,
        "input": {"name": inputs[0].name, "shape": inputs[0].shape, "dtype": inputs[0].type, "sample_rate": 16000},
        "output": {"name": outputs[0].name, "shape": outputs[0].shape, "dtype": outputs[0].type, "frame_seconds": FRAME_SECONDS, "class_count": len(labels)},
        "providers": session.get_providers(),
        "license": {
            "checkpoint_license_as_distributed": "MIT",
            "license_file_sha256": sha256_file(LICENSE_PATH),
            "model_card_url": MODEL_CARD_URL,
            "upstream_url": UPSTREAM_URL,
            "redistribution_note": "Checkpoint is local-only and ignored by Git; no model weights are published by this project.",
        },
        "provenance": {
            "reported_training_source": "AudioSet strong labels; source audio attributed by the model card to YouTube uploaders",
            "reported_architecture": "frame_mn10, 3.83M parameters, 447 AudioSet classes",
            "training_data_overlap_risk": "AudioSet-derived pretraining may overlap with source families or acoustic content represented in this pilot; no contamination-free claim is made.",
            "upstream_weight_license_verification": "Mirror MIT file verified locally; upstream training-data and original-weight redistribution terms remain distinct and are not independently established here.",
        },
    }
    return session, labels, info


def infer_frame_scores(clips: list[dict[str, Any]], session: Any) -> tuple[dict[str, np.ndarray], float]:
    """Infer raw 447-class frame scores from raw audio only."""
    input_name = session.get_inputs()[0].name
    started = time.perf_counter()
    scores_by_audio: dict[str, np.ndarray] = {}
    for clip in clips:
        waveform, sample_rate = read_audio(PROJECT / clip["audio_path"], target_sr=16000)
        if sample_rate != 16000 or waveform.dtype != np.float32 or not np.isfinite(waveform).all():
            raise ValueError(f"Unexpected model input for {clip['audio_id']}")
        result = session.run(["scores"], {input_name: waveform[None, :].astype(np.float32, copy=False)})[0]
        scores = np.asarray(result, dtype=np.float32)
        if scores.ndim != 3 or scores.shape[0] != 1 or scores.shape[2] != 447:
            raise ValueError(f"Unexpected output shape for {clip['audio_id']}: {scores.shape}")
        scores_by_audio[clip["audio_id"]] = scores[0]
    return scores_by_audio, time.perf_counter() - started


def conservative_class_scores(scores: np.ndarray, labels: list[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, list[str]]]:
    """Aggregate only unambiguous strict-token mappings to the 10 pilot classes."""
    per_class: dict[str, np.ndarray] = {class_name: np.zeros(scores.shape[0], dtype=np.float32) for class_name in PILOT_CLASSES}
    per_label: dict[str, np.ndarray] = {class_name: np.full(scores.shape[0], -1, dtype=np.int32) for class_name in PILOT_CLASSES}
    mapped_labels: dict[str, list[str]] = defaultdict(list)
    for label_index, label in enumerate(labels):
        mapped_class, status = map_audioset_label(label, strict=True)
        if mapped_class is None or status != "heuristic_supported":
            continue
        mapped_labels[mapped_class].append(label)
        update = scores[:, label_index] > per_class[mapped_class]
        per_class[mapped_class][update] = scores[update, label_index]
        per_label[mapped_class][update] = label_index
    return per_class, per_label, {key: sorted(value) for key, value in mapped_labels.items()}


def decode_segments(class_scores: dict[str, np.ndarray], label_indices: dict[str, np.ndarray], labels: list[str], threshold: float, duration_seconds: float) -> list[dict[str, Any]]:
    """Decode contiguous positive frame runs, preserving separate instances."""
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    segments: list[dict[str, Any]] = []
    for class_name in PILOT_CLASSES:
        scores = class_scores[class_name]
        positive = scores >= threshold
        start = None
        for index in range(len(positive) + 1):
            is_positive = index < len(positive) and bool(positive[index])
            if is_positive and start is None:
                start = index
            if start is not None and (not is_positive or index == len(positive)):
                end_index = index
                selected = scores[start:end_index]
                peak_offset = int(np.argmax(selected))
                peak_index = start + peak_offset
                label_index = int(label_indices[class_name][peak_index])
                source_label = labels[label_index] if label_index >= 0 else class_name
                start_seconds = min(duration_seconds, start * FRAME_SECONDS)
                end_seconds = min(duration_seconds, end_index * FRAME_SECONDS)
                if end_seconds > start_seconds:
                    segments.append({
                        "event_class": class_name,
                        "source_label": source_label,
                        "start_seconds": start_seconds,
                        "end_seconds": end_seconds,
                        "score": float(scores[peak_index]),
                        "frame_start": start,
                        "frame_end": end_index,
                    })
                start = None
    return sorted(segments, key=lambda item: (item["start_seconds"], item["end_seconds"], item["event_class"]))


def graphs_from_segments(clips: list[dict[str, Any]], segments_by_audio: dict[str, list[dict[str, Any]]], threshold: float) -> list[dict[str, Any]]:
    graphs: list[dict[str, Any]] = []
    for clip in clips:
        waveform, sample_rate = read_audio(PROJECT / clip["audio_path"], target_sr=16000)
        predictions = []
        for index, segment in enumerate(segments_by_audio.get(clip["audio_id"], [])):
            predictions.append({
                "window_index": int(segment["frame_start"]),
                "start_seconds": segment["start_seconds"],
                "end_seconds": segment["end_seconds"],
                "top_labels": [{"source_label": segment["source_label"], "score": segment["score"]}],
            })
        graphs.append(build_audio_graph(
            clip["audio_id"], waveform, sample_rate, window_predictions=predictions,
            model={"name": "frame_mn10", "frame_seconds": FRAME_SECONDS},
            configuration={
                "mapping_mode": "strict_token_v1",
                "score_threshold": threshold,
                "nms_iou": 1.0,
                "max_proposals_per_class": 128,
                "threshold_status": "development_only_provisional_not_calibrated",
                "D01_presence_state": "deferred_detector_failure_is_not_absence",
            },
        ))
    validate_graphs(graphs)
    return graphs


def class_presence_metrics(scores_by_audio: dict[str, dict[str, np.ndarray]], annotations: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    gold_by_id = {item["audio_id"]: item for item in annotations}
    tp = fp = fn = 0
    by_class: dict[str, dict[str, int]] = {}
    for class_name in PILOT_CLASSES:
        ctp = cfp = cfn = 0
        for audio_id, score_map in scores_by_audio.items():
            gold = class_name in {event["event_class"] for event in gold_by_id[audio_id].get("events", [])}
            predicted = float(np.max(score_map[class_name], initial=0.0)) >= threshold
            if predicted and gold: ctp += 1
            elif predicted: cfp += 1
            elif gold: cfn += 1
        tp += ctp; fp += cfp; fn += cfn
        by_class[class_name] = {"tp": ctp, "fp": cfp, "fn": cfn, **prf(ctp, cfp, cfn)}
    return {"threshold": threshold, "overall": {"tp": tp, "fp": fp, "fn": fn, **prf(tp, fp, fn)}, "by_class": by_class}


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def comparative_snapshot() -> dict[str, Any]:
    path = PROJECT / "tmp" / "phase5a_remediation" / "phase5a_remediation_summary.json"
    if not path.exists():
        return {"status": "missing_phase5a_r_results"}
    summary = json.loads(path.read_text(encoding="utf-8"))
    ast = summary.get("ast_comparisons", {})
    clap = summary.get("clap_comparison", {})
    def compact(item: dict[str, Any]) -> dict[str, Any]:
        overall = item.get("event_metrics", {}).get("overall", {})
        return {"event_metrics_at_iou_0.30": overall.get("event_detection"), "mean_interval_iou": overall.get("mean_interval_iou"), "mean_onset_error_seconds": overall.get("mean_onset_error_seconds"), "mean_offset_error_seconds": overall.get("mean_offset_error_seconds"), "inference_seconds": item.get("inference_seconds")}
    return {"ast_full_clip_10s": compact(ast.get("ast_full_clip_10s", {})), "ast_short_overlapping_2s_1s": compact(ast.get("ast_short_overlapping_2s_1s", {})), "clap_sliding_window": compact(clap)}


def run(output_root: Path = OUTPUT_ROOT) -> dict[str, Any]:
    clips, _, _ = load_development_inputs()
    if len(clips) != 100 or any(clip.get("split") != "development" for clip in clips):
        raise ValueError("frame_mn10 evaluation requires exactly 100 development clips")
    annotations = load_development_annotations({clip["audio_id"] for clip in clips})
    duration_by_audio = {annotation["audio_id"]: float(annotation["duration_seconds"]) for annotation in annotations}
    session, labels, model_info = load_candidate()
    raw_scores, inference_seconds = infer_frame_scores(clips, session)
    class_maps: dict[str, dict[str, np.ndarray]] = {}
    mapping_inventory: dict[str, list[str]] = {}
    for audio_id, scores in raw_scores.items():
        class_scores, label_indices, mapped_labels = conservative_class_scores(scores, labels)
        class_maps[audio_id] = {**class_scores, "__label_indices__": label_indices}  # type: ignore[dict-item]
        for class_name, values in mapped_labels.items():
            mapping_inventory.setdefault(class_name, values)
    score_maps = {audio_id: {key: value for key, value in values.items() if key != "__label_indices__"} for audio_id, values in class_maps.items()}
    segments_by_score: dict[str, dict[str, list[dict[str, Any]]]] = {}
    graphs_by_score: dict[str, list[dict[str, Any]]] = {}
    event_metrics: dict[str, Any] = {}
    for score_threshold in SCORE_THRESHOLDS:
        key = f"{score_threshold:.2f}"
        segments_by_audio: dict[str, list[dict[str, Any]]] = {}
        for clip in clips:
            values = class_maps[clip["audio_id"]]
            segments_by_audio[clip["audio_id"]] = decode_segments(values, values["__label_indices__"], labels, score_threshold, duration_by_audio[clip["audio_id"]])  # type: ignore[arg-type]
        segments_by_score[key] = segments_by_audio
        graphs = graphs_from_segments(clips, segments_by_audio, score_threshold)
        graphs_by_score[key] = graphs
        event_metrics[key] = {}
        for iou in TEMPORAL_IOU_THRESHOLDS:
            evaluated = evaluate_graphs(graphs, annotations, iou)
            event_metrics[key][f"temporal_iou_{iou:.2f}"] = {
                "overall": evaluated["overall"],
                "by_reasoning_category": evaluated["by_reasoning_category"],
                "by_event_class": evaluated["by_event_class"],
            }
    clip_metrics = class_presence_metrics(score_maps, annotations, CLIP_SCORE_THRESHOLD)
    selected_graphs = graphs_by_score[f"{CLIP_SCORE_THRESHOLD:.2f}"]
    summary = {
        "schema_version": "audioquest.phase5a_r2.frame_mn10.v1",
        "status": "PRETRAINED_EVALUATED_DEVELOPMENT_ONLY",
        "scope": {"split": "development", "clip_count": 100, "heldout_accessed": False, "reference_annotations_as_model_input": False, "recipes_as_model_input": False},
        "model": model_info,
        "inference": {"seconds_total": inference_seconds, "seconds_per_clip": inference_seconds / len(clips), "runtime_backend": "onnxruntime CPUExecutionProvider", "frame_seconds": FRAME_SECONDS, "score_is_uncalibrated": True},
        "ontology_mapping": {"policy": "strict token match; ambiguous and generic AudioSet labels excluded", "class_count": len(PILOT_CLASSES), "mapped_labels_by_class": mapping_inventory, "unsupported_audio_set_labels": len(labels) - sum(len(items) for items in mapping_inventory.values())},
        "clip_level_recognition": clip_metrics,
        "event_metrics_by_score_and_temporal_iou": event_metrics,
        "predefined_thresholds": {"score": list(SCORE_THRESHOLDS), "temporal_iou": list(TEMPORAL_IOU_THRESHOLDS), "clip_score": CLIP_SCORE_THRESHOLD},
        "comparison_with_phase5a_r": comparative_snapshot(),
        "selection_policy": "No threshold or checkpoint was selected as final; all settings are development-only sensitivity measurements.",
        "limitations": [
            "AudioSet pretraining creates unverifiable source and acoustic-content overlap risk; contamination-free pretraining is not claimed.",
            "The mirror's MIT license file was verified, but training-data and upstream weight provenance remain separately constrained.",
            "Frame boundaries are quantized to 40 ms and scores are not calibrated.",
            "Reference annotations are provisional and pending human review; metrics are not final benchmark results.",
            "Detector failure is not interpreted as evidence of event absence.",
        ],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    json_dump(summary, output_root / "phase5a_r2_frame_mn10_summary.json")
    jsonl_dump(selected_graphs, output_root / "frame_mn10_graphs_score_0.20.jsonl")
    jsonl_dump([
        {"audio_id": clip["audio_id"], "segments": segments_by_score[f"{CLIP_SCORE_THRESHOLD:.2f}"].get(clip["audio_id"], [])}
        for clip in clips
    ], output_root / "frame_mn10_segments_score_0.20.jsonl")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frame_mn10 on the AudioQuest development split only")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    print(json.dumps(run(args.output_root), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
