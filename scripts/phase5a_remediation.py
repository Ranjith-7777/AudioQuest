"""Phase 5A-R acoustic grounding failure analysis.

This script preserves the Phase 5A AST result as an immutable negative
baseline, audits the audio/model path, evaluates full AST target-class scores,
tests shorter windows, and evaluates zero-shot CLAP over cached raw-audio
windows. All experiments are development-only and use no reference event
fields as model inputs.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.io import wavfile

try:
    from scripts.phase2_common import jsonl_read, read_audio
    from scripts.phase3a_clap_baseline import DEFAULT_HF_CACHE, load_development_inputs, PROJECT
    from scripts.phase3b_audio_text_baselines import checkpoint_manifest, label_for
    from scripts.phase5a_acoustic_graph import (
        DEFAULT_MATCHING_IOU,
        GRAPH_SCHEMA_PATH,
        PILOT_CLASSES,
        build_audio_graph,
        build_oracle_graph,
        evaluate_graphs,
        load_development_annotations,
        load_local_ast_model,
        make_windows,
        map_audioset_label,
        validate_graphs,
        _processor_inputs,
    )
except ModuleNotFoundError:  # pragma: no cover
    from phase2_common import jsonl_read, read_audio
    from phase3a_clap_baseline import DEFAULT_HF_CACHE, load_development_inputs, PROJECT
    from phase3b_audio_text_baselines import checkpoint_manifest, label_for
    from phase5a_acoustic_graph import (
        DEFAULT_MATCHING_IOU,
        GRAPH_SCHEMA_PATH,
        PILOT_CLASSES,
        build_audio_graph,
        build_oracle_graph,
        evaluate_graphs,
        load_development_annotations,
        load_local_ast_model,
        make_windows,
        map_audioset_label,
        validate_graphs,
        _processor_inputs,
    )


OUTPUT_ROOT = PROJECT / "tmp" / "phase5a_remediation"
BASELINE_ROOT = PROJECT / "tmp" / "phase5a_acoustic_graph"
AST_CACHE_META = PROJECT / "tmp" / "phase3b_audio_text" / "audio_text_cache_meta.json"
CLAP_CACHE_META = PROJECT / "tmp" / "phase3a_clap" / "embedding_cache_meta.json"
CLAP_WINDOW_EMBEDDINGS = PROJECT / "tmp" / "phase3a_clap" / "window_audio_embeddings.npy"
CLAP_WINDOW_INDEX = PROJECT / "tmp" / "phase3a_clap" / "window_index.jsonl"
TARGET_SAMPLE_RATE = 16000
CLAP_SAMPLE_RATE = 48000
CLASS_THRESHOLD = 0.10
CLAP_THRESHOLD = 0.50
MATCHING_IOU = DEFAULT_MATCHING_IOU


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def json_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def jsonl_dump(records: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def audit_audio_preprocessing(clips: list[dict[str, Any]]) -> dict[str, Any]:
    raw_sample_rates: Counter[str] = Counter()
    raw_lengths: Counter[str] = Counter()
    channels: Counter[str] = Counter()
    peaks: list[float] = []
    rms_values: list[float] = []
    normalized_lengths_16k: Counter[str] = Counter()
    normalized_lengths_48k: Counter[str] = Counter()
    normalized_peaks: list[float] = []
    finite = True
    for clip in clips:
        path = PROJECT / clip["audio_path"]
        sample_rate, data = wavfile.read(str(path))
        raw_sample_rates[str(sample_rate)] += 1
        raw_lengths[str(len(data))] += 1
        channels[str(data.shape[1] if data.ndim == 2 else 1)] += 1
        raw_float = data.astype(np.float32)
        if np.issubdtype(data.dtype, np.integer):
            info = np.iinfo(data.dtype)
            raw_float = raw_float / float(max(abs(info.min), info.max))
        if raw_float.ndim == 2:
            raw_float = raw_float.mean(axis=1)
        peaks.append(float(np.max(np.abs(raw_float), initial=0.0)))
        rms_values.append(float(np.sqrt(np.mean(np.square(raw_float), dtype=np.float64))))
        waveform16, sr16 = read_audio(path, target_sr=TARGET_SAMPLE_RATE)
        waveform48, sr48 = read_audio(path, target_sr=CLAP_SAMPLE_RATE)
        normalized_lengths_16k[str(len(waveform16))] += 1
        normalized_lengths_48k[str(len(waveform48))] += 1
        normalized_peaks.append(float(np.max(np.abs(waveform16), initial=0.0)))
        finite = finite and bool(np.isfinite(waveform16).all()) and bool(np.isfinite(waveform48).all()) and sr16 == TARGET_SAMPLE_RATE and sr48 == CLAP_SAMPLE_RATE
    return {
        "clip_count": len(clips),
        "raw_sample_rates": dict(raw_sample_rates),
        "raw_lengths": dict(raw_lengths),
        "channels": dict(channels),
        "raw_peak": {"min": min(peaks), "median": float(np.median(peaks)), "max": max(peaks)},
        "raw_rms": {"min": min(rms_values), "median": float(np.median(rms_values)), "max": max(rms_values)},
        "normalized_16k_lengths": dict(normalized_lengths_16k),
        "normalized_48k_lengths": dict(normalized_lengths_48k),
        "normalized_16k_peak": {"min": min(normalized_peaks), "median": float(np.median(normalized_peaks)), "max": max(normalized_peaks)},
        "finite_and_expected_rates": finite,
        "normalization_policy": "phase2_common.read_audio: mono, finite, peak-clipped, deterministic polyphase resampling",
    }


def audit_matching(baseline_graphs: list[dict[str, Any]], annotations: list[dict[str, Any]]) -> dict[str, Any]:
    recomputed = evaluate_graphs(baseline_graphs, annotations, MATCHING_IOU)
    oracle_graphs = [build_oracle_graph(annotation) for annotation in annotations]
    validate_graphs(oracle_graphs)
    oracle_metrics = evaluate_graphs(oracle_graphs, annotations, MATCHING_IOU)
    baseline_summary_path = BASELINE_ROOT / "phase5a_summary.json"
    baseline_summary = json.loads(baseline_summary_path.read_text(encoding="utf-8")) if baseline_summary_path.exists() else {}
    return {
        "matching_function": "same-class one-to-one greedy pairs sorted by descending interval IoU, then stable IDs",
        "matching_iou_threshold": MATCHING_IOU,
        "preserved_baseline_reported_f1": baseline_summary.get("evaluation", {}).get("overall", {}).get("event_detection", {}).get("f1", 0.004484304932735426),
        "recomputed_baseline_f1": recomputed["overall"]["event_detection"]["f1"],
        "recomputed_baseline_metrics": recomputed["overall"],
        "oracle_self_check_f1": oracle_metrics["overall"]["event_detection"]["f1"],
        "oracle_self_check_mean_iou": oracle_metrics["overall"]["mean_interval_iou"],
        "oracle_graph_is_diagnostic_only": True,
    }


def audit_ontology(model: Any) -> dict[str, Any]:
    labels = getattr(model.config, "id2label", {})
    mapping_counts: Counter[str] = Counter()
    class_labels: dict[str, list[str]] = defaultdict(list)
    for index in range(len(labels)):
        label = label_for(labels, index)
        mapped_class, status = map_audioset_label(label, strict=True)
        mapping_counts[status] += 1
        if mapped_class:
            class_labels[mapped_class].append(label)
    return {
        "audioset_label_count": len(labels),
        "mapping_counts": dict(mapping_counts),
        "mapped_labels_by_pilot_class": {class_name: sorted(set(values)) for class_name, values in sorted(class_labels.items())},
        "pilot_classes_without_audioset_mapping": sorted(set(PILOT_CLASSES) - set(class_labels)),
        "mapping_policy": "conservative substring mapping; generic labels remain unmapped",
    }


def model_input_shape_audit(processor: Any, model_sample_rate: int, clips: list[dict[str, Any]]) -> dict[str, Any]:
    waveform, actual_sr = read_audio(PROJECT / clips[0]["audio_path"], target_sr=model_sample_rate)
    inputs = _processor_inputs(processor, [waveform], model_sample_rate)
    return {
        "sample_audio_id": clips[0]["audio_id"],
        "waveform_shape": list(waveform.shape),
        "waveform_dtype": str(waveform.dtype),
        "waveform_sample_rate": actual_sr,
        "processor_tensor_shapes": {key: list(value.shape) for key, value in inputs.items() if hasattr(value, "shape")},
        "processor_tensor_dtypes": {key: str(value.dtype) for key, value in inputs.items() if hasattr(value, "dtype")},
    }


def _class_scores_from_logits(logits: Any, labels: Any, torch: Any) -> tuple[list[dict[str, Any]], dict[str, float]]:
    probabilities = torch.sigmoid(logits).detach().cpu().numpy()
    global_labels: list[dict[str, Any]] = []
    best_by_class: dict[str, dict[str, Any]] = {}
    for index, score in enumerate(probabilities):
        label = label_for(labels, index)
        mapped_class, mapping_status = map_audioset_label(label, strict=True)
        item = {"source_label": label, "score": float(score), "mapped_class": mapped_class, "mapping_status": mapping_status}
        global_labels.append(item)
        if mapped_class and mapping_status == "heuristic_supported":
            if mapped_class not in best_by_class or float(score) > best_by_class[mapped_class]["score"]:
                best_by_class[mapped_class] = item
    top_global = sorted(global_labels, key=lambda item: (-item["score"], _normalize(item["source_label"])))[:20]
    by_key = {(item["source_label"], item["mapped_class"]): item for item in top_global}
    for item in best_by_class.values():
        by_key[(item["source_label"], item["mapped_class"])] = item
    target_labels = sorted(by_key.values(), key=lambda item: (-item["score"], _normalize(item["source_label"])))
    class_scores = {class_name: float(best_by_class[class_name]["score"]) if class_name in best_by_class else 0.0 for class_name in PILOT_CLASSES}
    return target_labels, class_scores


def infer_ast_windows(
    clips: list[dict[str, Any]],
    processor: Any,
    model: Any,
    torch: Any,
    model_sample_rate: int,
    window_seconds: float,
    hop_seconds: float,
    batch_size: int,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    labels = getattr(model.config, "id2label", {})
    device = next(model.parameters()).device
    records: list[dict[str, Any]] = []
    for clip in clips:
        waveform, actual_sr = read_audio(PROJECT / clip["audio_path"], target_sr=model_sample_rate)
        if actual_sr != model_sample_rate:
            raise RuntimeError("AST resampling mismatch")
        for window_index, start, end, values in make_windows(waveform, actual_sr, window_seconds, hop_seconds):
            records.append({"audio_id": clip["audio_id"], "window_index": window_index, "start_seconds": start, "end_seconds": end, "values": values})
    output: dict[str, list[dict[str, Any]]] = defaultdict(list)
    started = time.perf_counter()
    for offset in range(0, len(records), batch_size):
        batch = records[offset : offset + batch_size]
        inputs = _processor_inputs(processor, [item["values"] for item in batch], model_sample_rate)
        inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits
        for item, row in zip(batch, logits):
            labels_for_graph, class_scores = _class_scores_from_logits(row, labels, torch)
            output[item["audio_id"]].append(
                {
                    "window_index": item["window_index"],
                    "start_seconds": item["start_seconds"],
                    "end_seconds": item["end_seconds"],
                    "top_labels": labels_for_graph,
                    "all_target_class_scores": class_scores,
                }
            )
    return {audio_id: sorted(rows, key=lambda item: item["window_index"]) for audio_id, rows in output.items()}, time.perf_counter() - started


def _class_presence_metrics(
    window_predictions: dict[str, list[dict[str, Any]]],
    annotations: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    gold_by_id = {annotation["audio_id"]: annotation for annotation in annotations}
    tp = fp = fn = 0
    by_class: dict[str, dict[str, int]] = {class_name: {"tp": 0, "fp": 0, "fn": 0} for class_name in PILOT_CLASSES}
    for audio_id, rows in sorted(window_predictions.items()):
        predicted_classes = {
            class_name
            for class_name in PILOT_CLASSES
            if max((float(row.get("all_target_class_scores", {}).get(class_name, 0.0)) for row in rows), default=0.0) >= threshold
        }
        gold_classes = {event["event_class"] for event in gold_by_id[audio_id].get("events", [])}
        for class_name in PILOT_CLASSES:
            present_pred = class_name in predicted_classes
            present_gold = class_name in gold_classes
            if present_pred and present_gold:
                tp += 1
                by_class[class_name]["tp"] += 1
            elif present_pred:
                fp += 1
                by_class[class_name]["fp"] += 1
            elif present_gold:
                fn += 1
                by_class[class_name]["fn"] += 1
    def prf(t: int, f_p: int, f_n: int) -> dict[str, float]:
        precision = t / (t + f_p) if t + f_p else 0.0
        recall = t / (t + f_n) if t + f_n else 0.0
        return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
    return {
        "threshold": threshold,
        "clip_class_pairs": len(annotations) * len(PILOT_CLASSES),
        "overall": prf(tp, fp, fn),
        "counts": {"tp": tp, "fp": fp, "fn": fn},
        "by_class": {class_name: {**counts, "metrics": prf(counts["tp"], counts["fp"], counts["fn"])} for class_name, counts in by_class.items()},
    }


def _graphs_from_predictions(
    clips: list[dict[str, Any]],
    predictions: dict[str, list[dict[str, Any]]],
    model_info: dict[str, Any],
    configuration: dict[str, Any],
) -> list[dict[str, Any]]:
    graphs: list[dict[str, Any]] = []
    for clip in clips:
        waveform, actual_sr = read_audio(PROJECT / clip["audio_path"], target_sr=model_info["sample_rate"])
        graphs.append(
            build_audio_graph(
                clip["audio_id"], waveform, actual_sr, window_predictions=predictions.get(clip["audio_id"], []), split="development", model=model_info, configuration=configuration
            )
        )
    validate_graphs(graphs)
    return graphs


def _load_local_clap() -> tuple[Any, Any, Any, dict[str, Any]]:
    if not CLAP_CACHE_META.exists():
        raise RuntimeError("Existing Phase 3A CLAP cache metadata is missing")
    cache_meta = json.loads(CLAP_CACHE_META.read_text(encoding="utf-8"))
    revision = cache_meta["snapshot_revision"]
    snapshot = DEFAULT_HF_CACHE / "models--laion--clap-htsat-unfused" / "snapshots" / revision
    if not snapshot.exists():
        raise RuntimeError(f"Existing CLAP snapshot is not locally cached: {snapshot}")
    import torch
    from transformers import AutoProcessor, ClapModel
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    model = ClapModel.from_pretrained(snapshot, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    files, size, digest = checkpoint_manifest(snapshot)
    info = {
        "model_id": "laion/clap-htsat-unfused",
        "license": "Apache-2.0",
        "snapshot_revision": revision,
        "checkpoint_files": files,
        "checkpoint_size_bytes": size,
        "checkpoint_sha256_manifest": digest,
        "sample_rate": int(cache_meta["model_sampling_rate"]),
        "device": str(device),
        "audio_embeddings_reused_from_phase3a": True,
        "text_prompts_generated_in_phase5a_remediation": True,
    }
    return processor, model, torch, info


def _encode_clap_prompts(processor: Any, model: Any, torch: Any) -> tuple[np.ndarray, dict[str, list[str]]]:
    aliases = {
        "Alarm_bell_ringing": ["alarm bell ringing", "bell ringing"],
        "Blender": ["blender"],
        "Cat": ["cat meowing", "cat"],
        "Dishes": ["dishes clattering", "dishes"],
        "Dog": ["dog barking", "dog"],
        "Electric_shaver_toothbrush": ["electric toothbrush", "electric shaver"],
        "Frying": ["food frying", "frying"],
        "Running_water": ["running water", "water flowing"],
        "Speech": ["human speech", "people talking"],
        "Vacuum_cleaner": ["vacuum cleaner", "vacuum"],
    }
    prompts: list[str] = []
    prompt_classes: list[str] = []
    for class_name in PILOT_CLASSES:
        for alias in aliases[class_name]:
            prompts.extend([f"a recording of {alias}", f"the sound of {alias}", f"an audio clip containing {alias}"])
            prompt_classes.extend([class_name] * 3)
    device = next(model.parameters()).device
    inputs = processor(text=prompts, return_tensors="pt", padding=True, truncation=True)
    inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
    with torch.inference_mode():
        pooled = model.text_model(**inputs).pooler_output
        projected = model.text_projection(pooled)
        projected = torch.nn.functional.normalize(projected, dim=-1).detach().cpu().numpy().astype(np.float32)
    class_embeddings: dict[str, np.ndarray] = {}
    for class_name in PILOT_CLASSES:
        class_embeddings[class_name] = projected[np.asarray([index for index, value in enumerate(prompt_classes) if value == class_name])].mean(axis=0)
        class_embeddings[class_name] /= max(float(np.linalg.norm(class_embeddings[class_name])), 1e-12)
    return np.stack([class_embeddings[class_name] for class_name in PILOT_CLASSES]), aliases


def run_clap_window_detector(clips: list[dict[str, Any]], annotations: list[dict[str, Any]]) -> dict[str, Any]:
    metadata = json.loads(CLAP_CACHE_META.read_text(encoding="utf-8"))
    if metadata.get("candidate_count") != 100 or metadata.get("window_count", 300) not in {300, None}:
        raise ValueError("Phase 3A CLAP cache does not match the 100-clip development window set")
    audio_embeddings = np.load(CLAP_WINDOW_EMBEDDINGS)
    window_index = jsonl_read(CLAP_WINDOW_INDEX)
    if audio_embeddings.shape[0] != len(window_index) or audio_embeddings.shape[0] != 300:
        raise ValueError("Phase 3A CLAP window cache shape mismatch")
    allowed_ids = {clip["audio_id"] for clip in clips}
    if {item["audio_id"] for item in window_index} - allowed_ids:
        raise ValueError("CLAP window cache contains non-development audio")
    processor, model, torch, model_info = _load_local_clap()
    started = time.perf_counter()
    prompt_embeddings, aliases = _encode_clap_prompts(processor, model, torch)
    cosine_scores = audio_embeddings @ prompt_embeddings.T
    normalized_scores = np.clip((cosine_scores + 1.0) / 2.0, 0.0, 1.0)
    predictions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row, index_record in zip(normalized_scores, window_index):
        predictions[index_record["audio_id"]].append(
            {
                "window_index": index_record["window_index"],
                "start_seconds": index_record["start_seconds"],
                "end_seconds": index_record["end_seconds"],
                "top_labels": [
                    {"source_label": class_name, "score": float(row[class_index]), "mapped_class": class_name, "mapping_status": "heuristic_supported"}
                    for class_index, class_name in enumerate(PILOT_CLASSES)
                ],
                "all_target_class_scores": {class_name: float(row[class_index]) for class_index, class_name in enumerate(PILOT_CLASSES)},
            }
        )
    configuration = {
        "window_seconds": metadata["window_seconds"],
        "hop_seconds": metadata["hop_seconds"],
        "prompt_templates": 3,
        "score_space": "(cosine + 1) / 2",
        "score_threshold": CLAP_THRESHOLD,
        "mapping_mode": "strict_token_v1",
        "threshold_status": "development_only_provisional_not_calibrated",
        "audio_embeddings_reused_from_phase3a": True,
        "ontology_aware_prompts": aliases,
    }
    graphs = _graphs_from_predictions(clips, predictions, model_info, configuration)
    event_metrics = evaluate_graphs(graphs, annotations, MATCHING_IOU)
    class_metrics = _class_presence_metrics(predictions, annotations, CLAP_THRESHOLD)
    return {
        "model": model_info,
        "configuration": configuration,
        "text_prompt_count": sum(len(values) for values in aliases.values()) * 3,
        "predicted_graphs": graphs,
        "window_predictions": predictions,
        "runtime_seconds": time.perf_counter() - started,
        "event_metrics": event_metrics,
        "class_presence_metrics": class_metrics,
    }


def _source_isolation_audit(
    annotations: list[dict[str, Any]],
    model: Any,
    processor: Any,
    torch: Any,
    model_info: dict[str, Any],
    full_predictions: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    chosen: dict[str, dict[str, Any]] = {}
    for annotation in annotations:
        for event in annotation.get("events", []):
            if event["event_class"] in chosen or not event.get("source_path"):
                continue
            source_path = PROJECT / event["source_path"]
            if source_path.exists():
                chosen[event["event_class"]] = {"annotation": annotation, "event": event, "source_path": source_path}
    records: list[dict[str, Any]] = []
    labels = getattr(model.config, "id2label", {})
    device = next(model.parameters()).device
    for class_name in PILOT_CLASSES:
        item = chosen.get(class_name)
        if not item:
            records.append({"event_class": class_name, "status": "missing_eligible_source"})
            continue
        source_waveform, sr = read_audio(item["source_path"], target_sr=model_info["sample_rate"])
        interval = item["event"].get("source_interval", {})
        start = max(0, int(round(float(interval.get("start_seconds", 0.0)) * sr)))
        end = min(len(source_waveform), int(round(float(interval.get("end_seconds", len(source_waveform) / sr)) * sr)))
        isolated = source_waveform[start:end]
        inputs = _processor_inputs(processor, [isolated], model_info["sample_rate"])
        inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits[0]
        _, isolated_scores = _class_scores_from_logits(logits, labels, torch)
        mixture_rows = full_predictions[item["annotation"]["audio_id"]]
        mixture_scores = {target: max((float(row.get("all_target_class_scores", {}).get(target, 0.0)) for row in mixture_rows), default=0.0) for target in PILOT_CLASSES}
        isolated_rank = 1 + sorted(PILOT_CLASSES, key=lambda target: (-isolated_scores[target], target)).index(class_name)
        mixture_rank = 1 + sorted(PILOT_CLASSES, key=lambda target: (-mixture_scores[target], target)).index(class_name)
        records.append(
            {
                "event_class": class_name,
                "status": "evaluated",
                "source_recording_id": item["event"].get("source_recording_id"),
                "source_interval_seconds": interval,
                "mixture_audio_id": item["annotation"]["audio_id"],
                "isolated_target_score": isolated_scores[class_name],
                "mixture_target_score": mixture_scores[class_name],
                "score_delta_mixture_minus_isolated": mixture_scores[class_name] - isolated_scores[class_name],
                "isolated_target_rank_among_pilot_classes": isolated_rank,
                "mixture_target_rank_among_pilot_classes": mixture_rank,
            }
        )
    evaluated = [record for record in records if record["status"] == "evaluated"]
    return {
        "selected_class_count": len(evaluated),
        "isolated_target_top1_accuracy": sum(record["isolated_target_rank_among_pilot_classes"] == 1 for record in evaluated) / len(evaluated) if evaluated else None,
        "mixture_target_top1_accuracy": sum(record["mixture_target_rank_among_pilot_classes"] == 1 for record in evaluated) / len(evaluated) if evaluated else None,
        "records": records,
        "model_input_policy": "source segments selected from development provenance for post-hoc diagnostics; source labels never enter model inputs",
    }


def run_remediation(output_root: Path = OUTPUT_ROOT, batch_size: int = 32) -> dict[str, Any]:
    clips, _, _ = load_development_inputs()
    annotations = load_development_annotations({clip["audio_id"] for clip in clips})
    baseline_graph_path = BASELINE_ROOT / "predicted_acoustic_graphs.jsonl"
    if not baseline_graph_path.exists():
        raise RuntimeError("Preserved Phase 5A predicted graph output is required for baseline audit")
    baseline_graphs = jsonl_read(baseline_graph_path)
    baseline_summary = json.loads((BASELINE_ROOT / "phase5a_summary.json").read_text(encoding="utf-8"))
    preprocessing_audit = audit_audio_preprocessing(clips)
    matching_audit = audit_matching(baseline_graphs, annotations)
    processor, ast_model, ast_torch, ast_info = load_local_ast_model()
    input_audit = model_input_shape_audit(processor, ast_info["sample_rate"], clips)
    ontology_audit = audit_ontology(ast_model)
    print("AST audit complete; running full-clip target scores")
    full_predictions, full_seconds = infer_ast_windows(clips, processor, ast_model, ast_torch, ast_info["sample_rate"], 10.0, 10.0, batch_size)
    short_predictions, short_seconds = infer_ast_windows(clips, processor, ast_model, ast_torch, ast_info["sample_rate"], 2.0, 1.0, batch_size)
    ast_configs: dict[str, Any] = {}
    for name, predictions, seconds, window, hop in [
        ("ast_full_clip_10s", full_predictions, full_seconds, 10.0, 10.0),
        ("ast_short_overlapping_2s_1s", short_predictions, short_seconds, 2.0, 1.0),
    ]:
        config = {"window_seconds": window, "hop_seconds": hop, "score_threshold": CLASS_THRESHOLD, "nms_iou": 0.5, "max_proposals_per_class": 8, "all_target_class_scores_used_before_global_top_k": True, "mapping_mode": "strict_token_v1", "threshold_status": "development_only"}
        graphs = _graphs_from_predictions(clips, predictions, ast_info, config)
        ast_configs[name] = {
            "configuration": config,
            "inference_seconds": seconds,
            "predicted_graphs": graphs,
            "event_metrics": evaluate_graphs(graphs, annotations, MATCHING_IOU),
            "class_presence_metrics": _class_presence_metrics(predictions, annotations, CLASS_THRESHOLD),
            "window_predictions": predictions,
        }
    isolated_audit = _source_isolation_audit(annotations, ast_model, processor, ast_torch, ast_info, full_predictions)
    del ast_model, processor
    gc.collect()
    print("AST comparisons complete; running cached CLAP prompt scoring")
    clap = run_clap_window_detector(clips, annotations)
    summary = {
        "schema_version": "audioquest.phase5a.remediation.v1",
        "created_at": now(),
        "status": "PHASE_5A_REMEDIATION_COMPLETE_DEVELOPMENT_ONLY_PENDING_MODEL_SELECTION_APPROVAL",
        "normative_reference": "docs/RRD.pdf",
        "scope": {"split": "development", "clip_count": 100, "heldout_accessed": False, "ground_truth_used_as_model_input": False, "recipes_used_as_model_input": False},
        "preserved_negative_baseline": {
            "source": "Phase 5A AST report and predicted graph cache",
            "event_f1": baseline_summary["evaluation"]["overall"]["event_detection"]["f1"],
            "event_precision": baseline_summary["evaluation"]["overall"]["event_detection"]["precision"],
            "event_recall": baseline_summary["evaluation"]["overall"]["event_detection"]["recall"],
            "configuration": baseline_summary["configuration"],
            "immutable_for_comparison": True,
        },
        "audits": {"audio_preprocessing": preprocessing_audit, "matching": matching_audit, "ontology": ontology_audit, "model_input": input_audit},
        "ast_comparisons": {
            name: {key: value for key, value in result.items() if key not in {"predicted_graphs", "window_predictions"}}
            for name, result in ast_configs.items()
        },
        "source_isolation_audit": isolated_audit,
        "clap_comparison": {key: value for key, value in clap.items() if key not in {"predicted_graphs", "window_predictions"}},
        "candidate_checkpoints": [
            {
                "name": "PretrainedSED frame_mn10 / frame-mn10-sed-onnx",
                "role": "dedicated frame-level SED candidate",
                "reported_parameters": 3_830_000,
                "reported_output": "447 AudioSet classes at 40 ms frames",
                "sample_rate": 16000,
                "reported_size_bytes": 14850000,
                "license": "MIT on the ONNX mirror; upstream weight licensing requires confirmation",
                "training_source": "AudioSet frame-level strong labels; source audio from YouTube uploaders",
                "DESED_overlap_risk": "AudioSet-derived labels and possible source overlap require audit; no contamination-free guarantee",
                "downloaded": False,
                "decision": "candidate_requires_explicit_approval",
                "provenance_url": "https://huggingface.co/Abhinavbilla/frame-mn10-sed-onnx",
            },
            {
                "name": "DCASE 2024 DESED_task baseline",
                "role": "DESED-specific baseline checkpoint",
                "reported_size_bytes": 133300000,
                "license": "CC BY 4.0 on Zenodo record; verify code/checkpoint redistribution terms",
                "training_source": "DESED/MAESTRO plus AudioSet strong baseline recipe",
                "DESED_overlap_risk": "direct DESED training and likely benchmark-family overlap; not suitable for leakage-free evaluation without explicit scope decision",
                "downloaded": False,
                "decision": "not_downloaded_due_to_direct_DESED_overlap_and_approval_gate",
                "provenance_url": "https://zenodo.org/records/11280943",
            },
        ],
        "gpu_environment": {
            "hardware": "NVIDIA GeForce RTX 4070 Laptop GPU",
            "vram_bytes": 8188 * 1024 * 1024,
            "driver_version": "592.00",
            "host_ram_bytes": 16779792384,
            "current_environment": "PyTorch 2.13.0+cpu; CUDA unavailable",
            "separate_environment_path": "D:/Ranjith/Amrita/SEM_6/NLP/Project/AudioQuest_gpu_env",
            "cuda_pytorch_install": "stalled during 2.6 GB wheel transfer and was stopped; current environment was not changed",
            "onnxruntime_gpu_install": "stalled during 157.8 MB wheel transfer and was stopped; no new model or runtime was committed",
            "compatibility_decision": "hardware compatible; GPU software environment remains unverified until package transfer succeeds",
        },
        "limitations": [
            "All threshold and window exploration is development-only and not final calibration.",
            "AST scores are uncalibrated and missed detections are not absences.",
            "CLAP audio embeddings were reused from the existing 5 s/2.5 s raw-audio cache; only ontology-aware text prompts were newly encoded.",
            "No dedicated SED checkpoint was downloaded because of transfer failure, provenance/overlap review and approval requirements.",
            "No supervised detector was trained; approval is required before training on development source groups.",
            "Human verification remains pending and the benchmark is not frozen.",
        ],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    json_dump(summary, output_root / "phase5a_remediation_summary.json")
    json_dump({"preprocessing": preprocessing_audit, "matching": matching_audit, "ontology": ontology_audit, "model_input": input_audit}, output_root / "audits.json")
    for name, result in ast_configs.items():
        jsonl_dump(result["predicted_graphs"], output_root / f"{name}_graphs.jsonl")
        jsonl_dump([{"audio_id": audio_id, "window_predictions": rows} for audio_id, rows in sorted(result["window_predictions"].items())], output_root / f"{name}_window_predictions.jsonl")
    jsonl_dump(clap["predicted_graphs"], output_root / "clap_sliding_window_graphs.jsonl")
    jsonl_dump([{"audio_id": audio_id, "window_predictions": rows} for audio_id, rows in sorted(clap["window_predictions"].items())], output_root / "clap_window_predictions.jsonl")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5A-R development-only acoustic grounding remediation")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    summary = run_remediation(args.output_root, args.batch_size)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
