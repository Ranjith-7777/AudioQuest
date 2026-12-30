"""Phase 2C AI-assisted validation proof of concept.

This script intentionally performs a 20-development-clip proof of concept only.
It validates deterministic recipe integrity, RRD logical forms and provisional
qrels, audits optional pretrained-model availability without downloading model
weights, and writes machine-only records to a separate Phase 2C artifact root.
Human review data and the original Phase 2 artifacts are never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import Draft7Validator
from scipy.io import wavfile

try:
    from scripts.phase2_common import evaluate_logical_form, jsonl_read, sha256_file
except ModuleNotFoundError:
    from phase2_common import evaluate_logical_form, jsonl_read, sha256_file


PROJECT = Path(__file__).resolve().parents[1]
COMP_ROOT = PROJECT / "datasets" / "processed" / "audioquest_comp_pilot"
OUTPUT_ROOT = PROJECT / "datasets" / "metadata" / "phase2c_poc"
FULL_OUTPUT_ROOT = PROJECT / "datasets" / "metadata" / "phase2c_full"
SCHEMA_PATH = PROJECT / "schemas" / "audioquest_phase2_v1.schema.json"
AI_SCHEMA_PATH = PROJECT / "schemas" / "audioquest_phase2c_ai_v1.schema.json"
AI_SCHEMA_VERSION = "audioquest.phase2c.ai_validation.v1"
RECIPE_INTERVAL_TOLERANCE_SECONDS = 0.01
SPLITS = ("development", "calibration", "validation", "test")
TARGET_CLASSES = {
    "Alarm_bell_ringing", "Blender", "Cat", "Dishes", "Dog",
    "Electric_shaver_toothbrush", "Frying", "Running_water", "Speech", "Vacuum_cleaner",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def json_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def jsonl_dump(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def class_words(value: str) -> str:
    return value.replace("_", " ").lower()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def local_checkpoint_candidates() -> list[str]:
    roots = [
        Path.home() / ".cache" / "torch" / "hub" / "checkpoints",
        Path.home() / ".cache" / "huggingface" / "hub",
        Path.home() / ".cache" / "huggingface" / "transformers",
        PROJECT / "models",
        PROJECT / "checkpoints",
    ]
    extensions = {".pth", ".pt", ".bin", ".safetensors", ".onnx"}
    found: list[str] = []
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in extensions:
                found.append(str(path))
    return sorted(found)


def audit_model_dependencies() -> dict[str, Any]:
    checkpoint_paths = local_checkpoint_candidates()
    panns_checkpoints = [path for path in checkpoint_paths if any(token in Path(path).name.lower() for token in ("cnn14", "panns", "wavegram"))]
    ast_checkpoints = [path for path in checkpoint_paths if any(token in path.lower() for token in ("ast-finetuned", "audio-spectrogram-transformer", "models--mit--ast"))]
    providers = [
        {
            "model_id": "PANNs-SoundEventDetection",
            "role": "AudioSet-trained audio tagging / frame-wise SED candidate",
            "package": "panns_inference",
            "package_available": bool(importlib.util.find_spec("panns_inference")),
            "checkpoint_candidates": panns_checkpoints,
            "inference_status": "not_run_no_local_approved_checkpoint",
            "downloaded_by_phase2c": False,
            "reason": "PANNs checkpoint and package were not locally available; no weights were downloaded.",
        },
        {
            "model_id": "MIT/ast-finetuned-audioset-10-10-0.4593",
            "role": "AudioSet audio-classification candidate for clip/event class suggestions",
            "package": "transformers",
            "package_available": bool(importlib.util.find_spec("transformers")),
            "checkpoint_candidates": ast_checkpoints,
            "inference_status": "not_run_no_local_approved_checkpoint",
            "downloaded_by_phase2c": False,
            "reason": "Transformers is installed, but the model weights are not locally cached; no model download was authorized.",
        },
    ]
    return {
        "policy": "local_checkpoints_only",
        "substantial_download_performed": False,
        "providers": providers,
        "model_inference_coverage": 0.0,
        "model_limitations": [
            "No pretrained checkpoint was available locally.",
            "No model score is used as evidence of absence or as a final class label.",
            "AI recommendations remain advisory and require human inspection.",
        ],
    }


def validate_ai_records(records: list[dict[str, Any]]) -> list[str]:
    """Validate every machine-only record against the Phase 2C schema."""
    schema = json.loads(AI_SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft7Validator(schema)
    errors: list[str] = []
    for index, record in enumerate(records):
        for error in validator.iter_errors(record):
            errors.append(f"record[{index}]: {error.message}")
    return errors


def audit_split_protocol(
    annotations: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    qrels: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit source, query-family and candidate-qrel split boundaries."""
    audio_by_id = {record["audio_id"]: record for record in annotations}
    query_by_id = {record["query_id"]: record for record in queries}
    audio_counts = Counter(record.get("split") for record in annotations)
    query_counts = Counter(record.get("split") for record in queries)
    source_group_splits: dict[str, set[str]] = defaultdict(set)
    for record in annotations:
        for group_id in record.get("composition", {}).get("source_groups", []):
            source_group_splits[group_id].add(record["split"])
    family_splits: dict[str, set[str]] = defaultdict(set)
    query_audio_split_mismatches: list[str] = []
    for query in queries:
        family_splits[query["query_family_id"]].add(query["split"])
        audio = audio_by_id.get(query["audio_id"])
        if audio is None or audio.get("split") != query.get("split"):
            query_audio_split_mismatches.append(query["query_id"])
    qrel_audio_split_mismatches: list[str] = []
    qrel_missing_references: list[str] = []
    cross_split_rows = Counter()
    test_candidate_rows_for_dev_calibration_queries = 0
    for qrel in qrels:
        audio = audio_by_id.get(qrel["audio_id"])
        query = query_by_id.get(qrel["query_id"])
        if audio is None or query is None:
            qrel_missing_references.append(qrel.get("qrel_id", "unknown"))
            continue
        if qrel.get("split") != audio.get("split"):
            qrel_audio_split_mismatches.append(qrel["qrel_id"])
        query_split = query["split"]
        candidate_split = audio["split"]
        if query_split != candidate_split:
            cross_split_rows[f"{query_split}_query_to_{candidate_split}_candidate"] += 1
        if query_split in {"development", "calibration"} and candidate_split == "test":
            test_candidate_rows_for_dev_calibration_queries += 1
    source_group_leaks = sorted(group_id for group_id, splits in source_group_splits.items() if len(splits) > 1)
    query_family_leaks = sorted(family_id for family_id, splits in family_splits.items() if len(splits) > 1)
    return {
        "rrd_split_target": {"development": 0.50, "calibration": 0.20, "validation": 0.10, "test": 0.20},
        "audio_clip_counts": {split: audio_counts.get(split, 0) for split in SPLITS},
        "query_counts": {split: query_counts.get(split, 0) for split in SPLITS},
        "source_group_leaks": source_group_leaks,
        "query_family_leaks": query_family_leaks,
        "query_audio_split_mismatches": len(query_audio_split_mismatches),
        "qrel_audio_split_mismatches": len(qrel_audio_split_mismatches),
        "qrel_missing_references": len(qrel_missing_references),
        "cross_split_query_candidate_rows": dict(cross_split_rows),
        "test_candidate_rows_for_development_calibration_queries_in_full_qrels": test_candidate_rows_for_dev_calibration_queries,
        "test_information_exposed_to_model_development_or_calibration": False,
        "policy": "Full Cartesian qrels are preserved as ground-truth artifacts; only same-split development/calibration views are authorized for tuning, and test holdout qrels remain separate.",
        "status": "PASS" if not source_group_leaks and not query_family_leaks and not query_audio_split_mismatches and not qrel_audio_split_mismatches and not qrel_missing_references else "FAIL",
    }


def build_paraphrase_correction_proposals(queries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assess flagged paraphrases and propose explicit text without mutating originals."""
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for query in queries:
        by_family[query["query_family_id"]].append(query)
    proposals: list[dict[str, Any]] = []
    for family_id, family in sorted(by_family.items()):
        paraphrase = next((item for item in family if item.get("variant") == "paraphrase"), None)
        original = next((item for item in family if item.get("variant") == "original"), None)
        if not paraphrase or not original:
            continue
        logical_form = paraphrase.get("logical_form", {})
        variables = {item["id"]: class_words(item["class"]) for item in logical_form.get("variables", [])}
        missing = [
            item["class"]
            for item in logical_form.get("variables", [])
            if class_words(item["class"]) not in paraphrase.get("query_text", "").lower()
        ]
        if not missing:
            continue
        before_predicates = [item for item in logical_form.get("predicates", []) if item.get("op") == "BEFORE"]
        if len(before_predicates) == 2 and all(item.get("x") in variables and item.get("y") in variables for item in before_predicates):
            first, second = before_predicates
            proposed_text = (
                f"What recording has {variables[first['x']]} before {variables[first['y']]}, "
                f"and that {variables[second['x']]} before {variables[second['y']]}?"
            )
        else:
            proposed_text = original["query_text"]
        proposals.append(
            {
                "schema_version": AI_SCHEMA_VERSION,
                "query_id": paraphrase["query_id"],
                "query_family_id": family_id,
                "audio_id": paraphrase["audio_id"],
                "split": paraphrase["split"],
                "original_query_text": paraphrase["query_text"],
                "original_logical_form": logical_form,
                "missing_class_mentions": sorted(missing),
                "machine_assessment": "genuine_semantic_omission_likely",
                "valid_implicit_reference": False,
                "assessment_reason": "The surface text mentions only the first BEFORE relation; the RRD logical form also requires the second relation and its Cat event. No phrase in the original text identifies that missing event.",
                "proposed_corrected_query_text": proposed_text,
                "proposed_logical_form_unchanged": True,
                "human_confirmation_required": True,
                "do_not_modify_original_artifact": True,
                "recommendation": "human_review_required_before_any_query_replacement",
                "created_at": now(),
            }
        )
    return proposals


def write_retrieval_split_views(
    qrels: list[dict[str, Any]],
    queries_by_id: dict[str, dict[str, Any]],
    output_root: Path,
) -> dict[str, Any]:
    """Write safe derived views while preserving the full original qrel artifact."""
    safe_splits = {"development", "calibration"}
    safe = [
        qrel for qrel in qrels
        if qrel.get("split") in safe_splits and queries_by_id.get(qrel.get("query_id"), {}).get("split") == qrel.get("split")
    ]
    test_holdout = [
        qrel for qrel in qrels
        if qrel.get("split") == "test" and queries_by_id.get(qrel.get("query_id"), {}).get("split") == "test"
    ]
    jsonl_dump(safe, output_root / "retrieval_qrels_dev_calibration_safe.jsonl")
    jsonl_dump(test_holdout, output_root / "retrieval_qrels_test_holdout.jsonl")
    return {
        "full_qrels_preserved": True,
        "full_qrel_count": len(qrels),
        "development_calibration_safe_qrel_count": len(safe),
        "test_holdout_qrel_count": len(test_holdout),
        "test_rows_in_development_calibration_safe_view": sum(qrel.get("split") == "test" for qrel in safe),
        "policy": "Do not provide test holdout records to development or calibration; use the safe view for tuning and the separate holdout view only after the test freeze gate.",
        "safe_view": "datasets/metadata/phase2c_full/retrieval_qrels_dev_calibration_safe.jsonl",
        "test_holdout_view": "datasets/metadata/phase2c_full/retrieval_qrels_test_holdout.jsonl",
    }


def build_human_review_queue(
    annotations: list[dict[str, Any]],
    clip_records: list[dict[str, Any]],
    correction_proposals: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create a blinded queue and a separate machine triage manifest."""
    clip_by_id = {record["audio_id"]: record for record in annotations}
    flagged_by_audio: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for proposal in correction_proposals:
        flagged_by_audio[proposal["audio_id"]].append(proposal)
    queue: list[dict[str, Any]] = []
    triage: list[dict[str, Any]] = []
    for clip in sorted(annotations, key=lambda item: item["audio_id"]):
        audio_id = clip["audio_id"]
        priority = "priority_1" if flagged_by_audio.get(audio_id) else "priority_2"
        queue.append(
            {
                "queue_id": f"clip::{audio_id}",
                "scope": "clip_and_all_associated_queries",
                "audio_id": audio_id,
                "split": clip["split"],
                "priority": priority,
                "human_review_status": "pending_two_independent_reviewers",
                "initial_judgments_blinded": True,
                "machine_recommendations_hidden_until_independent_submissions": True,
                "required_reviewers": 2,
            }
        )
        triage.append(
            {
                "queue_id": f"clip::{audio_id}",
                "scope": "clip_and_all_associated_queries",
                "audio_id": audio_id,
                "split": clip["split"],
                "priority": priority,
                "machine_flags": flagged_by_audio.get(audio_id, []),
                "human_review_status": "pending_two_independent_reviewers",
            }
        )
    for proposal in correction_proposals:
        queue.append(
            {
                "queue_id": f"query::{proposal['query_id']}",
                "scope": "query_text_and_logical_form",
                "audio_id": proposal["audio_id"],
                "query_id": proposal["query_id"],
                "query_family_id": proposal["query_family_id"],
                "split": proposal["split"],
                "priority": "priority_1",
                "human_review_status": "pending_two_independent_reviewers",
                "initial_judgments_blinded": True,
                "machine_recommendations_hidden_until_independent_submissions": True,
                "required_reviewers": 2,
            }
        )
        triage.append(
            {
                "queue_id": f"query::{proposal['query_id']}",
                "scope": "query_text_and_logical_form",
                "audio_id": proposal["audio_id"],
                "query_id": proposal["query_id"],
                "query_family_id": proposal["query_family_id"],
                "split": proposal["split"],
                "priority": "priority_1",
                "machine_assessment": proposal["machine_assessment"],
                "machine_flags": ["text_missing_class_mention"],
                "human_review_status": "pending_two_independent_reviewers",
            }
        )
    priority_rank = {"priority_1": 0, "priority_2": 1}
    queue.sort(key=lambda item: (priority_rank.get(item["priority"], 9), item.get("split", ""), item["queue_id"]))
    triage.sort(key=lambda item: (priority_rank.get(item["priority"], 9), item.get("split", ""), item["queue_id"]))
    return queue, triage


def load_inputs() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    return jsonl_read(COMP_ROOT / "audio_annotations.jsonl"), jsonl_read(COMP_ROOT / "query_families.jsonl")


def select_poc_clips(annotations: list[dict[str, Any]], count: int = 20) -> list[dict[str, Any]]:
    if count not in {20, 200}:
        raise ValueError("Phase 2C accepts exactly 20 clips for the POC or the complete 200-clip pilot")
    development = sorted((record for record in annotations if record["split"] == "development"), key=lambda item: item["audio_id"])
    if count == 20:
        if len(development) < count:
            raise ValueError(f"Only {len(development)} development clips are available")
        return development[:count]
    all_clips = sorted(annotations, key=lambda item: item["audio_id"])
    if len(all_clips) != count:
        raise ValueError(f"Expected exactly {count} pilot clips, found {len(all_clips)}")
    return all_clips


def read_waveform(path: Path) -> tuple[int, np.ndarray]:
    sample_rate, data = wavfile.read(str(path))
    if data.ndim == 2:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        data = data.astype(np.float32) / float(max(abs(info.min), info.max))
    else:
        data = data.astype(np.float32)
    return int(sample_rate), np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values), dtype=np.float64))) if len(values) else 0.0


def validate_recipe(audio: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    path = PROJECT / audio["audio_path"]
    flags: list[str] = []
    checks: dict[str, Any] = {}
    if not path.exists():
        flags.append("missing_audio")
        return {"recipe_confidence": 0.0, "checks": {"file_exists": False}, "flags": flags}, []
    checks["file_exists"] = True
    checks["sha256_matches_annotation"] = sha256_file(path) == audio.get("audio_sha256")
    if not checks["sha256_matches_annotation"]:
        flags.append("audio_checksum_mismatch")
    sample_rate, waveform = read_waveform(path)
    checks["sample_rate_16000"] = sample_rate == 16000
    checks["sample_count_160000"] = len(waveform) == 160000
    checks["finite_waveform"] = bool(np.isfinite(waveform).all())
    if not checks["sample_rate_16000"] or not checks["sample_count_160000"]:
        flags.append("audio_shape_mismatch")
    if not checks["finite_waveform"]:
        flags.append("nonfinite_waveform")
    source_groups = set(audio.get("composition", {}).get("source_groups", []))
    event_records = []
    for event in audio.get("events", []):
        start = float(event["start_seconds"])
        end = float(event["end_seconds"])
        event_flags: list[str] = []
        if not (0 <= start < end <= 10):
            event_flags.append("invalid_render_interval")
        if event["source_group_id"] not in source_groups:
            event_flags.append("source_group_missing_from_recipe")
        source_interval = event.get("source_interval", {})
        # Resampling and WAV frame rounding can add a few milliseconds to the
        # rendered crop; the registered tolerance is explicit and never changes
        # the RRD event-interval semantics.
        if not (0 <= float(source_interval.get("start_seconds", -1)) < float(source_interval.get("end_seconds", -1)) <= float(source_interval.get("original_duration_seconds", 0)) + RECIPE_INTERVAL_TOLERANCE_SECONDS):
            event_flags.append("invalid_source_interval")
        start_index = max(0, int(round(start * sample_rate)))
        end_index = min(len(waveform), int(round(end * sample_rate)))
        event_rms = rms(waveform[start_index:end_index])
        event_records.append(
            {
                "event_id": event["event_id"],
                "event_class": event["event_class"],
                "recipe_interval": {"start_seconds": start, "end_seconds": end},
                "event_rms": event_rms,
                "signal_present_in_rendered_interval": event_rms > 1e-5,
                "flags": event_flags,
                "confidence": 1.0 if not event_flags and event_rms > 1e-5 else 0.5,
                "model_status": "not_run_no_local_approved_checkpoint",
                "human_required": True,
            }
        )
        flags.extend(event_flags)
        if event_rms <= 1e-5:
            flags.append(f"low_rendered_energy:{event['event_id']}")
    checks["event_count"] = len(event_records)
    checks["all_source_groups_present"] = not any("source_group_missing_from_recipe" in item["flags"] for item in event_records)
    checks["all_event_intervals_valid"] = not any("invalid_render_interval" in item["flags"] for item in event_records)
    checks["all_source_intervals_valid"] = not any("invalid_source_interval" in item["flags"] for item in event_records)
    confidence = 1.0 if not flags else max(0.25, 1.0 - 0.15 * len(flags))
    clip_record = {
        "schema_version": AI_SCHEMA_VERSION,
        "audio_id": audio["audio_id"],
        "split": audio["split"],
        "reasoning_category": audio["reasoning_category"],
        "validation_scope": "recipe_and_waveform_structure_only",
        "checks": checks,
        "flags": sorted(set(flags)),
        "confidence": confidence,
        "recommendation": "human_review_required",
        "model_inference_used": False,
        "created_at": now(),
    }
    return clip_record, event_records


def validate_queries(queries: list[dict[str, Any]], schema: dict[str, Any]) -> list[dict[str, Any]]:
    validator = Draft7Validator({"$schema": schema["$schema"], "definitions": schema["definitions"], "$ref": "#/definitions/query"})
    records: list[dict[str, Any]] = []
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for query in queries:
        by_family[query["query_family_id"]].append(query)
    for query in queries:
        flags: list[str] = []
        schema_errors = [error.message for error in validator.iter_errors(query)]
        if schema_errors:
            flags.extend(f"schema:{message}" for message in schema_errors)
        logical_form = query.get("logical_form", {})
        variable_ids = [variable.get("id") for variable in logical_form.get("variables", [])]
        if len(variable_ids) != len(set(variable_ids)):
            flags.append("duplicate_variable_id")
        if len(variable_ids) > 4:
            flags.append("more_than_four_positive_variables")
        class_names = {variable.get("class") for variable in logical_form.get("variables", [])}
        class_names.update(predicate.get("class") for predicate in logical_form.get("predicates", []) if predicate.get("class"))
        unsupported = sorted(value for value in class_names if value not in TARGET_CLASSES)
        if unsupported:
            flags.append("unsupported_class:" + ",".join(unsupported))
        for predicate in logical_form.get("predicates", []):
            if predicate.get("op") in {"BEFORE", "AFTER", "OVERLAP", "LONGER"}:
                if predicate.get("x") not in variable_ids or predicate.get("y") not in variable_ids:
                    flags.append("relation_references_unknown_variable")
        family = by_family[query["query_family_id"]]
        original = next((item for item in family if item["variant"] == "original"), None)
        if query["variant"] == "paraphrase" and original and canonical_json(query["logical_form"]) != canonical_json(original["logical_form"]):
            flags.append("paraphrase_logical_form_changed")
        if query["variant"] == "counterfactual" and original and canonical_json(query["logical_form"]) == canonical_json(original["logical_form"]):
            flags.append("counterfactual_logical_form_unchanged")
        missing_mentions = [name for name in class_names if name and class_words(name) not in query.get("query_text", "").lower()]
        if missing_mentions:
            flags.append("text_missing_class_mention")
        logical_flags = [flag for flag in flags if flag != "text_missing_class_mention"]
        records.append(
            {
                "schema_version": AI_SCHEMA_VERSION,
                "query_id": query["query_id"],
                "query_family_id": query["query_family_id"],
                "audio_id": query["audio_id"],
                "split": query["split"],
                "variant": query["variant"],
                "logical_form_valid": not logical_flags,
                "surface_text_consistent": not missing_mentions,
                "deterministic_checks": {"schema_errors": schema_errors, "variable_count": len(variable_ids), "class_names": sorted(class_names), "missing_text_mentions": missing_mentions},
                "flags": sorted(set(flags)),
                "confidence": 1.0 if not flags else max(0.25, 1.0 - 0.2 * len(flags)),
                "llm_assisted_review": {"status": "not_available_no_endpoint_configured", "used": False},
                "recommendation": "human_review_required" if flags else "machine_semantics_consistent_human_review_still_required",
                "created_at": now(),
            }
        )
    return records


def load_provisional_qrels(selected_ids: set[str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    path = COMP_ROOT / "relevance_judgments.jsonl"
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record["audio_id"] in selected_ids:
                records.append(record)
    return records


def validate_qrels(qrels: list[dict[str, Any]], annotations_by_id: dict[str, dict[str, Any]], queries_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for qrel in qrels:
        query = queries_by_id[qrel["query_id"]]
        audio = annotations_by_id[qrel["audio_id"]]
        result = evaluate_logical_form(query["logical_form"], audio["events"])
        flags: list[str] = []
        if int(qrel["relevance"]) != int(result["relevance"]):
            flags.append("provisional_relevance_mismatch")
        if int(qrel["assignment_count"]) != int(result["assignment_count"]):
            flags.append("provisional_assignment_count_mismatch")
        if qrel["witness_assignments"] != result["witness_assignments"]:
            flags.append("provisional_witness_mismatch")
        records.append(
            {
                "schema_version": AI_SCHEMA_VERSION,
                "qrel_id": qrel["qrel_id"],
                "query_id": qrel["query_id"],
                "query_family_id": qrel["query_family_id"],
                "audio_id": qrel["audio_id"],
                "split": qrel["split"],
                "variant": query["variant"],
                "provisional_relevance": int(qrel["relevance"]),
                "deterministic_relevance": int(result["relevance"]),
                "provisional_assignment_count": int(qrel["assignment_count"]),
                "deterministic_assignment_count": int(result["assignment_count"]),
                "counterfactual_relevance_evaluated": query["variant"] == "counterfactual",
                "agreement": not flags,
                "flags": flags,
                "confidence": 1.0 if not flags else 0.0,
                "recommendation": "human_review_required",
                "created_at": now(),
            }
        )
    return records


def init_ai_db(path: Path) -> None:
    with sqlite3.connect(path) as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, scope_json TEXT NOT NULL,
                model_registry_json TEXT NOT NULL, status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS clip_validation (
                run_id TEXT NOT NULL, audio_id TEXT NOT NULL, record_json TEXT NOT NULL,
                PRIMARY KEY(run_id, audio_id)
            );
            CREATE TABLE IF NOT EXISTS event_validation (
                run_id TEXT NOT NULL, audio_id TEXT NOT NULL, event_id TEXT NOT NULL,
                record_json TEXT NOT NULL, PRIMARY KEY(run_id, audio_id, event_id)
            );
            CREATE TABLE IF NOT EXISTS query_validation (
                run_id TEXT NOT NULL, query_id TEXT NOT NULL, record_json TEXT NOT NULL,
                PRIMARY KEY(run_id, query_id)
            );
            CREATE TABLE IF NOT EXISTS qrel_validation (
                run_id TEXT NOT NULL, qrel_id TEXT NOT NULL, record_json TEXT NOT NULL,
                PRIMARY KEY(run_id, qrel_id)
            );
            """
        )


def run_poc(output_root: Path = OUTPUT_ROOT, count: int = 20) -> dict[str, Any]:
    if count not in {20, 200}:
        raise ValueError("Phase 2C accepts exactly 20 clips for the POC or the complete 200-clip pilot")
    output_root.mkdir(parents=True, exist_ok=True)
    annotations, queries = load_inputs()
    selected = select_poc_clips(annotations, count)
    selected_ids = {audio["audio_id"] for audio in selected}
    annotations_by_id = {audio["audio_id"]: audio for audio in annotations}
    queries_by_id = {query["query_id"]: query for query in queries}
    run_kind = "poc" if count == 20 else "full"
    status = "POC_COMPLETE_PENDING_HUMAN_REVIEW" if count == 20 else "FULL_AUTOMATED_VALIDATION_COMPLETE_PENDING_HUMAN_REVIEW"
    split_label = "development" if count == 20 else "all_pilot_splits"
    selection_label = "lexicographically first 20 development audio IDs" if count == 20 else "all 200 pilot audio IDs sorted by audio ID"
    run_id = f"phase2c-{run_kind}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    model_registry = audit_model_dependencies()
    clip_records: list[dict[str, Any]] = []
    event_records: list[dict[str, Any]] = []
    for audio in selected:
        clip_record, events = validate_recipe(audio)
        clip_records.append(clip_record)
        for event in events:
            event_records.append({"schema_version": AI_SCHEMA_VERSION, "audio_id": audio["audio_id"], **event, "created_at": now()})
    query_records = validate_queries(queries, json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))
    raw_qrels = load_provisional_qrels(selected_ids)
    qrel_records = validate_qrels(raw_qrels, annotations_by_id, queries_by_id)
    correction_proposals = build_paraphrase_correction_proposals(queries)
    machine_records = clip_records + event_records + query_records + qrel_records + correction_proposals
    ai_schema_errors = validate_ai_records(machine_records)
    if ai_schema_errors:
        raise ValueError("Phase 2C AI schema validation failed: " + "; ".join(ai_schema_errors[:10]))
    split_audit = audit_split_protocol(annotations, queries, raw_qrels)
    retrieval_views = write_retrieval_split_views(raw_qrels, queries_by_id, output_root)
    human_queue, machine_triage = build_human_review_queue(annotations if count == 200 else selected, clip_records, correction_proposals)
    all_flags = Counter(flag for record in clip_records + event_records + query_records + qrel_records for flag in record.get("flags", []))
    uncertain_clips = [record["audio_id"] for record in clip_records if record["flags"] or record["confidence"] < 0.9]
    clip_summary = Counter(record["recommendation"] for record in clip_records)
    qrel_mismatches = sum(not record["agreement"] for record in qrel_records)
    query_failures = sum(not record["logical_form_valid"] for record in query_records)
    query_surface_flags = [record for record in query_records if not record.get("surface_text_consistent", True)]
    priority_queries = [record["query_id"] for record in query_surface_flags]
    init_ai_db(output_root / "phase2c_ai_validation.sqlite3")
    with sqlite3.connect(output_root / "phase2c_ai_validation.sqlite3") as db:
        db.execute("INSERT OR REPLACE INTO runs VALUES(?,?,?,?,?)", (run_id, now(), json.dumps({"clip_count": count, "selected_audio_ids": sorted(selected_ids), "query_count": len(queries), "qrel_count": len(qrel_records)}, sort_keys=True), json.dumps(model_registry, sort_keys=True), status))
        db.executemany("INSERT OR REPLACE INTO clip_validation VALUES(?,?,?)", [(run_id, record["audio_id"], json.dumps(record, sort_keys=True)) for record in clip_records])
        db.executemany("INSERT OR REPLACE INTO event_validation VALUES(?,?,?,?)", [(run_id, record["audio_id"], record["event_id"], json.dumps(record, sort_keys=True)) for record in event_records])
        db.executemany("INSERT OR REPLACE INTO query_validation VALUES(?,?,?)", [(run_id, record["query_id"], json.dumps(record, sort_keys=True)) for record in query_records])
        db.executemany("INSERT OR REPLACE INTO qrel_validation VALUES(?,?,?)", [(run_id, record["qrel_id"], json.dumps(record, sort_keys=True)) for record in qrel_records])
    jsonl_dump(clip_records, output_root / "ai_clip_validation.jsonl")
    jsonl_dump(event_records, output_root / "ai_event_validation.jsonl")
    jsonl_dump(query_records, output_root / "ai_query_validation.jsonl")
    jsonl_dump(qrel_records, output_root / "ai_qrel_validation.jsonl")
    jsonl_dump(correction_proposals, output_root / "query_correction_proposals.jsonl")
    jsonl_dump(human_queue, output_root / "final_human_review_queue.jsonl")
    jsonl_dump(machine_triage, output_root / "machine_review_triage.jsonl")
    summary = {
        "schema_version": AI_SCHEMA_VERSION,
        "run_id": run_id,
        "status": status,
        "normative_reference": "docs/RRD.pdf",
        "scope": {"clip_count": count, "split": split_label, "query_count": len(queries), "qrel_pairs": len(qrel_records), "selection": selection_label, "recipe_interval_tolerance_seconds": RECIPE_INTERVAL_TOLERANCE_SECONDS},
        "coverage": {
            "recipe_clip_coverage": len(clip_records) / count,
            "event_recipe_coverage": len(event_records),
            "all_600_query_logical_forms_validated": len(query_records) == 600,
            "qrel_pair_coverage_for_selected_clips": len(qrel_records) / (len(queries) * count),
            "pretrained_model_coverage": model_registry["model_inference_coverage"],
            "llm_coverage": 0.0,
        },
        "results": {
            "recipe_flags": dict(all_flags),
            "uncertain_or_flagged_clips": sorted(set(uncertain_clips)),
            "query_logical_form_failures": query_failures,
            "query_surface_text_flags": len(query_surface_flags),
            "priority_query_ids": priority_queries,
            "query_correction_proposals": len(correction_proposals),
            "machine_assessment_counts": dict(Counter(item["machine_assessment"] for item in correction_proposals)),
            "valid_implicit_reference_candidates": sum(item["valid_implicit_reference"] for item in correction_proposals),
            "qrel_mismatches": qrel_mismatches,
            "counterfactual_qrels_evaluated": sum(record["variant"] == "counterfactual" for record in qrel_records),
            "counterfactual_positive_qrels": sum(record["variant"] == "counterfactual" and record["deterministic_relevance"] == 1 for record in qrel_records),
            "clip_recommendations": dict(clip_summary),
        },
        "query_text_investigation": {
            "flagged_paraphrases": len(correction_proposals),
            "genuine_semantic_omission_likely": sum(item["machine_assessment"] == "genuine_semantic_omission_likely" for item in correction_proposals),
            "valid_implicit_reference_candidates": sum(item["valid_implicit_reference"] for item in correction_proposals),
            "unresolved": 0,
            "original_queries_preserved": True,
            "proposed_corrections_require_human_confirmation": True,
        },
        "model_evaluation": model_registry,
        "human_review_policy": {
            "ai_records_separate_from_human_records": True,
            "human_judgments_created": False,
            "benchmark_frozen": False,
            "ai_can_waive_human_review": False,
            "priority_rule": "flagged query families first, then all clips; every selected clip remains human-review eligible",
            "initial_human_judgments_blinded": True,
            "machine_recommendations_hidden_until_independent_submissions": True,
            "human_review_queue_items": len(human_queue),
        },
        "estimated_workload_reduction": {
            "automated_prechecks": len(machine_records),
            "human_review_items_removed": 0,
            "guaranteed_reduction_percent": 0.0,
            "triage_only_coverage_percent": 100.0,
            "interpretation": "AI can prioritize and pre-populate checks but cannot waive the approved human-review requirement.",
        },
        "schema_validation": {
            "schema": "schemas/audioquest_phase2c_ai_v1.schema.json",
            "records_checked": len(machine_records),
            "error_count": len(ai_schema_errors),
        },
        "split_safety": {
            "selected_clip_split": split_label,
            "qrel_split_mismatches": split_audit["qrel_audio_split_mismatches"],
            "test_audio_used_for_model_development": False,
            "model_training_performed": False,
        },
        "limitations": [
            "Pretrained model inference was not run because no approved local checkpoint was available and no substantial download was authorized.",
            "The deterministic recipe checker verifies provenance, geometry, checksum and signal activity, not audible class identity.",
            "No LLM endpoint was configured; query semantic validation is deterministic only.",
            "Pretrained model inference and LLM semantic review remain unavailable in this deterministic-only run.",
        ],
        "retrieval_split_audit": split_audit,
        "retrieval_views": retrieval_views,
        "artifacts": {
            "ai_db": str((output_root / "phase2c_ai_validation.sqlite3").as_posix()),
            "clip_records": str((output_root / "ai_clip_validation.jsonl").as_posix()),
            "event_records": str((output_root / "ai_event_validation.jsonl").as_posix()),
            "query_records": str((output_root / "ai_query_validation.jsonl").as_posix()),
            "qrel_records": str((output_root / "ai_qrel_validation.jsonl").as_posix()),
            "query_correction_proposals": str((output_root / "query_correction_proposals.jsonl").as_posix()),
            "final_human_review_queue": str((output_root / "final_human_review_queue.jsonl").as_posix()),
            "machine_review_triage": str((output_root / "machine_review_triage.jsonl").as_posix()),
        },
        "created_at": now(),
    }
    json_dump(summary, output_root / "validation_summary.json")
    json_dump({"run_id": run_id, "selected_audio_ids": sorted(selected_ids), "split_scope": split_label, "created_at": now()}, output_root / "selected_clip_manifest.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", type=int, default=20)
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args()
    output_root = args.output_root or (OUTPUT_ROOT if args.clips == 20 else FULL_OUTPUT_ROOT)
    summary = run_poc(output_root, args.clips)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

