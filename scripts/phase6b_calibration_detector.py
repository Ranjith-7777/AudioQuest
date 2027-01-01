"""Run the fixed frame_mn10 configuration on the 40 calibration clips only.

This script uses the already verified local ONNX checkpoint and the exact fixed
Phase 5A-R2 configuration: 40 ms frames, strict ten-class token mapping and a
development score threshold of 0.20. It produces raw, uncalibrated detector
proposals under the ignored Phase 6B calibration directory. It never reads
validation/test audio, qrels, human-review records or reference annotations as
model inputs, and it does not fit or select thresholds.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable

from jsonschema import Draft7Validator

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

try:
    from scripts.phase2_common import jsonl_read
    from scripts.phase5a_r2_frame_mn10 import (
        CLIP_SCORE_THRESHOLD,
        FRAME_SECONDS,
        LABELS_PATH,
        MODEL_PATH,
        conservative_class_scores,
        decode_segments,
        infer_frame_scores,
        load_candidate,
    )
    from review.calibration_backend import CALIBRATION_ROOT
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    from phase2_common import jsonl_read
    from phase5a_r2_frame_mn10 import CLIP_SCORE_THRESHOLD, FRAME_SECONDS, LABELS_PATH, MODEL_PATH, conservative_class_scores, decode_segments, infer_frame_scores, load_candidate
    from review.calibration_backend import CALIBRATION_ROOT


COMP_ROOT = PROJECT / "datasets" / "processed" / "audioquest_comp_pilot"
AUDIO_ANNOTATIONS = COMP_ROOT / "audio_annotations.jsonl"
DEFAULT_OUTPUT_ROOT = CALIBRATION_ROOT / "detector_proposals"
SCHEMA_PATH = PROJECT / "schemas" / "audioquest_calibration_detector_v1.schema.json"
FIXED_CONFIG_ID = "phase5a-r2-frame-mn10-fixed-v1"


def json_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def jsonl_dump(records: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def load_calibration_clips() -> list[dict[str, Any]]:
    clips = sorted((record for record in jsonl_read(AUDIO_ANNOTATIONS) if record.get("split") == "calibration"), key=lambda record: record["audio_id"])
    if len(clips) != 40:
        raise ValueError(f"Expected exactly 40 calibration clips, found {len(clips)}")
    if any(record.get("split") != "calibration" for record in clips):
        raise ValueError("Non-calibration record reached detector input")
    return clips


def validate_proposal_record(record: dict[str, Any]) -> None:
    errors = sorted(Draft7Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))).iter_errors(record), key=lambda error: list(error.path))
    if errors:
        raise ValueError("invalid calibration detector proposal: " + "; ".join(error.message for error in errors[:3]))
    if record.get("split") != "calibration":
        raise ValueError("detector proposal is not calibration split")
    if record.get("provenance", {}).get("reference_annotations_used_as_model_input") is not False:
        raise ValueError("reference annotation provenance is not explicitly false")
    proposal_ids = [proposal["proposal_id"] for proposal in record.get("proposals", [])]
    if len(proposal_ids) != len(set(proposal_ids)):
        raise ValueError("duplicate detector proposal IDs")
    for proposal in record.get("proposals", []):
        if not 0.0 <= float(proposal["start_seconds"]) < float(proposal["end_seconds"]) <= float(record["duration_seconds"]):
            raise ValueError("proposal interval is outside clip bounds")
        if not 0.0 <= float(proposal["raw_score"]) <= 1.0:
            raise ValueError("raw detector score must be in [0,1]")


def run(output_root: Path = DEFAULT_OUTPUT_ROOT) -> dict[str, Any]:
    started = time.perf_counter()
    clips = load_calibration_clips()
    session, labels, model_info = load_candidate()
    raw_scores, inference_seconds = infer_frame_scores(clips, session)
    records: list[dict[str, Any]] = []
    mapped_label_inventory: dict[str, list[str]] = {}
    for clip in clips:
        class_scores, label_indices, mapped_labels = conservative_class_scores(raw_scores[clip["audio_id"]], labels)
        for class_name, values in mapped_labels.items():
            mapped_label_inventory.setdefault(class_name, values)
        segments = decode_segments(
            class_scores,
            label_indices,
            labels,
            CLIP_SCORE_THRESHOLD,
            float(clip["duration_seconds"]),
        )
        proposals = []
        for index, segment in enumerate(segments):
            proposals.append(
                {
                    "proposal_id": f"{clip['audio_id']}:proposal-{index:04d}",
                    "event_class": segment["event_class"],
                    "source_label": segment["source_label"],
                    "start_seconds": float(segment["start_seconds"]),
                    "end_seconds": float(segment["end_seconds"]),
                    "raw_score": float(segment["score"]),
                    "confidence": {
                        "value": float(segment["score"]),
                        "status": "uncalibrated_detector_score",
                        "probability_claim": False,
                    },
                    "frame_start": int(segment["frame_start"]),
                    "frame_end": int(segment["frame_end"]),
                }
            )
        record = {
            "schema_version": "audioquest.calibration.detector_proposals.v1",
            "audio_id": clip["audio_id"],
            "split": "calibration",
            "duration_seconds": float(clip["duration_seconds"]),
            "sample_rate": int(clip["sample_rate"]),
            "proposals": proposals,
            "provenance": {
                "config_id": FIXED_CONFIG_ID,
                "model": {
                    "name": model_info["name"],
                    "checkpoint_sha256": model_info["checkpoint_sha256"],
                    "checkpoint_size_bytes": model_info["checkpoint_size_bytes"],
                    "license": model_info["license"],
                    "model_card_url": model_info["license"]["model_card_url"],
                    "upstream_url": model_info["license"]["upstream_url"],
                },
                "runtime_backend": model_info["providers"],
                "input": model_info["input"],
                "output": model_info["output"],
                "configuration": {
                    "frame_seconds": FRAME_SECONDS,
                    "score_threshold": CLIP_SCORE_THRESHOLD,
                    "mapping_policy": "strict_token_v1",
                    "ontology": "approved_deced_10_class_pilot",
                    "threshold_status": "fixed_development_configuration_not_tuned_here",
                    "identity_status": "mapped_heuristically",
                },
                "reference_annotations_used_as_model_input": False,
                "composition_recipes_used_as_model_input": False,
                "human_review_records_used_as_model_input": False,
                "calibration_parameter_fit": False,
                "detector_failure_is_not_absence": True,
                "training_data_overlap_risk": model_info["provenance"]["training_data_overlap_risk"],
            },
        }
        validate_proposal_record(record)
        records.append(record)
    output_root.mkdir(parents=True, exist_ok=True)
    proposals_path = output_root / "frame_mn10_calibration_raw_proposals.jsonl"
    jsonl_dump(records, proposals_path)
    summary = {
        "schema_version": "audioquest.phase6b.calibration.detector_run.v1",
        "status": "RAW_PROPOSALS_READY_HUMAN_REVIEW_BLINDED",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": {
            "split": "calibration",
            "clip_count": len(records),
            "audio_input": "raw calibration audio only",
            "validation_accessed": False,
            "test_accessed": False,
            "reference_annotations_as_model_input": False,
            "human_review_records_as_model_input": False,
        },
        "model": {
            "name": model_info["name"],
            "checkpoint_sha256": model_info["checkpoint_sha256"],
            "checkpoint_size_bytes": model_info["checkpoint_size_bytes"],
            "license": model_info["license"],
            "provenance": model_info["provenance"],
        },
        "fixed_configuration": {
            "config_id": FIXED_CONFIG_ID,
            "frame_seconds": FRAME_SECONDS,
            "score_threshold": CLIP_SCORE_THRESHOLD,
            "mapping_policy": "strict_token_v1",
            "threshold_tuning_performed": False,
            "calibration_fit_performed": False,
        },
        "inference": {
            "seconds_total": inference_seconds,
            "seconds_per_clip": inference_seconds / len(records),
            "runtime_backend": model_info["providers"],
            "proposal_count": sum(len(record["proposals"]) for record in records),
            "class_counts": {class_name: sum(1 for record in records for proposal in record["proposals"] if proposal["event_class"] == class_name) for class_name in sorted(mapped_label_inventory)},
        },
        "separation_policy": {
            "prediction_output": "datasets/metadata/phase6b_calibration/detector_proposals/frame_mn10_calibration_raw_proposals.jsonl",
            "human_review_database": "datasets/metadata/phase6b_calibration_review.sqlite3",
            "initial_review_visibility": "hidden_until_two_independent_submissions",
            "predictions_are_human_judgments": False,
        },
        "validation": {
            "records_validated": len(records),
            "all_split_calibration": True,
            "intervals_bounded": True,
            "unique_proposal_ids": True,
            "raw_scores_not_probabilities": True,
        },
        "limitations": [
            "Raw detector scores are not calibrated probabilities.",
            "The fixed threshold is inherited from the development configuration and is not selected or tuned here.",
            "AudioSet pretraining overlap risk remains unverifiable; no contamination-free claim is made.",
            "Predictions remain hidden from initial human reviewers and cannot create human judgments or freeze the benchmark.",
        ],
        "runtime_seconds_total_including_validation": time.perf_counter() - started,
    }
    json_dump(summary, output_root / "frame_mn10_calibration_detector_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fixed frame_mn10 inference on calibration clips only")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    print(json.dumps(run(args.output_root), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
