"""Prepare and audit the Phase 6B D01/D05 calibration review queue.

The default command only builds a 40-clip calibration queue and a coverage
assessment from provisional generated metadata. It does not create reviewer
judgments, fit parameters, expose held-out splits, or run detector inference.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from jsonschema import Draft7Validator

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

try:
    from scripts.phase2_common import jsonl_read
    from review.calibration_backend import (
        CALIBRATION_DB_PATH,
        CALIBRATION_ROOT,
        QUEUE_SCHEMA_VERSION,
        TARGET_CLASSES,
        calibration_metrics_status,
        initialize_calibration_database,
    )
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    from phase2_common import jsonl_read
    from review.calibration_backend import (
        CALIBRATION_DB_PATH,
        CALIBRATION_ROOT,
        QUEUE_SCHEMA_VERSION,
        TARGET_CLASSES,
        calibration_metrics_status,
        initialize_calibration_database,
    )


COMP_ROOT = PROJECT / "datasets" / "processed" / "audioquest_comp_pilot"
AUDIO_ANNOTATIONS = COMP_ROOT / "audio_annotations.jsonl"
DEFAULT_OUTPUT_ROOT = CALIBRATION_ROOT
MIN_ADJUDICATED_EVENTS_PER_CLASS = 10
MIN_ADJUDICATED_ABSENCE_CLIPS_PER_CLASS = 10
MIN_ADJUDICATED_BOUNDARIES_PER_CLASS = 5
QUEUE_SCHEMA_PATH = PROJECT / "schemas" / "audioquest_calibration_queue_v1.schema.json"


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


def validate_queue_record(record: dict[str, Any]) -> None:
    schema = json.loads(QUEUE_SCHEMA_PATH.read_text(encoding="utf-8"))
    errors = sorted(Draft7Validator(schema).iter_errors(record), key=lambda error: list(error.path))
    if errors:
        raise ValueError("invalid calibration queue record: " + "; ".join(error.message for error in errors[:3]))


def load_calibration_annotations() -> list[dict[str, Any]]:
    rows = [record for record in jsonl_read(AUDIO_ANNOTATIONS) if record.get("split") == "calibration"]
    rows = sorted(rows, key=lambda record: record["audio_id"])
    if len(rows) != 40:
        raise ValueError(f"Expected 40 calibration clips, found {len(rows)}")
    forbidden = [record["audio_id"] for record in rows if record.get("split") in {"validation", "test"}]
    if forbidden:
        raise ValueError(f"Calibration queue attempted to include held-out clips: {forbidden}")
    return rows


def _detector_proposals_for_calibration(detector_graph_path: Path | None) -> tuple[dict[str, list[dict[str, Any]]], str]:
    """Load only an explicitly supplied calibration graph artifact.

    The current frame_mn10 artifact is development-only, so the default is an
    explicit unavailable state rather than a silent cross-split read.
    """

    if detector_graph_path is None:
        return {}, "not_available_for_calibration"
    if not detector_graph_path.exists():
        raise FileNotFoundError(detector_graph_path)
    rows = jsonl_read(detector_graph_path)
    result: dict[str, list[dict[str, Any]]] = {}
    for graph in rows:
        if graph.get("split") != "calibration":
            raise ValueError("Detector proposals for calibration must be explicitly tagged split=calibration")
        if "proposals" in graph:
            result[graph["audio_id"]] = list(graph.get("proposals", []))
        else:
            result[graph["audio_id"]] = [
                {
                    "proposal_id": node.get("event_id"),
                    "event_class": node.get("event_class"),
                    "start_seconds": node.get("start_seconds"),
                    "end_seconds": node.get("end_seconds"),
                    "raw_score": node.get("raw_score"),
                    "source": graph.get("provenance", {}).get("model", {}).get("name", "unknown"),
                }
                for node in graph.get("nodes", [])
            ]
    return result, "available_explicit_calibration_artifact"


def build_calibration_queue(*, output_root: Path = DEFAULT_OUTPUT_ROOT, detector_graph_path: Path | None = None) -> dict[str, Any]:
    annotations = load_calibration_annotations()
    proposals, proposal_status = _detector_proposals_for_calibration(detector_graph_path)
    queue: list[dict[str, Any]] = []
    for record in annotations:
        target_slots = [
            {
                "event_id": event["event_id"],
                "event_class": event["event_class"],
                "start_seconds": event["start_seconds"],
                "end_seconds": event["end_seconds"],
                "source": "provisional_generated_recipe",
            }
            for event in record.get("events", [])
        ]
        queue.append(
            {
                "schema_version": QUEUE_SCHEMA_VERSION,
                "audio_id": record["audio_id"],
                "split": "calibration",
                "audio_path": record["audio_path"],
                "duration_seconds": record["duration_seconds"],
                "sample_rate": record["sample_rate"],
                "reasoning_category": record["reasoning_category"],
                "required_reviewers": 2,
                "review_status": "unreviewed",
                "review_records": [],
                "initial_judgments_blinded": True,
                "blind_policy": {
                    "machine_recommendations_hidden_until": "two_independent_submissions",
                    "waveform_event_overlays_hidden_initially": True,
                    "reviewer_can_see_provisional_target_slots": False,
                    "reviewer_can_see_detector_proposals": False,
                },
                "presence_classes": list(TARGET_CLASSES),
                "independent_observation_slots": 8,
                "target_event_slots": target_slots,
                "detector_proposals": proposals.get(record["audio_id"], []),
                "detector_proposal_status": proposal_status,
                "source_provenance": {
                    "metadata_status": "provisional_automated_pending_human_review",
                    "reference_annotations_used_to_create_human_records": False,
                    "queue_generation": "metadata_only_no_human_judgments_created",
                },
            }
        )
    for item in queue:
        validate_queue_record(item)
    output_root.mkdir(parents=True, exist_ok=True)
    jsonl_dump(queue, output_root / "calibration_queue.jsonl")
    coverage = assess_coverage(queue)
    manifest = {
        "schema_version": "audioquest.phase6b.calibration.manifest.v1",
        "created_at": now(),
        "status": "QUEUE_READY_HUMAN_REVIEW_PENDING",
        "split": "calibration",
        "clip_count": len(queue),
        "required_reviewers": 2,
        "human_judgments_created": False,
        "benchmark_frozen": False,
        "machine_recommendations_visible_to_initial_reviewers": False,
        "validation_and_test_access": False,
        "detector_proposal_status": proposal_status,
        "coverage": coverage,
        "artifacts": {
            "queue": "datasets/metadata/phase6b_calibration/calibration_queue.jsonl",
            "coverage": "datasets/metadata/phase6b_calibration/coverage_assessment.json",
            "metrics_status": "datasets/metadata/phase6b_calibration/calibration_metrics_status.json",
        },
    }
    json_dump(coverage, output_root / "coverage_assessment.json")
    initialize_calibration_database(CALIBRATION_DB_PATH)
    metrics_status = calibration_metrics_status(CALIBRATION_DB_PATH, queue)
    json_dump(metrics_status, output_root / "calibration_metrics_status.json")
    json_dump(manifest, output_root / "calibration_manifest.json")
    return manifest


def assess_coverage(queue: list[dict[str, Any]]) -> dict[str, Any]:
    event_count = Counter()
    clip_count = Counter()
    category_count = Counter(item["reasoning_category"] for item in queue)
    for item in queue:
        classes = set()
        for event in item.get("target_event_slots", []):
            event_count[event["event_class"]] += 1
            classes.add(event["event_class"])
        for class_name in classes:
            clip_count[class_name] += 1
    per_class = {}
    insufficient = []
    for class_name in TARGET_CLASSES:
        candidate_events = int(event_count[class_name])
        candidate_clips = int(clip_count[class_name])
        # No human records are synthesized.  The currently usable count is 0
        # until two reviews and adjudication exist for the relevant examples.
        usable_events = 0
        usable_absence_clips = 0
        usable_boundaries = 0
        reasons = []
        if usable_events < MIN_ADJUDICATED_EVENTS_PER_CLASS:
            reasons.append("fewer_than_10_adjudicated_event examples")
        if usable_absence_clips < MIN_ADJUDICATED_ABSENCE_CLIPS_PER_CLASS:
            reasons.append("fewer_than_10 adjudicated absence examples")
        if usable_boundaries < MIN_ADJUDICATED_BOUNDARIES_PER_CLASS:
            reasons.append("fewer_than_5 adjudicated boundary examples")
        insufficient.append(class_name)
        per_class[class_name] = {
            "provisional_candidate_event_count": candidate_events,
            "provisional_candidate_clip_count": candidate_clips,
            "usable_adjudicated_event_count": usable_events,
            "usable_adjudicated_absence_clip_count": usable_absence_clips,
            "usable_adjudicated_boundary_count": usable_boundaries,
            "status": "INSUFFICIENT_NO_ADJUDICATED_HUMAN_DATA",
            "reasons": reasons,
        }
    return {
        "schema_version": "audioquest.phase6b.calibration.coverage.v1",
        "clip_count": len(queue),
        "reasoning_category_counts": dict(category_count),
        "per_class": per_class,
        "insufficient_classes": insufficient,
        "readiness_policy": {
            "minimum_adjudicated_events_per_class": MIN_ADJUDICATED_EVENTS_PER_CLASS,
            "minimum_adjudicated_absence_clips_per_class": MIN_ADJUDICATED_ABSENCE_CLIPS_PER_CLASS,
            "minimum_adjudicated_boundaries_per_class": MIN_ADJUDICATED_BOUNDARIES_PER_CLASS,
            "candidate_counts_are_not_human_validation": True,
            "no_reliable_probabilities_without_coverage": True,
        },
    }


def brier_score(probabilities: list[float], outcomes: list[int]) -> float | None:
    if len(probabilities) != len(outcomes) or not probabilities:
        return None
    if any(not 0 <= float(probability) <= 1 for probability in probabilities) or any(outcome not in {0, 1} for outcome in outcomes):
        raise ValueError("Brier inputs must be probabilities in [0,1] and binary outcomes")
    return statistics.mean((float(probability) - int(outcome)) ** 2 for probability, outcome in zip(probabilities, outcomes))


def event_existence_summary(probabilities: list[float], outcomes: list[int], bins: int = 10) -> dict[str, Any]:
    """Prepare D01 event-existence metrics without fitting a calibration model."""

    return {
        "status": "COMPUTED_FROM_EXPLICIT_INPUTS" if probabilities else "NOT_COMPUTED_NO_ADJUDICATED_HUMAN_DATA",
        "brier_score": brier_score(probabilities, outcomes),
        "reliability_diagram": reliability_diagram(probabilities, outcomes, bins=bins) if probabilities else None,
        "expected_calibration_error": expected_calibration_error(probabilities, outcomes, bins=bins),
        "fit_performed": False,
    }


def class_identity_summary(predicted: list[str], observed: list[str], labels: list[str] | None = None) -> dict[str, Any]:
    """Prepare D05 identity diagnostics; unknown/ambiguous labels stay explicit."""

    if len(predicted) != len(observed):
        raise ValueError("prediction/observation lengths differ")
    labels = labels or sorted(set(predicted) | set(observed))
    if not predicted:
        return {"status": "NOT_COMPUTED_NO_ADJUDICATED_HUMAN_DATA", "count": 0, "accuracy": None, "per_class": {}, "confusion": {}}
    confusion = {label: {other: 0 for other in labels} for label in labels}
    for prediction, observation in zip(predicted, observed):
        confusion.setdefault(observation, {other: 0 for other in labels})
        confusion[observation].setdefault(prediction, 0)
        confusion[observation][prediction] += 1
    per_class = {}
    for label in labels:
        tp = confusion.get(label, {}).get(label, 0)
        support = sum(confusion.get(label, {}).values())
        predicted_total = sum(row.get(label, 0) for row in confusion.values())
        precision = tp / predicted_total if predicted_total else None
        recall = tp / support if support else None
        f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
        per_class[label] = {"support": support, "precision": precision, "recall": recall, "f1": f1}
    f1_values = [row["f1"] for row in per_class.values() if row["f1"] is not None]
    return {"status": "COMPUTED_FROM_EXPLICIT_INPUTS", "count": len(predicted), "accuracy": sum(p == o for p, o in zip(predicted, observed)) / len(predicted), "macro_f1": statistics.mean(f1_values) if f1_values else None, "per_class": per_class, "confusion": confusion}


def reliability_diagram(probabilities: list[float], outcomes: list[int], bins: int = 10) -> list[dict[str, Any]]:
    if bins <= 0:
        raise ValueError("bins must be positive")
    if len(probabilities) != len(outcomes):
        raise ValueError("probability/outcome lengths differ")
    rows = []
    for index in range(bins):
        low = index / bins
        high = (index + 1) / bins
        selected = [(float(probability), int(outcome)) for probability, outcome in zip(probabilities, outcomes) if low <= probability < high or (index == bins - 1 and probability == high)]
        rows.append({"bin": index, "lower": low, "upper": high, "count": len(selected), "mean_probability": statistics.mean(item[0] for item in selected) if selected else None, "empirical_rate": statistics.mean(item[1] for item in selected) if selected else None})
    return rows


def expected_calibration_error(probabilities: list[float], outcomes: list[int], bins: int = 10) -> float | None:
    diagram = reliability_diagram(probabilities, outcomes, bins=bins)
    total = sum(row["count"] for row in diagram)
    if not total:
        return None
    return sum((row["count"] / total) * abs(row["mean_probability"] - row["empirical_rate"]) for row in diagram if row["count"])


def boundary_residual_summary(predictions: list[dict[str, float]], observations: list[dict[str, float]]) -> dict[str, Any]:
    if len(predictions) != len(observations):
        raise ValueError("prediction/observation lengths differ")
    if not predictions:
        return {"count": 0, "onset_mae_seconds": None, "offset_mae_seconds": None, "onset_residuals": [], "offset_residuals": []}
    onset = [float(observation["start_seconds"]) - float(prediction["start_seconds"]) for prediction, observation in zip(predictions, observations)]
    offset = [float(observation["end_seconds"]) - float(prediction["end_seconds"]) for prediction, observation in zip(predictions, observations)]
    return {"count": len(onset), "onset_mae_seconds": statistics.mean(abs(value) for value in onset), "offset_mae_seconds": statistics.mean(abs(value) for value in offset), "onset_residuals": onset, "offset_residuals": offset}


def coherent_presence_state(presence: dict[str, str]) -> dict[str, Any]:
    invalid = {class_name: value for class_name, value in presence.items() if value not in {"present", "absent", "uncertain"}}
    return {"valid": not invalid, "invalid": invalid, "states_are_explicit": not invalid, "detector_failure_is_not_absence": True}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the AudioQuest D01/D05 calibration review queue")
    parser.add_argument("command", choices=["prepare", "metrics-status"], nargs="?", default="prepare")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--detector-proposals", type=Path, default=None, help="explicit calibration-split raw proposal JSONL; kept hidden from initial reviewers")
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps(build_calibration_queue(output_root=args.output_root, detector_graph_path=args.detector_proposals), indent=2, ensure_ascii=False))
    else:
        queue = jsonl_read(args.output_root / "calibration_queue.jsonl")
        initialize_calibration_database(CALIBRATION_DB_PATH)
        print(json.dumps(calibration_metrics_status(CALIBRATION_DB_PATH, queue), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
