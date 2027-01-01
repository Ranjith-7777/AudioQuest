"""Calibration queue, blinding and readiness tests.

These tests exercise persistence with synthetic review rows only; they do not
represent human judgments and never write to the repository's benchmark DB.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import phase6b_calibration as calibration
from review.calibration_backend import (
    TARGET_CLASSES,
    calibration_metrics_status,
    get_calibration_adjudication_cases,
    get_calibration_adjudication_payload,
    get_current_calibration_review,
    initialize_calibration_database,
    list_calibration_clips_for_reviewer,
    register_calibration_user,
    save_calibration_adjudication,
    save_calibration_review,
)


def _presence(value: str = "absent") -> dict[str, str]:
    return {class_name: value for class_name in TARGET_CLASSES}


def _observation(start: float = 1.0, end: float = 1.5) -> list[dict[str, object]]:
    return [{"observation_id": "observation-01", "event_type": "target_candidate", "observed_class": "Dog", "identity_status": "clear", "observed_start": start, "observed_end": end, "confidence": "medium", "notes": "synthetic test row"}]


def _queue(tmp_path: Path, monkeypatch) -> list[dict]:
    db = tmp_path / "calibration.sqlite3"
    output = tmp_path / "queue"
    monkeypatch.setattr(calibration, "CALIBRATION_DB_PATH", db)
    manifest = calibration.build_calibration_queue(output_root=output)
    assert manifest["clip_count"] == 40
    queue = calibration.load_calibration_annotations()
    generated = [record for record in calibration.jsonl_read(output / "calibration_queue.jsonl")]
    assert len(queue) == 40
    assert len(generated) == 40
    return generated


def test_calibration_queue_is_exactly_calibration_split_and_blinded(tmp_path, monkeypatch) -> None:
    generated = _queue(tmp_path, monkeypatch)
    assert all(item["split"] == "calibration" for item in generated)
    assert all(item["initial_judgments_blinded"] is True for item in generated)
    assert all(item["blind_policy"]["reviewer_can_see_detector_proposals"] is False for item in generated)
    assert all(item["required_reviewers"] == 2 for item in generated)
    assert all(item["review_records"] == [] for item in generated)
    assert {item["detector_proposal_status"] for item in generated} == {"not_available_for_calibration"}


def test_calibration_review_isolated_and_adjudication_requires_two_submissions(tmp_path) -> None:
    db = tmp_path / "calibration.sqlite3"
    queue = [{"audio_id": "cal-1", "split": "calibration", "target_event_slots": [{"event_id": "e1", "event_class": "Dog", "start_seconds": 1.0, "end_seconds": 1.5}], "detector_proposals": [], "detector_proposal_status": "not_available_for_calibration"}]
    initialize_calibration_database(db)
    register_calibration_user(db, "reviewer-a", "calibration_reviewer")
    register_calibration_user(db, "reviewer-b", "calibration_reviewer")
    register_calibration_user(db, "adjudicator", "calibration_adjudicator")
    save_calibration_review(db, "reviewer-a", "cal-1", {"heard": True, "event_review_complete": True, "presence": _presence(), "notes": "a"}, _observation(), submit=True)
    own_a = get_current_calibration_review(db, "cal-1", "reviewer-a")
    own_b = get_current_calibration_review(db, "cal-1", "reviewer-b")
    assert own_a["clip"]["reviewer_id"] == "reviewer-a"
    assert own_b["clip"] is None
    assert own_a["observations"]
    assert get_calibration_adjudication_cases(db, queue) == []
    save_calibration_review(db, "reviewer-b", "cal-1", {"heard": True, "event_review_complete": True, "presence": {**_presence(), "Dog": "present"}, "notes": "b"}, _observation(start=1.2), submit=True)
    cases = get_calibration_adjudication_cases(db, queue)
    assert len(cases) == 1
    payload = get_calibration_adjudication_payload(db, cases[0], queue)
    assert payload["machine_recommendations"]["exposure_status"] == "allowed_after_two_independent_submissions"
    assert payload["machine_recommendations"]["provisional_target_events"]
    save_calibration_adjudication(db, "adjudicator", "cal-1", "accept_a", payload["reviewer_a"], "test adjudication")
    assert get_calibration_adjudication_cases(db, queue) == []


def test_calibration_metrics_refuse_unverified_records(tmp_path) -> None:
    db = tmp_path / "calibration.sqlite3"
    queue = [{"audio_id": "cal-1", "split": "calibration"}]
    initialize_calibration_database(db)
    metrics = calibration_metrics_status(db, queue)
    assert metrics["status"] == "NOT_COMPUTED_NO_ADJUDICATED_HUMAN_RECORDS"
    assert metrics["event_existence"]["brier_score"] is None
    assert metrics["policy"]["fit_allowed"] is False


def test_calibration_metric_helpers_are_deterministic() -> None:
    probabilities = [0.1, 0.8, 0.9]
    outcomes = [0, 1, 0]
    assert calibration.brier_score(probabilities, outcomes) == (0.01 + 0.04 + 0.81) / 3
    existence = calibration.event_existence_summary(probabilities, outcomes, bins=2)
    assert existence["fit_performed"] is False
    identity = calibration.class_identity_summary(["Dog", "Cat", "Dog"], ["Dog", "Dog", "Dog"], labels=["Dog", "Cat"])
    assert identity["accuracy"] == 2 / 3
    assert identity["status"] == "COMPUTED_FROM_EXPLICIT_INPUTS"
    diagram = calibration.reliability_diagram(probabilities, outcomes, bins=2)
    assert sum(item["count"] for item in diagram) == 3
    assert calibration.expected_calibration_error(probabilities, outcomes, bins=2) is not None
    summary = calibration.boundary_residual_summary(
        [{"start_seconds": 1.0, "end_seconds": 2.0}],
        [{"start_seconds": 1.2, "end_seconds": 1.8}],
    )
    assert summary["onset_mae_seconds"] == pytest.approx(0.2)
    assert summary["offset_mae_seconds"] == pytest.approx(0.2)
    assert calibration.coherent_presence_state({"Dog": "present", "Cat": "absent"})["valid"] is True
