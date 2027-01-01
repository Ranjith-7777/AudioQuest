"""Phase 6A SES mathematical evidence tests."""

from __future__ import annotations

import math

import pytest

from scripts.phase6a_ses import normalize_cosine, normalize_probability, rank_with_ses, score_ses


def worlds() -> list[dict[str, object]]:
    return [
        {"events": [{"event_id": "dog", "event_class": "Dog", "start_seconds": 0.0, "end_seconds": 1.0}, {"event_id": "cat", "event_class": "Cat", "start_seconds": 2.0, "end_seconds": 3.0}], "class_presence": {"Dog": True, "Cat": True, "Speech": False}, "presence_complete": True, "calibration_status": "synthetic_diagnostic"},
        {"events": [{"event_id": "dog", "event_class": "Dog", "start_seconds": 0.0, "end_seconds": 1.0}, {"event_id": "cat", "event_class": "Cat", "start_seconds": 0.5, "end_seconds": 1.5}], "class_presence": {"Dog": True, "Cat": True, "Speech": False}, "presence_complete": True, "calibration_status": "synthetic_diagnostic"},
        {"events": [{"event_id": "dog", "event_class": "Dog", "start_seconds": 2.0, "end_seconds": 3.0}, {"event_id": "cat", "event_class": "Cat", "start_seconds": 0.0, "end_seconds": 1.0}], "class_presence": {"Dog": True, "Cat": True, "Speech": False}, "presence_complete": True, "calibration_status": "synthetic_diagnostic"},
        {"events": [{"event_id": "cat", "event_class": "Cat", "start_seconds": 0.0, "end_seconds": 1.0}], "class_presence": {"Dog": False, "Cat": True, "Speech": False}, "presence_complete": True, "calibration_status": "synthetic_diagnostic"},
    ]


def query() -> dict[str, object]:
    return {"variables": [{"id": "d", "class": "Dog", "distinct_from": ["c"]}, {"id": "c", "class": "Cat", "distinct_from": ["d"]}], "predicates": [{"op": "BEFORE", "x": "d", "y": "c"}, {"op": "ABSENT", "class": "Speech"}]}


def test_ses_joint_and_constraint_gap_are_deterministic() -> None:
    first = score_ses(query(), worlds(), detector_source="synthetic_diagnostic", seed=5)
    second = score_ses(query(), worlds(), detector_source="synthetic_diagnostic", seed=5)
    assert first == second
    assert first["J"]["probability"] == 0.25
    assert first["R"]["constraints"][0]["constraint_gap"] == 0.5
    assert first["R"]["constraints"][1]["constraint_gap"] == 0.0


def test_contradictory_presence_abstains() -> None:
    contradictory = {"variables": [], "predicates": [{"op": "PRESENT", "class": "Dog"}, {"op": "ABSENT", "class": "Dog"}]}
    result = score_ses(contradictory, worlds(), detector_source="synthetic_diagnostic")
    assert result["status"] == "AMBIGUOUS"
    assert result["J"]["probability"] is None


def test_uncalibrated_fallback_never_produces_joint_probability() -> None:
    fallback = {"status": "ABSTAINED", "J": {"probability": None}}
    ranked = rank_with_ses(0.8, fallback, 0.4)
    assert ranked["status"] == "ABSTAINED"
    assert ranked["combined_score"] is None


def test_ranking_formula_and_normalization_boundaries() -> None:
    ses = {"status": "EXECUTED", "J": {"probability": 0.25}}
    ranked = rank_with_ses(0.8, ses, 0.4)
    assert math.isclose(ranked["combined_score"], 0.4 * 0.8 + 0.6 * 0.25)
    assert normalize_cosine(-1.0) == 0.0
    assert normalize_cosine(1.0) == 1.0
    assert normalize_probability(0.0) == 0.0
    assert normalize_probability(1.0) == 1.0
    with pytest.raises(ValueError):
        normalize_probability(1.1)


def test_contradictory_world_evidence_is_rejected() -> None:
    bad_world = worlds()[0].copy()
    bad_world["class_presence"] = {"Dog": False, "Cat": True, "Speech": False}
    with pytest.raises(ValueError):
        score_ses(query(), [bad_world], detector_source="synthetic_diagnostic")
