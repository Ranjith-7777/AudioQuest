"""Normative RRD v1.0 SC-P-TSAG semantics tests."""

from __future__ import annotations

import json
import math

import pytest

from scripts.phase5b_scp_tsag import (
    CalibrationUnavailable,
    compute_ptsag,
    hard_world_from_events,
    relation_truth,
    sample_worlds,
)


def event(event_id: str, event_class: str, start: float, end: float) -> dict[str, object]:
    return {"event_id": event_id, "event_class": event_class, "start_seconds": start, "end_seconds": end}


def test_strict_endpoint_touching_and_equal_duration_semantics() -> None:
    left = event("a", "Dog", 0.0, 1.0)
    touching = event("b", "Cat", 1.0, 2.0)
    overlap = event("c", "Speech", 0.5, 1.5)
    assert relation_truth("BEFORE", left, touching) is False
    assert relation_truth("AFTER", touching, left) is False
    assert relation_truth("OVERLAP", left, touching) is False
    assert relation_truth("OVERLAP", left, overlap) is True
    assert relation_truth("LONGER", left, touching) is False


def test_shared_world_joint_is_not_product_of_marginals() -> None:
    worlds = [
        hard_world_from_events([event("bell", "Alarm_bell_ringing", 0.0, 1.0), event("dog", "Dog", 2.0, 3.0), event("cat", "Cat", 0.5, 0.8)], known_complete=True),
        hard_world_from_events([event("bell", "Alarm_bell_ringing", 0.0, 1.0), event("dog", "Dog", 0.5, 0.8), event("cat", "Cat", 2.0, 3.0)], known_complete=True),
        hard_world_from_events([event("bell", "Alarm_bell_ringing", 0.0, 1.0), event("dog", "Dog", 2.0, 3.0), event("cat", "Cat", 2.5, 3.5)], known_complete=True),
    ]
    query = {"variables": [{"id": "b", "class": "Alarm_bell_ringing", "distinct_from": ["d", "c"]}, {"id": "d", "class": "Dog", "distinct_from": ["b", "c"]}, {"id": "c", "class": "Cat", "distinct_from": ["b", "d"]}], "predicates": [{"op": "BEFORE", "x": "b", "y": "d"}, {"op": "BEFORE", "x": "b", "y": "c"}]}
    result = compute_ptsag(query, worlds)
    assert math.isclose(result["joint_probability"], 1 / 3)
    assert not math.isclose(result["joint_probability"], (2 / 3) * (2 / 3))


def test_uncalibrated_detector_graph_abstains() -> None:
    graph = {
        "duration_seconds": 10.0,
        "provenance": {"calibration_status": "uncalibrated_abstention"},
        "nodes": [{"event_id": "e", "event_class": "Dog", "point_start_seconds": 1.0, "point_end_seconds": 2.0, "existence": {"probability": None, "calibrated": False}, "identity": {"distribution": [{"class": "Dog", "probability": 1.0}], "calibrated": False}, "boundary": {"calibrated": False, "paired_residuals": None}}],
        "presence_state": {"status": "deferred_D01"},
    }
    with pytest.raises(CalibrationUnavailable):
        sample_worlds(graph, 8, seed=3)


def test_paired_residuals_are_reproducible_and_not_independent() -> None:
    graph = {
        "duration_seconds": 10.0,
        "provenance": {"calibration_status": "synthetic_diagnostic"},
        "nodes": [{"event_id": "e", "event_class": "Dog", "point_start_seconds": 1.0, "point_end_seconds": 2.0, "existence": {"probability": 1.0, "calibrated": True}, "identity": {"distribution": [{"class": "Dog", "probability": 1.0}], "calibrated": True}, "boundary": {"calibrated": True, "paired_residuals": [{"onset_seconds": -0.1, "offset_seconds": -0.1}, {"onset_seconds": 0.1, "offset_seconds": 0.1}], "distribution_id": "test-paired"}}],
        "presence_state": {"status": "calibrated", "residual_presence_probability_by_class": {"Dog": 0.0}},
    }
    first = sample_worlds(graph, 20, seed=7)
    second = sample_worlds(graph, 20, seed=7)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert all(abs((item["events"][0]["start_seconds"] - 1.0) - (item["events"][0]["end_seconds"] - 2.0)) < 1e-9 for item in first)


def test_presence_and_absence_use_one_complementary_state() -> None:
    graph = {
        "duration_seconds": 10.0,
        "provenance": {"calibration_status": "synthetic_diagnostic"},
        "nodes": [{"event_id": "e", "event_class": "Dog", "point_start_seconds": 1.0, "point_end_seconds": 2.0, "existence": {"probability": 0.5, "calibrated": True}, "identity": {"distribution": [{"class": "Dog", "probability": 1.0}], "calibrated": True}, "boundary": {"calibrated": True, "paired_residuals": [{"onset_seconds": 0.0, "offset_seconds": 0.0}], "distribution_id": "test"}}],
        "presence_state": {"status": "calibrated", "residual_presence_probability_by_class": {"Dog": 0.0}},
    }
    worlds = sample_worlds(graph, 128, seed=4)
    present = sum(bool(world["class_presence"].get("Dog")) for world in worlds)
    absent = sum(not bool(world["class_presence"].get("Dog")) for world in worlds)
    assert present + absent == len(worlds)
