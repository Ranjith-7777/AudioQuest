"""Phase 5C exact shared-variable solver tests."""

from __future__ import annotations

import math

from scripts.phase5c_scp_tsag_solver import (
    solve_exhaustive,
    solve_independent_constraints,
    solve_structured,
)
from scripts.phase5b_scp_tsag import hard_world_from_events


def event(event_id: str, event_class: str, start: float, end: float) -> dict[str, object]:
    return {"event_id": event_id, "event_class": event_class, "start_seconds": start, "end_seconds": end}


def test_shared_variable_solver_rejects_different_witnesses() -> None:
    world = hard_world_from_events([
        event("bell", "Alarm_bell_ringing", 2.0, 3.0),
        event("dog_early", "Dog", 0.0, 1.0),
        event("dog_late", "Dog", 4.0, 5.0),
        event("thunder", "Frying", 4.0, 5.0),
    ], known_complete=True)
    query = {"variables": [{"id": "b", "class": "Alarm_bell_ringing", "distinct_from": ["d"]}, {"id": "d", "class": "Dog", "distinct_from": ["b"]}, {"id": "t", "class": "Frying", "distinct_from": ["b", "d"]}], "predicates": [{"op": "BEFORE", "x": "b", "y": "d"}, {"op": "BEFORE", "x": "d", "y": "t"}]}
    structured = solve_structured(query, world)
    independent = solve_independent_constraints(query, world)
    exhaustive = solve_exhaustive(query, world)
    assert structured["truth"] is False
    assert exhaustive["truth"] is False
    assert independent["truth"] is True


def test_distinctness_blocks_same_event_reuse() -> None:
    world = hard_world_from_events([event("dog", "Dog", 1.0, 2.0)], known_complete=True)
    query = {"variables": [{"id": "d1", "class": "Dog", "distinct_from": ["d2"]}, {"id": "d2", "class": "Dog", "distinct_from": ["d1"]}], "predicates": [{"op": "OVERLAP", "x": "d1", "y": "d2"}]}
    assert solve_structured(query, world)["truth"] is False
    assert solve_exhaustive(query, world)["truth"] is False
    assert solve_independent_constraints(query, world, class_level=True)["truth"] is True


def test_multiple_witnesses_are_preserved() -> None:
    world = hard_world_from_events([event("dog_1", "Dog", 0.0, 1.0), event("dog_2", "Dog", 0.5, 1.5), event("cat", "Cat", 2.0, 3.0)], known_complete=True)
    query = {"variables": [{"id": "d", "class": "Dog", "distinct_from": ["c"]}, {"id": "c", "class": "Cat", "distinct_from": ["d"]}], "predicates": [{"op": "BEFORE", "x": "d", "y": "c"}]}
    result = solve_structured(query, world)
    assert result["truth"] is True
    assert len(result["witness_assignments"]) == 2


def test_structured_solver_matches_exhaustive_and_prunes() -> None:
    world = hard_world_from_events([event("d1", "Dog", 0.0, 1.0), event("d2", "Dog", 3.0, 4.0), event("c", "Cat", 2.0, 3.0)], known_complete=True)
    query = {"variables": [{"id": "d", "class": "Dog", "distinct_from": ["c"]}, {"id": "c", "class": "Cat", "distinct_from": ["d"]}], "predicates": [{"op": "BEFORE", "x": "d", "y": "c"}]}
    structured = solve_structured(query, world)
    exhaustive = solve_exhaustive(query, world)
    assert structured["truth"] == exhaustive["truth"]
    assert structured["statistics"]["candidate_assignments_examined"] <= exhaustive["statistics"]["candidate_assignments_examined"]


def test_unknown_presence_is_not_unsat() -> None:
    world = hard_world_from_events([event("cat", "Cat", 0.0, 1.0)], known_complete=False)
    query = {"variables": [{"id": "d", "class": "Dog", "distinct_from": []}], "predicates": [{"op": "PRESENT", "class": "Dog"}]}
    result = solve_structured(query, world, calibration_status="uncalibrated_point_diagnostic")
    assert result["status"] == "UNKNOWN_PRESENCE"
    assert result["truth"] is None
