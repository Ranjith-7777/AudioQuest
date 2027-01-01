"""Phase 5D metric and ablation contract tests."""

from __future__ import annotations

from scripts.phase5d_integrated_evaluation import (
    prediction_metrics,
    remove_distinctness,
    remove_temporal_constraints,
)


def row(status: str) -> dict[str, object]:
    return {"status": status, "statistics": {"runtime_seconds": 0.1}}


def test_abstentions_are_separate_from_false_negatives() -> None:
    metrics = prediction_metrics([row("SAT"), row("UNSAT"), row("UNKNOWN_PRESENCE"), row("AMBIGUOUS")], [True, False, True, False])
    assert metrics["tp"] == 1
    assert metrics["tn"] == 1
    assert metrics["fn"] == 0
    assert metrics["abstained_positive"] == 1
    assert metrics["abstained_negative"] == 1
    assert metrics["abstention_rate"] == 0.5


def test_distinctness_ablation_removes_only_distinctness() -> None:
    form = {"variables": [{"id": "a", "class": "Dog", "distinct_from": ["b"]}, {"id": "b", "class": "Cat", "distinct_from": ["a"]}], "predicates": [{"op": "BEFORE", "x": "a", "y": "b"}]}
    ablated = remove_distinctness(form)
    assert all(variable["distinct_from"] == [] for variable in ablated["variables"])
    assert form["variables"][0]["distinct_from"] == ["b"]


def test_temporal_ablation_preserves_presence_predicates() -> None:
    form = {"variables": [{"id": "a", "class": "Dog", "distinct_from": []}, {"id": "b", "class": "Cat", "distinct_from": []}], "predicates": [{"op": "PRESENT", "class": "Dog"}, {"op": "BEFORE", "x": "a", "y": "b"}, {"op": "ABSENT", "class": "Speech"}]}
    ablated = remove_temporal_constraints(form)
    assert [predicate["op"] for predicate in ablated["predicates"]] == ["PRESENT", "ABSENT"]


def test_metric_precision_recall_f1_on_decided_subset() -> None:
    metrics = prediction_metrics([row("SAT"), row("SAT"), row("UNSAT")], [True, False, False])
    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["tn"] == 1
    assert metrics["fn"] == 0
    assert metrics["precision_on_decided"] == 0.5
    assert metrics["recall_on_decided"] == 1.0
