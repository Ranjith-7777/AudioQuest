import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from phase2_common import evaluate_logical_form, logical_form_with_aliases  # noqa: E402


def event(event_id, event_class, start, end):
    return {
        "event_id": event_id,
        "event_class": event_class,
        "start_seconds": start,
        "end_seconds": end,
    }


def lf(variables, predicates):
    return {"variables": variables, "predicates": predicates}


def test_strict_endpoint_and_equal_duration_semantics():
    events = [event("a", "Cat", 0.0, 1.0), event("b", "Dog", 1.0, 2.0)]
    before = lf(
        [{"id": "x", "class": "Cat", "distinct_from": ["y"]}, {"id": "y", "class": "Dog", "distinct_from": ["x"]}],
        [{"op": "BEFORE", "x": "x", "y": "y"}],
    )
    overlap = lf(
        [{"id": "x", "class": "Cat", "distinct_from": ["y"]}, {"id": "y", "class": "Dog", "distinct_from": ["x"]}],
        [{"op": "OVERLAP", "x": "x", "y": "y"}],
    )
    assert evaluate_logical_form(before, events)["relevance"] == 0
    assert evaluate_logical_form(overlap, events)["relevance"] == 0
    equal = lf(
        [{"id": "x", "class": "Cat", "distinct_from": ["y"]}, {"id": "y", "class": "Dog", "distinct_from": ["x"]}],
        [{"op": "LONGER", "x": "x", "y": "y"}],
    )
    assert evaluate_logical_form(equal, events)["relevance"] == 0


def test_shared_binding_failure_and_relaxed_binding():
    events = [
        event("dog_before", "Dog", 0.2, 0.8),
        event("bell", "Alarm_bell_ringing", 1.0, 1.6),
        event("cat", "Cat", 4.0, 4.5),
        event("dog_after", "Dog", 4.6, 5.4),
    ]
    query = lf(
        [
            {"id": "b", "class": "Alarm_bell_ringing", "distinct_from": ["d", "c"]},
            {"id": "d", "class": "Dog", "distinct_from": ["b", "c"]},
            {"id": "c", "class": "Cat", "distinct_from": ["b", "d"]},
        ],
        [
            {"op": "BEFORE", "x": "b", "y": "d"},
            {"op": "BEFORE", "x": "d", "y": "c"},
        ],
    )
    assert evaluate_logical_form(query, events)["relevance"] == 0
    relaxed = logical_form_with_aliases(query)
    relaxed_result = evaluate_logical_form(relaxed, events)
    assert relaxed_result["relevance"] == 1
    assert relaxed_result["assignment_count"] == 1


def test_multiple_valid_witnesses_are_retained():
    events = [
        event("bell", "Alarm_bell_ringing", 1.0, 1.6),
        event("dog1", "Dog", 2.0, 2.8),
        event("dog2", "Dog", 3.0, 3.8),
        event("cat", "Cat", 5.0, 5.8),
    ]
    query = lf(
        [
            {"id": "b", "class": "Alarm_bell_ringing", "distinct_from": ["d", "c"]},
            {"id": "d", "class": "Dog", "distinct_from": ["b", "c"]},
            {"id": "c", "class": "Cat", "distinct_from": ["b", "d"]},
        ],
        [
            {"op": "BEFORE", "x": "b", "y": "d"},
            {"op": "BEFORE", "x": "d", "y": "c"},
        ],
    )
    result = evaluate_logical_form(query, events)
    assert result["relevance"] == 1
    assert result["assignment_count"] == 2


def test_original_and_counterfactual_can_both_be_true():
    events = [
        event("bell_early", "Alarm_bell_ringing", 1.0, 1.6),
        event("dog_original", "Dog", 3.0, 4.0),
        event("cat_late", "Cat", 6.0, 7.0),
        event("cat_early", "Cat", 2.0, 2.6),
        event("dog_alternative", "Dog", 5.0, 5.8),
        event("bell_late", "Alarm_bell_ringing", 8.0, 8.8),
    ]
    original = lf(
        [
            {"id": "b", "class": "Alarm_bell_ringing", "distinct_from": ["d", "c"]},
            {"id": "d", "class": "Dog", "distinct_from": ["b", "c"]},
            {"id": "c", "class": "Cat", "distinct_from": ["b", "d"]},
        ],
        [{"op": "BEFORE", "x": "b", "y": "d"}, {"op": "BEFORE", "x": "d", "y": "c"}],
    )
    alternative = lf(
        original["variables"],
        [{"op": "AFTER", "x": "d", "y": "b"}, {"op": "AFTER", "x": "d", "y": "c"}],
    )
    assert evaluate_logical_form(original, events)["relevance"] == 1
    assert evaluate_logical_form(alternative, events)["relevance"] == 1


def test_logical_form_round_trip():
    value = {"schema_version": "audioquest.logical_form.v1", "variables": [], "predicates": []}
    assert json.loads(json.dumps(value)) == value

