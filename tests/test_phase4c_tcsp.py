"""Independently authored Phase 4C binding and compilation regressions."""

from __future__ import annotations

import json

from jsonschema import Draft7Validator

from scripts.phase4c_tcsp import (
    COMPILATION_SCHEMA_PATH,
    TCSPVariableBinder,
    _detect_contradictions,
    logical_forms_equivalent,
    parse_query,
    validate_compilation,
)


def test_same_event_coreference_reuses_one_typed_variable() -> None:
    compiled = TCSPVariableBinder().compile("A dog is before a cat, and the same dog is after a blender.")
    assert compiled["status"] == "SUPPORTED"
    dogs = [item for item in compiled["typed_variables"] if item["class"] == "Dog"]
    assert len(dogs) == 1
    assert len(dogs[0]["mention_ids"]) == 2
    assert [(item["x"], item["y"]) for item in compiled["logical_form"]["predicates"]] == [("v0", "v1"), ("v2", "v0")]


def test_another_event_remains_distinct_from_repeated_class() -> None:
    compiled = TCSPVariableBinder().compile("A dog is before a cat, and another dog is after the cat.")
    assert compiled["status"] == "SUPPORTED"
    dogs = [item for item in compiled["typed_variables"] if item["class"] == "Dog"]
    assert len(dogs) == 2
    assert dogs[0]["id"] in dogs[1]["distinct_from"]
    assert dogs[1]["id"] in dogs[0]["distinct_from"]


def test_class_level_baseline_overmerges_explicitly_distinct_events() -> None:
    binder = TCSPVariableBinder()
    structured = binder.compile("A dog is before a cat, and another dog is after the cat.", mode="coreference")
    baseline = binder.compile("A dog is before a cat, and another dog is after the cat.", mode="class_baseline")
    assert len([item for item in structured["typed_variables"] if item["class"] == "Dog"]) == 2
    assert len([item for item in baseline["typed_variables"] if item["class"] == "Dog"]) == 1


def test_unresolved_pronoun_is_not_guessed() -> None:
    compiled = TCSPVariableBinder().compile("A dog is before a cat, and that event is after a blender.")
    assert compiled["status"] == "AMBIGUOUS"
    assert "unresolved_variable_reference" in compiled["ambiguities"]
    assert compiled["logical_form"] is None


def test_contradictory_constraints_are_rejected() -> None:
    # Under RRD default distinctness, repeated bare classes are not silently
    # merged and therefore do not form a contradiction by themselves.
    compiled = TCSPVariableBinder().compile("A dog is before a cat, and the cat is before the dog.")
    assert compiled["status"] == "SUPPORTED"
    assert len(compiled["typed_variables"]) == 4

    # Once variable identity is explicit, the compiler's contradiction check
    # rejects the strict BEFORE cycle.
    assert _detect_contradictions(
        [
            {"op": "BEFORE", "x": "v0", "y": "v1"},
            {"op": "BEFORE", "x": "v1", "y": "v0"},
        ]
    ) == ["contradictory_before_cycle"]


def test_presence_state_does_not_require_an_event_instance_variable() -> None:
    compiled = TCSPVariableBinder().compile("Frying is present, and no speech is present.")
    assert compiled["status"] == "SUPPORTED"
    assert compiled["logical_form"]["variables"] == []
    assert {item["op"] for item in compiled["logical_form"]["predicates"]} == {"PRESENT", "ABSENT"}


def test_logical_form_equivalence_ignores_variable_names_and_order() -> None:
    left = {
        "schema_version": "audioquest.logical_form.v1",
        "type": "conjunction",
        "intent": "order",
        "variables": [
            {"id": "a", "class": "Dog", "distinct_from": ["b"]},
            {"id": "b", "class": "Cat", "distinct_from": ["a"]},
        ],
        "predicates": [{"op": "BEFORE", "x": "a", "y": "b"}],
    }
    right = {
        "schema_version": "audioquest.logical_form.v1",
        "type": "conjunction",
        "intent": "order",
        "variables": [
            {"id": "y", "class": "Cat", "distinct_from": ["x"]},
            {"id": "x", "class": "Dog", "distinct_from": ["y"]},
        ],
        "predicates": [{"op": "BEFORE", "x": "x", "y": "y"}],
    }
    assert logical_forms_equivalent(left, right)


def test_compilation_schema_and_round_trip_serialization() -> None:
    compiled = TCSPVariableBinder().compile("A dog overlaps a cat.")
    schema = json.loads(COMPILATION_SCHEMA_PATH.read_text(encoding="utf-8"))
    validate_compilation(compiled, Draft7Validator(schema))
    assert json.loads(json.dumps(compiled, sort_keys=True)) == compiled
    assert compiled["provenance"]["sc_ptsag_interface"] == "audioquest.logical_form.v1"


def test_parse_query_interface_returns_executable_or_explicit_status() -> None:
    supported = parse_query("A dog is before a cat.")
    ambiguous = parse_query("A dog is before a cat, and that event is after a blender.")
    assert supported["logical_form"]["schema_version"] == "audioquest.logical_form.v1"
    assert supported["status"] == "SUPPORTED"
    assert ambiguous["status"] == "AMBIGUOUS"
    assert ambiguous["logical_form"] is None
