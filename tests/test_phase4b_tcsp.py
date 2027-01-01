"""Independently authored Phase 4B TCSP regression tests."""

from __future__ import annotations

import json

from jsonschema import Draft7Validator

from scripts.phase4b_tcsp import (
    CONSTRAINT_SCHEMA_PATH,
    LinguisticConstraintExtractor,
    _lexical_parse,
    load_ontology,
    validate_prediction,
)


def _ops(prediction: dict) -> list[str]:
    return [item["surface_operator"] for item in prediction["constraints"]]


def test_all_six_supported_operators_and_after_normalization() -> None:
    parser = LinguisticConstraintExtractor()
    prediction = parser.parse(
        "A dog is present, no speech is present, a cat is before a blender, "
        "a dog is after a cat, dishes overlap the dog, and frying lasts longer than running water."
    )
    assert set(_ops(prediction)) == {"PRESENT", "ABSENT", "BEFORE", "AFTER", "OVERLAP", "LONGER"}
    after = next(item for item in prediction["constraints"] if item["surface_operator"] == "AFTER")
    assert after["canonical_operator"] == "BEFORE"
    assert after["canonical_directionality"] == "right_before_left"


def test_reversed_ordering_preserves_direction_and_source_spans() -> None:
    query = "The dog follows the cat."
    prediction = LinguisticConstraintExtractor().parse(query)
    constraint = prediction["constraints"][0]
    assert constraint["surface_operator"] == "AFTER"
    assert constraint["canonical_arguments"]["left"]["canonical_class"] == "Cat"
    assert constraint["canonical_arguments"]["right"]["canonical_class"] == "Dog"
    assert query[constraint["cue_span"]["start_char"] : constraint["cue_span"]["end_char"]].lower() == "follows"


def test_overlap_duration_inversion_and_complex_conjunction() -> None:
    prediction = LinguisticConstraintExtractor().parse(
        "A cat and a dog happen together, the cat outlasts the blender, and dishes is before the dog."
    )
    assert _ops(prediction) == ["OVERLAP", "LONGER", "BEFORE"]
    assert [
        (item["canonical_arguments"]["left"]["canonical_class"], item["canonical_arguments"]["right"]["canonical_class"])
        for item in prediction["constraints"]
        if item["surface_operator"] in {"LONGER", "BEFORE"}
    ] == [("Cat", "Blender"), ("Dishes", "Dog")]


def test_negation_scope_is_clip_wide() -> None:
    prediction = LinguisticConstraintExtractor().parse("Find a dog occurring without any speech.")
    absent = next(item for item in prediction["constraints"] if item["surface_operator"] == "ABSENT")
    assert absent["negation_scope"] == "clip_wide"
    assert prediction["normalization"]["negation_scope"] == "clip_wide"


def test_negated_relation_and_disjunction_are_unsupported() -> None:
    parser = LinguisticConstraintExtractor()
    negated = parser.parse("A dog is not before a cat.")
    disjunctive = parser.parse("A dog or a cat is present.")
    assert negated["status"] == "UNSUPPORTED"
    assert "negated_relation_not_supported" in negated["unsupported_concepts"]
    assert disjunctive["status"] == "UNSUPPORTED"
    assert "disjunction_or_uncertain_scope" in disjunctive["unsupported_concepts"]


def test_unresolved_reference_is_preserved_for_phase4c() -> None:
    prediction = LinguisticConstraintExtractor().parse("The same event is before a cat.")
    assert prediction["status"] == "AMBIGUOUS"
    references = prediction["variable_binding"]["unresolved_variable_references"]
    assert references[0]["resolution"] == "deferred_to_phase4c_binding"


def test_ambiguous_temporal_structure_is_not_silently_normalized() -> None:
    prediction = LinguisticConstraintExtractor().parse("A dog occurs between a cat and a blender.")
    assert prediction["status"] == "AMBIGUOUS"
    assert "ambiguous_temporal_structure" in prediction["ambiguities"]


def test_phase4a_contradictory_presence_is_ambiguous() -> None:
    prediction = LinguisticConstraintExtractor().parse("Speech is present, and no speech is present.")
    assert prediction["status"] == "AMBIGUOUS"
    assert "same_class_present_and_absent_in_one_query" in prediction["ambiguities"]
    assert {item["surface_operator"] for item in prediction["constraints"]} == {"PRESENT", "ABSENT"}


def test_prediction_schema_and_lexical_baseline() -> None:
    schema = json.loads(CONSTRAINT_SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft7Validator(schema)
    prediction = LinguisticConstraintExtractor().parse("Cat overlaps dishes.")
    validate_prediction(prediction, validator)
    lexical = _lexical_parse("Cat overlaps dishes.", load_ontology())
    assert lexical["constraints"][0]["surface_operator"] == "OVERLAP"
