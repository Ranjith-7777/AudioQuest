"""Unit tests for the Phase 4A text-only TCSP foundation."""

from __future__ import annotations

import json

from scripts.phase4a_tcsp import DeterministicTCSP, ONTOLOGY_PATH, PREDICTION_SCHEMA_PATH, find_entities, load_ontology, validate_prediction


def test_multiword_entity_and_source_span() -> None:
    parser = DeterministicTCSP()
    prediction = parser.parse("Find a clip with an electric shaver toothbrush.")
    assert [item["canonical_class"] for item in prediction["entities"]] == ["Electric_shaver_toothbrush"]
    entity = prediction["entities"][0]
    assert prediction["query_text"][entity["start_char"] : entity["end_char"]].lower() == "electric shaver toothbrush"


def test_after_is_canonicalized_to_reversed_before() -> None:
    prediction = DeterministicTCSP().parse("A dog is after a cat.")
    assert prediction["status"] == "SUPPORTED"
    assert prediction["logical_form"]["predicates"] == [{"op": "BEFORE", "x": "y", "y": "x"}]
    assert prediction["normalization"]["after_canonicalized_to_reversed_before"] is True


def test_negation_is_preserved_as_clip_wide_absence() -> None:
    prediction = DeterministicTCSP().parse("A dog is present, and no speech is present.")
    assert prediction["status"] == "SUPPORTED"
    assert {item["op"] for item in prediction["logical_form"]["predicates"]} == {"PRESENT", "ABSENT"}
    assert prediction["normalization"]["negation_scope"] == "clip_wide"


def test_shared_class_mentions_reuse_one_typed_variable() -> None:
    prediction = DeterministicTCSP().parse("An alarm bell is before a dog, and dog is before a cat.")
    assert prediction["status"] == "SUPPORTED"
    assert len(prediction["typed_variables"]) == 3
    dog = next(item for item in prediction["typed_variables"] if item["class"] == "Dog")
    assert len(dog["mention_ids"]) == 2
    assert prediction["logical_form"]["predicates"] == [
        {"op": "BEFORE", "x": "x", "y": "y"},
        {"op": "BEFORE", "x": "y", "y": "z"},
    ]


def test_disjunction_and_unknown_event_are_not_silently_supported() -> None:
    prediction = DeterministicTCSP().parse("Find a flute or a dog.")
    assert prediction["status"] == "UNSUPPORTED"
    assert "disjunction_or_uncertain_scope" in prediction["unsupported_concepts"]
    assert any(item.startswith("unknown_event_term:flute") for item in prediction["unsupported_concepts"])
    assert prediction["logical_form"] is None


def test_prediction_matches_versioned_schema() -> None:
    from jsonschema import Draft7Validator

    schema = json.loads(PREDICTION_SCHEMA_PATH.read_text(encoding="utf-8"))
    prediction = DeterministicTCSP().parse("A dog overlaps a cat.")
    validate_prediction(prediction, Draft7Validator(schema))


def test_ontology_has_approved_ten_classes() -> None:
    aliases = load_ontology(ONTOLOGY_PATH)
    assert len({item["canonical_class"] for item in aliases}) == 10
