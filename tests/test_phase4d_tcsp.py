"""Phase 4D diagnostic-suite and RRD audit regressions."""

from __future__ import annotations

from collections import Counter

from scripts.phase4c_tcsp import TCSPVariableBinder
from scripts.phase4d_tcsp import build_diagnostic_suite


def test_diagnostic_suite_has_target_size_and_family_balance() -> None:
    suite = build_diagnostic_suite()
    assert len(suite) == 100
    assert Counter(item["family"] for item in suite) == {
        "repeated_events": 20,
        "explicit_coreference": 15,
        "paraphrases": 15,
        "temporal_direction": 15,
        "negation_scope": 15,
        "conjunctions": 10,
        "ambiguity": 10,
    }


def test_diagnostic_references_are_synthetic_and_not_human_verified() -> None:
    suite = build_diagnostic_suite()
    assert all(item["authorship"] == "machine_authored_synthetic_diagnostic" for item in suite)
    assert all(item["human_verified"] is False for item in suite)
    assert all(item["reference_logical_form"] is not None or item["expected_status"] != "SUPPORTED" for item in suite)


def test_rrd_default_distinctness_is_separate_from_legacy_mode() -> None:
    query = "A dog is before a cat, and a dog is after the cat."
    strict = TCSPVariableBinder().compile(query, mode="coreference")
    legacy = TCSPVariableBinder().compile(query, mode="legacy_bare_coreference")
    assert len([item for item in strict["typed_variables"] if item["class"] == "Dog"]) == 2
    assert len([item for item in legacy["typed_variables"] if item["class"] == "Dog"]) == 1


def test_explicit_same_marker_can_bind_repeated_class() -> None:
    query = "A dog is before a cat, and the same dog is after a blender."
    compiled = TCSPVariableBinder().compile(query, mode="coreference")
    dogs = [item for item in compiled["typed_variables"] if item["class"] == "Dog"]
    assert compiled["status"] == "SUPPORTED"
    assert len(dogs) == 1
    assert len(dogs[0]["mention_ids"]) == 2
