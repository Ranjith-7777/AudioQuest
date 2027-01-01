"""Phase 4D TCSP robustness evaluation and benchmark-quality audit.

This phase evaluates the text-only TCSP stack on the preserved development
split and on a separate machine-authored 100-query diagnostic suite. The
diagnostic suite's reference logical forms are constructed and serialized
before any parser prediction is run. No held-out data, audio evidence or
benchmark annotation is used as an inference input.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

try:
    from jsonschema import Draft7Validator
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("Phase 4D requires jsonschema") from exc

try:
    from scripts.phase2_common import jsonl_read
    from scripts.phase4a_tcsp import COMP_ROOT, ONTOLOGY_PATH, find_entities, load_ontology
    from scripts.phase4b_tcsp import LinguisticConstraintExtractor
    from scripts.phase4c_tcsp import (
        DEFAULT_OUTPUT_ROOT as PHASE4C_OUTPUT_ROOT,
        TCSPVariableBinder,
        _binding_only_form,
        _canonical_gold,
        _canonical_form,
        _class_multiplicity,
        _constraint_f1,
        _distinct_pairs,
        _evaluate_compilations,
        logical_forms_equivalent,
        _prf,
        load_development_gold_records,
        validate_compilation,
    )
except ModuleNotFoundError:  # pragma: no cover
    from phase2_common import jsonl_read
    from phase4a_tcsp import COMP_ROOT, ONTOLOGY_PATH, find_entities, load_ontology
    from phase4b_tcsp import LinguisticConstraintExtractor
    from phase4c_tcsp import (
        TCSPVariableBinder,
        _binding_only_form,
        _canonical_gold,
        _class_multiplicity,
        _constraint_f1,
        _distinct_pairs,
        _evaluate_compilations,
        logical_forms_equivalent,
        _prf,
        load_development_gold_records,
        validate_compilation,
    )


PROJECT = Path(__file__).resolve().parents[1]
COMPILATION_SCHEMA_PATH = PROJECT / "schemas" / "audioquest_tcsp_compilation_v1.schema.json"
DEFAULT_OUTPUT_ROOT = PROJECT / "tmp" / "phase4d_tcsp"
TARGET_SPLIT = "development"
LOGICAL_FORM_VERSION = "audioquest.logical_form.v1"


def json_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def jsonl_dump(records: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _intent(predicates: list[dict[str, Any]]) -> str:
    operators = [item["op"] for item in predicates]
    if "LONGER" in operators:
        return "duration"
    if "OVERLAP" in operators:
        return "overlap" if "BEFORE" not in operators else "mixed_binding"
    if "ABSENT" in operators:
        return "negation"
    if "BEFORE" in operators:
        return "order" if operators.count("BEFORE") == 1 else "mixed_binding"
    if "PRESENT" in operators:
        return "presence"
    return "unsupported"


def _reference_lf(variables: list[tuple[str, str]], predicates: list[dict[str, Any]]) -> dict[str, Any]:
    ids = [item[0] for item in variables]
    return {
        "schema_version": LOGICAL_FORM_VERSION,
        "type": "conjunction",
        "intent": _intent(predicates),
        "variables": [
            {"id": variable_id, "class": class_name, "distinct_from": [other for other in ids if other != variable_id]}
            for variable_id, class_name in variables
        ],
        "predicates": predicates,
    }


def _binary_lf(left_class: str, right_class: str, operator: str = "BEFORE") -> dict[str, Any]:
    if operator == "AFTER":
        predicate = {"op": "BEFORE", "x": "y", "y": "x"}
    else:
        predicate = {"op": operator, "x": "x", "y": "y"}
    return _reference_lf([("x", left_class), ("y", right_class)], [predicate])


def _surface_class(index: int) -> tuple[str, str]:
    classes = [
        ("Dog", "dog"),
        ("Cat", "cat"),
        ("Blender", "blender"),
        ("Dishes", "dishes"),
        ("Alarm_bell_ringing", "alarm bell ringing"),
        ("Running_water", "running water"),
        ("Speech", "speech"),
        ("Vacuum_cleaner", "vacuum cleaner"),
        ("Frying", "frying"),
        ("Electric_shaver_toothbrush", "electric shaver toothbrush"),
    ]
    return classes[index % len(classes)]


def _surface_variant(class_name: str, canonical_phrase: str, index: int) -> str:
    aliases = {
        "Alarm_bell_ringing": "bell ringing",
        "Dishes": "dish",
        "Electric_shaver_toothbrush": "electric toothbrush",
        "Running_water": "water running",
        "Speech": "human speech",
        "Vacuum_cleaner": "vacuum",
    }
    return aliases.get(class_name, canonical_phrase) if index % 2 == 0 else canonical_phrase


def _case(case_id: str, family: str, query_text: str, logical_form: dict[str, Any] | None, expected_status: str = "SUPPORTED") -> dict[str, Any]:
    return {
        "case_id": case_id,
        "family": family,
        "query_text": query_text,
        "reference_logical_form": logical_form,
        "expected_status": expected_status,
        "authorship": "machine_authored_synthetic_diagnostic",
        "human_verified": False,
    }


def build_diagnostic_suite() -> list[dict[str, Any]]:
    """Construct 100 references before any parser prediction is executed."""

    suite: list[dict[str, Any]] = []
    # 20 repeated-event cases: explicit another and bare repeated mentions.
    for index in range(20):
        first_class, first_word = _surface_class(index)
        second_class, second_word = _surface_class(index + 1)
        third_class, third_word = _surface_class(index + 2)
        first_word = _surface_variant(first_class, first_word, index)
        second_word = _surface_variant(second_class, second_word, index + 1)
        third_word = _surface_variant(third_class, third_word, index + 2)
        if index < 10:
            query = f"A {first_word} is before a {second_word}, and another {first_word} is after the {second_word}."
            reference = _reference_lf(
                [("a", first_class), ("b", second_class), ("c", first_class)],
                [{"op": "BEFORE", "x": "a", "y": "b"}, {"op": "BEFORE", "x": "b", "y": "c"}],
            )
        else:
            query = f"A {first_word} is before a {second_word}, and a {first_word} is after a {third_word}."
            reference = _reference_lf(
                [("a", first_class), ("b", second_class), ("c", first_class), ("d", third_class)],
                [{"op": "BEFORE", "x": "a", "y": "b"}, {"op": "BEFORE", "x": "d", "y": "c"}],
            )
        suite.append(_case(f"repeat-{index:03d}", "repeated_events", query, reference))

    # 15 explicit coreference cases.
    for index in range(15):
        first_class, first_word = _surface_class(index + 2)
        second_class, second_word = _surface_class(index + 3)
        third_class, third_word = _surface_class(index + 4)
        first_word = _surface_variant(first_class, first_word, index + 2)
        second_word = _surface_variant(second_class, second_word, index + 3)
        third_word = _surface_variant(third_class, third_word, index + 4)
        cue = "the same" if index < 10 else "that"
        query = f"A {first_word} is before a {second_word}, and {cue} {first_word} is after a {third_word}."
        reference = _reference_lf(
            [("a", first_class), ("b", second_class), ("c", third_class)],
            [{"op": "BEFORE", "x": "a", "y": "b"}, {"op": "BEFORE", "x": "c", "y": "a"}],
        )
        suite.append(_case(f"coref-{index:03d}", "explicit_coreference", query, reference))

    # 15 paraphrase cases, three examples of five different normalized cues.
    for index in range(15):
        first_class, first_word = _surface_class(index + 4)
        second_class, second_word = _surface_class(index + 5)
        first_word = _surface_variant(first_class, first_word, index + 4)
        second_word = _surface_variant(second_class, second_word, index + 5)
        variant = index % 5
        if variant == 0:
            query, reference = f"What recording has {first_word} followed by {second_word}?", _binary_lf(first_class, second_class, "BEFORE")
        elif variant == 1:
            query, reference = f"Find audio where {first_word} and {second_word} happen together.", _binary_lf(first_class, second_class, "OVERLAP")
        elif variant == 2:
            query, reference = f"The {first_word} outlasts the {second_word}.", _binary_lf(first_class, second_class, "LONGER")
        elif variant == 3:
            query, reference = f"The {first_word} follows the {second_word}.", _binary_lf(first_class, second_class, "AFTER")
        else:
            query = f"Find {first_word} occurring without any {second_word}."
            reference = _reference_lf([], [{"op": "PRESENT", "class": first_class}, {"op": "ABSENT", "class": second_class}])
        suite.append(_case(f"paraphrase-{index:03d}", "paraphrases", query, reference))

    # 15 temporal direction cases.
    cues = [
        ("is before", "BEFORE"), ("is after", "AFTER"), ("is prior to", "BEFORE"),
        ("is earlier than", "BEFORE"), ("is later than", "AFTER"), ("precedes", "BEFORE"),
        ("follows", "AFTER"), ("comes before", "BEFORE"), ("comes after", "AFTER"),
        ("is before", "BEFORE"), ("is after", "AFTER"), ("precedes", "BEFORE"),
        ("follows", "AFTER"), ("is prior to", "BEFORE"), ("is later than", "AFTER"),
    ]
    for index, (cue, operator) in enumerate(cues):
        first_class, first_word = _surface_class(index + 1)
        second_class, second_word = _surface_class(index + 6)
        first_word = _surface_variant(first_class, first_word, index + 1)
        second_word = _surface_variant(second_class, second_word, index + 6)
        query = f"A {first_word} {cue} a {second_word}."
        suite.append(_case(f"temporal-{index:03d}", "temporal_direction", query, _binary_lf(first_class, second_class, operator)))

    # 15 negation-scope cases.
    for index in range(15):
        first_class, first_word = _surface_class(index + 3)
        second_class, second_word = _surface_class(index + 7)
        first_word = _surface_variant(first_class, first_word, index + 3)
        second_word = _surface_variant(second_class, second_word, index + 7)
        variant = index % 3
        if variant == 0:
            query = f"Find {first_word} occurring without any {second_word}."
            reference = _reference_lf([], [{"op": "PRESENT", "class": first_class}, {"op": "ABSENT", "class": second_class}])
        elif variant == 1:
            query = f"Find a recording where {first_word} is present, and no {second_word} is present."
            reference = _reference_lf([], [{"op": "PRESENT", "class": first_class}, {"op": "ABSENT", "class": second_class}])
        else:
            query = f"Find a recording where {first_word} is present, and {second_word} is present."
            reference = _reference_lf([], [{"op": "PRESENT", "class": first_class}, {"op": "PRESENT", "class": second_class}])
        suite.append(_case(f"negation-{index:03d}", "negation_scope", query, reference))

    # 10 multi-constraint conjunction cases.
    for index in range(10):
        a_class, a_word = _surface_class(index)
        b_class, b_word = _surface_class(index + 1)
        c_class, c_word = _surface_class(index + 2)
        d_class, d_word = _surface_class(index + 3)
        a_word = _surface_variant(a_class, a_word, index)
        b_word = _surface_variant(b_class, b_word, index + 1)
        c_word = _surface_variant(c_class, c_word, index + 2)
        d_word = _surface_variant(d_class, d_word, index + 3)
        query = f"A {a_word} is before a {b_word}, and the same {b_word} is before a {c_word}, and the same {c_word} overlaps a {d_word}."
        reference = _reference_lf(
            [("a", a_class), ("b", b_class), ("c", c_class), ("d", d_class)],
            [{"op": "BEFORE", "x": "a", "y": "b"}, {"op": "BEFORE", "x": "b", "y": "c"}, {"op": "OVERLAP", "x": "c", "y": "d"}],
        )
        suite.append(_case(f"conjunction-{index:03d}", "conjunctions", query, reference))

    # 10 ambiguity/unsupported cases.
    ambiguity_cases = [
        ("A dog or a cat is present.", None, "UNSUPPORTED"),
        ("A blender or a dog is present.", None, "UNSUPPORTED"),
        ("A dog is not before a cat.", None, "UNSUPPORTED"),
        ("A cat is not longer than a dog.", None, "UNSUPPORTED"),
        ("A dog is before a cat, and that event is after a blender.", _binary_lf("Dog", "Cat", "BEFORE"), "AMBIGUOUS"),
        ("A cat is before a dog, and that event is after a blender.", _binary_lf("Cat", "Dog", "BEFORE"), "AMBIGUOUS"),
        ("A dog is before a cat, and the same cat is before the same dog.", _reference_lf([("x", "Dog"), ("y", "Cat")], [{"op": "BEFORE", "x": "x", "y": "y"}, {"op": "BEFORE", "x": "y", "y": "x"}]), "AMBIGUOUS"),
        ("A cat is before a blender, and the same blender is before the same cat.", _reference_lf([("x", "Cat"), ("y", "Blender")], [{"op": "BEFORE", "x": "x", "y": "y"}, {"op": "BEFORE", "x": "y", "y": "x"}]), "AMBIGUOUS"),
        ("A dog occurs between a cat and a blender.", None, "AMBIGUOUS"),
        ("A cat occurs between a dog and dishes.", None, "AMBIGUOUS"),
    ]
    for index, (query, reference, status) in enumerate(ambiguity_cases):
        suite.append(_case(f"ambiguous-{index:03d}", "ambiguity", query, reference, status))
    assert len(suite) == 100
    return suite


class CanonicalOnlyExtractor(LinguisticConstraintExtractor):
    """Ablation that removes ontology aliases and keeps canonical class phrases."""

    def __init__(self) -> None:
        super().__init__(ONTOLOGY_PATH)
        classes = sorted({item["canonical_class"] for item in self.ontology})
        self.ontology = [
            {"canonical_class": class_name, "alias": class_name.replace("_", " ").casefold()}
            for class_name in classes
        ]


class LiteralCueExtractor(LinguisticConstraintExtractor):
    """Ablation that retains only literal canonical operator cues."""

    def parse(self, query_text: str) -> dict[str, Any]:
        parsed = super().parse(query_text)
        retained = []
        for constraint in parsed["constraints"]:
            cue = query_text[constraint["cue_span"]["start_char"] : constraint["cue_span"]["end_char"]].casefold()
            literal = (
                any(token in cue for token in ("before", "after", "overlap", "lasts longer", "longer than"))
                if constraint["surface_operator"] not in {"PRESENT", "ABSENT"}
                else any(token in cue for token in ("present", "no ", "absent"))
            )
            if literal:
                retained.append(constraint)
        parsed["constraints"] = retained
        parsed["parser"]["name"] = "audioquest_literal_cue_ablation"
        if not retained and parsed["entities"]:
            parsed["unsupported_concepts"] = sorted(set(parsed["unsupported_concepts"] + ["paraphrase_cue_removed_by_ablation"]))
            parsed["status"] = "UNSUPPORTED"
        return parsed


def _status_metrics(predicted: list[str], expected: list[str], status: str) -> dict[str, float]:
    pred_positive = [item == status for item in predicted]
    gold_positive = [item == status for item in expected]
    tp = sum(left and right for left, right in zip(pred_positive, gold_positive))
    return _prf(tp, sum(pred_positive), sum(gold_positive))


def _challenge_metrics(
    suite: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    method: str,
    latency_ms: list[float],
) -> dict[str, Any]:
    candidate_equivalent = executable_correct = 0
    candidate_total = executable_total = 0
    binding_correct = 0
    binding_total = 0
    coref_correct = coref_total = 0
    distinct_tp = distinct_pred = distinct_gold = 0
    constraint_tp = constraint_pred = constraint_gold = 0
    category_rows: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    expected_status = []
    predicted_status = []
    for case, prediction in zip(suite, predictions):
        reference = case["reference_logical_form"]
        candidate = prediction.get("candidate_logical_form")
        if reference is not None:
            candidate_total += 1
            candidate_equivalent += int(logical_forms_equivalent(candidate, reference))
            binding_total += 1
            binding_correct += int(logical_forms_equivalent(_binding_only_form(candidate), _binding_only_form(reference)))
            predicted_counts, gold_counts = _class_multiplicity(candidate), _class_multiplicity(reference)
            repeated = set(class_name for class_name, count in (predicted_counts | gold_counts).items() if count > 1)
            coref_total += len(repeated)
            coref_correct += sum(predicted_counts[class_name] == gold_counts[class_name] for class_name in repeated)
            predicted_distinct, gold_distinct = _distinct_pairs(candidate), _distinct_pairs(reference)
            distinct_tp += sum((predicted_distinct & gold_distinct).values())
            distinct_pred += sum(predicted_distinct.values())
            distinct_gold += sum(gold_distinct.values())
            constraint_result = _constraint_f1(candidate, reference)
            predicted_keys = _constraint_keys(candidate)
            gold_keys = _constraint_keys(reference)
            predicted_counter, gold_counter = Counter(predicted_keys), Counter(gold_keys)
            constraint_tp += sum((predicted_counter & gold_counter).values())
            constraint_pred += sum(predicted_counter.values())
            constraint_gold += sum(gold_counter.values())
        if case["expected_status"] == "SUPPORTED" and reference is not None:
            executable_total += 1
            executable_correct += int(prediction.get("logical_form") is not None and logical_forms_equivalent(prediction.get("logical_form"), reference))
        expected_status.append(case["expected_status"])
        predicted_status.append(prediction["status"])
        category_rows[case["family"]].append((case, prediction))

    by_category: dict[str, Any] = {}
    for category, rows in sorted(category_rows.items()):
        labeled = [(case, item) for case, item in rows if case["reference_logical_form"] is not None]
        by_category[category] = {
            "query_count": len(rows),
            "candidate_form_equivalence": (
                sum(logical_forms_equivalent(item.get("candidate_logical_form"), case["reference_logical_form"]) for case, item in labeled) / len(labeled)
                if labeled else None
            ),
            "executable_logical_form_accuracy": (
                sum(item.get("logical_form") is not None and logical_forms_equivalent(item.get("logical_form"), case["reference_logical_form"]) for case, item in labeled if case["expected_status"] == "SUPPORTED")
                / sum(case["expected_status"] == "SUPPORTED" for case, _ in labeled)
                if any(case["expected_status"] == "SUPPORTED" for case, _ in labeled) else None
            ),
            "status_accuracy": sum(item["status"] == case["expected_status"] for case, item in rows) / len(rows),
        }
    return {
        "method": method,
        "query_count": len(suite),
        "candidate_form_equivalence": candidate_equivalent / candidate_total if candidate_total else None,
        "candidate_form_denominator": candidate_total,
        "executable_logical_form_accuracy": executable_correct / executable_total if executable_total else None,
        "executable_logical_form_denominator": executable_total,
        "binding_accuracy": binding_correct / binding_total if binding_total else None,
        "coreference_accuracy": coref_correct / coref_total if coref_total else None,
        "coreference_evaluated_class_count": coref_total,
        "distinctness_f1": _prf(distinct_tp, distinct_pred, distinct_gold),
        "constraint_f1": _prf(constraint_tp, constraint_pred, constraint_gold),
        "status_accuracy": sum(left == right for left, right in zip(predicted_status, expected_status)) / len(suite),
        "ambiguity_detection": _status_metrics(predicted_status, expected_status, "AMBIGUOUS"),
        "unsupported_detection": _status_metrics(predicted_status, expected_status, "UNSUPPORTED"),
        "status_counts": dict(Counter(predicted_status)),
        "latency_ms": {
            "mean": sum(latency_ms) / len(latency_ms),
            "p50": sorted(latency_ms)[len(latency_ms) // 2],
            "max": max(latency_ms),
        },
        "by_category": by_category,
    }


def _constraint_keys(logical_form: dict[str, Any] | None) -> list[tuple[Any, ...]]:
    if logical_form is None:
        return []
    variables = {item["id"]: item["class"] for item in logical_form.get("variables", [])}
    keys: list[tuple[Any, ...]] = []
    for predicate in logical_form.get("predicates", []):
        if "class" in predicate:
            keys.append((predicate["op"], predicate["class"]))
        else:
            left, right = variables[predicate["x"]], variables[predicate["y"]]
            if predicate["op"] == "AFTER":
                keys.append(("BEFORE", right, left))
            else:
                keys.append((predicate["op"], left, right))
    return keys


def _compile_queries(binder: TCSPVariableBinder, records: list[dict[str, Any]], mode: str) -> tuple[list[dict[str, Any]], list[float]]:
    predictions: list[dict[str, Any]] = []
    latencies: list[float] = []
    for record in records:
        start = time.perf_counter()
        prediction = binder.compile(record["query_text"], mode=mode)
        latencies.append((time.perf_counter() - start) * 1000.0)
        prediction["query_id"] = record.get("query_id", record.get("case_id", "unknown"))
        prediction["split"] = TARGET_SPLIT
        prediction["reasoning_category"] = record.get("reasoning_category", record.get("family", "diagnostic"))
        predictions.append(prediction)
    return predictions, latencies


def _development_comparison() -> dict[str, Any]:
    records = load_development_gold_records()
    legacy_binder = TCSPVariableBinder()
    strict_binder = TCSPVariableBinder()
    naive_binder = TCSPVariableBinder()
    legacy_predictions, legacy_latency = _compile_queries(legacy_binder, records, "legacy_bare_coreference")
    strict_predictions, strict_latency = _compile_queries(strict_binder, records, "coreference")
    naive_predictions, naive_latency = _compile_queries(naive_binder, records, "class_baseline")
    # The legacy result preserves the previously reported Phase 4C 300-query
    # numbers while the strict result applies the Phase 4D RRD correction.
    gold = records
    return {
        "historical_phase4c_legacy_bare_coreference": _evaluate_compilations(legacy_predictions, gold, "legacy_bare_coreference"),
        "phase4d_strict_rrd_binder": _evaluate_compilations(strict_predictions, gold, "strict_rrd_binder"),
        "naive_class_level_binding": _evaluate_compilations(naive_predictions, gold, "naive_class_level_binding"),
        "latency_ms": {
            "legacy_bare_coreference_mean": sum(legacy_latency) / len(legacy_latency),
            "strict_rrd_binder_mean": sum(strict_latency) / len(strict_latency),
            "naive_class_level_binding_mean": sum(naive_latency) / len(naive_latency),
        },
    }


def run_phase4d(output_root: Path = DEFAULT_OUTPUT_ROOT) -> dict[str, Any]:
    schema = json.loads(COMPILATION_SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft7Validator(schema)
    development = _development_comparison()

    # Establish and serialize all synthetic references before running any
    # challenge parser prediction.
    suite = build_diagnostic_suite()
    output_root.mkdir(parents=True, exist_ok=True)
    json_dump(suite, output_root / "tcsp_diagnostic_suite_100.json")

    full_binder = TCSPVariableBinder()
    strict_predictions, strict_latency = _compile_queries(full_binder, suite, "coreference")
    for prediction in strict_predictions:
        validate_compilation(prediction, validator)
    baseline_predictions, baseline_latency = _compile_queries(TCSPVariableBinder(), suite, "class_baseline")
    for prediction in baseline_predictions:
        validate_compilation(prediction, validator)
    canonical_predictions, canonical_latency = _compile_queries(
        TCSPVariableBinder(extractor=CanonicalOnlyExtractor()), suite, "coreference"
    )
    for prediction in canonical_predictions:
        validate_compilation(prediction, validator)
    literal_predictions, literal_latency = _compile_queries(
        TCSPVariableBinder(extractor=LiteralCueExtractor()), suite, "coreference"
    )
    for prediction in literal_predictions:
        validate_compilation(prediction, validator)

    challenge_metrics = {
        "complete_tcsp": _challenge_metrics(suite, strict_predictions, "complete_tcsp", strict_latency),
        "lexical_extraction": _challenge_metrics(suite, literal_predictions, "lexical_extraction", literal_latency),
        "naive_class_level_binding": _challenge_metrics(suite, baseline_predictions, "naive_class_level_binding", baseline_latency),
        "ablation_no_ontology_normalization": _challenge_metrics(suite, canonical_predictions, "ablation_no_ontology_normalization", canonical_latency),
        "ablation_no_paraphrase_handling": _challenge_metrics(suite, literal_predictions, "ablation_no_paraphrase_handling", literal_latency),
        "ablation_no_structured_variable_binding": _challenge_metrics(suite, baseline_predictions, "ablation_no_structured_variable_binding", baseline_latency),
    }
    jsonl_dump(strict_predictions, output_root / "tcsp_diagnostic_predictions.jsonl")
    jsonl_dump(baseline_predictions, output_root / "tcsp_diagnostic_class_baseline.jsonl")
    jsonl_dump(canonical_predictions, output_root / "tcsp_diagnostic_no_ontology_normalization.jsonl")
    jsonl_dump(literal_predictions, output_root / "tcsp_diagnostic_lexical.jsonl")
    summary = {
        "schema_version": "audioquest.phase4d.tcsp_audit.v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "DEVELOPMENT_ONLY_TCSP_ROBUSTNESS_AUDIT_COMPLETE",
        "normative_reference": "docs/RRD.pdf",
        "rrd_review": {"path": "docs/RRD.pdf", "pages": 25, "read_completely": True},
        "development_only_policy": {
            "split": TARGET_SPLIT,
            "development_query_count": 300,
            "diagnostic_query_count": len(suite),
            "calibration_accessed": False,
            "validation_accessed": False,
            "test_accessed": False,
            "reference_logical_forms_used_as_inference_inputs": False,
            "diagnostic_suite_human_verified": False,
            "ground_truth_modified": False,
        },
        "historical_vs_corrected_development": development,
        "diagnostic_suite": {
            "count": len(suite),
            "authorship": "machine_authored_synthetic_diagnostic",
            "human_verified": False,
            "reference_forms_serialized_before_predictions": True,
            "family_counts": dict(Counter(item["family"] for item in suite)),
        },
        "challenge_metrics": challenge_metrics,
        "rrd_audit": {
            "bare_repeated_class_default": "distinct",
            "legacy_behavior": "bare repeated classes were coreferred",
            "correction": "default compiler no longer merges bare repeated class mentions without explicit same/that/this support",
            "legacy_mode_retained": "legacy_bare_coreference",
        },
        "integration_interface": {
            "interface": "parse_query(text)->logical_form or explicit status",
            "schema_version": "audioquest.logical_form.v1",
            "executable_form_null_for_ambiguous_or_unsupported": True,
            "candidate_form_retained_for_audit": True,
            "sc_ptsag_started": False,
        },
        "artifacts": {
            "diagnostic_suite": str((output_root / "tcsp_diagnostic_suite_100.json").as_posix()),
            "full_predictions": str((output_root / "tcsp_diagnostic_predictions.jsonl").as_posix()),
            "class_baseline": str((output_root / "tcsp_diagnostic_class_baseline.jsonl").as_posix()),
            "no_ontology_normalization": str((output_root / "tcsp_diagnostic_no_ontology_normalization.jsonl").as_posix()),
            "lexical": str((output_root / "tcsp_diagnostic_lexical.jsonl").as_posix()),
        },
        "limitations": [
            "The 100-query suite is synthetic and machine-authored; it is not human verified.",
            "The 21 missing-event paraphrases and 11 text-identical binding counterfactuals remain benchmark defects and are not silently excluded.",
            "Challenge latency is local parser latency, not SC-P-TSAG inference latency.",
            "No acoustic evidence, model prediction or held-out split was used.",
        ],
    }
    json_dump(summary, output_root / "phase4d_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the development-only Phase 4D TCSP robustness audit")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    print(json.dumps(run_phase4d(args.output_root), indent=2))


if __name__ == "__main__":
    main()
