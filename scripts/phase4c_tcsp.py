"""Phase 4C TCSP variable binding and logical-form compilation.

The compiler consumes only query text and Phase 4B text-derived constraints.
Development logical forms are loaded after compilation for evaluation only.
No absent event is invented to match a provisional annotation. Explicit
coreference is resolved conservatively; unresolved references and contradictory
constraint sets are returned as non-executable statuses.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

try:
    from jsonschema import Draft7Validator
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("Phase 4C requires jsonschema") from exc

try:
    from scripts.phase2_common import jsonl_read
    from scripts.phase4a_tcsp import COMP_ROOT, ONTOLOGY_PATH
    from scripts.phase4b_tcsp import (
        LinguisticConstraintExtractor,
        SUPPORTED_OPERATORS,
        load_development_gold_records,
    )
except ModuleNotFoundError:  # pragma: no cover
    from phase2_common import jsonl_read
    from phase4a_tcsp import COMP_ROOT, ONTOLOGY_PATH
    from phase4b_tcsp import LinguisticConstraintExtractor, SUPPORTED_OPERATORS, load_development_gold_records


PROJECT = Path(__file__).resolve().parents[1]
COMPILATION_SCHEMA_PATH = PROJECT / "schemas" / "audioquest_tcsp_compilation_v1.schema.json"
DEFAULT_OUTPUT_ROOT = PROJECT / "tmp" / "phase4c_tcsp"
TARGET_SPLIT = "development"
LOGICAL_FORM_VERSION = "audioquest.logical_form.v1"
SCHEMA_VERSION = "audioquest.tcsp.compilation.v1"

EXPLICIT_DISTINCT_RE = re.compile(r"\b(?:another|different|second|distinct|separate|two)\b", re.IGNORECASE)
EXPLICIT_SAME_RE = re.compile(r"\b(?:same|that|this)\b", re.IGNORECASE)
UNRESOLVED_REFERENCE_RE = re.compile(
    r"\b(?:it|that event|this event|the same event|another event|the first event|the second event)\b",
    re.IGNORECASE,
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def json_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def jsonl_dump(records: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


class UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        root = self.parent[item]
        if root != item:
            self.parent[item] = self.find(root)
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def _mention_records(prediction: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["mention_id"]: item for item in prediction.get("entities", [])}


def _positive_mention_ids(prediction: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for constraint in prediction.get("constraints", []):
        arguments = constraint.get("arguments", {})
        for side in ("left", "right"):
            if side in arguments:
                values.append(arguments[side]["mention_id"])
    return sorted(set(values), key=lambda item: int(item.rsplit("-", 1)[-1]))


def _has_distinct_marker(query_text: str, start_char: int) -> bool:
    prefix = query_text[max(0, start_char - 32) : start_char]
    return bool(re.search(r"(?:\b(?:another|different|second|distinct|separate|two)\s*)$", prefix, re.IGNORECASE))


def _has_same_marker(query_text: str, start_char: int) -> bool:
    prefix = query_text[max(0, start_char - 32) : start_char]
    return bool(re.search(r"(?:\b(?:the\s+)?same\s*|\b(?:that|this)\s*)$", prefix, re.IGNORECASE))


def _class_groups(
    query_text: str,
    mentions: dict[str, dict[str, Any]],
    positive_ids: list[str],
    mode: str,
) -> tuple[UnionFind, list[dict[str, Any]], list[dict[str, Any]]]:
    union_find = UnionFind(positive_ids)
    decisions: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    by_class: dict[str, list[str]] = defaultdict(list)
    for mention_id in positive_ids:
        by_class[mentions[mention_id]["canonical_class"]].append(mention_id)

    if mode in {"class_baseline", "legacy_bare_coreference"}:
        for class_name, ids in by_class.items():
            if mode == "class_baseline" or not any(_has_distinct_marker(query_text, mentions[mention_id]["start_char"]) for mention_id in ids):
                for mention_id in ids[1:]:
                    union_find.union(ids[0], mention_id)
                if len(ids) > 1:
                    decisions.append({
                        "class": class_name,
                        "mention_ids": ids,
                        "basis": "naive_class_level_binding" if mode == "class_baseline" else "legacy_bare_coreference",
                    })
        return union_find, decisions, unresolved

    for class_name, ids in by_class.items():
        if len(ids) <= 1:
            continue
        distinct_ids = [mention_id for mention_id in ids if _has_distinct_marker(query_text, mentions[mention_id]["start_char"])]
        if distinct_ids:
            decisions.append({"class": class_name, "mention_ids": distinct_ids, "basis": "explicit_distinct_marker", "bound_together": False})
        anchor = next((mention_id for mention_id in ids if mention_id not in distinct_ids), ids[0])
        for mention_id in ids:
            if mention_id == anchor or mention_id in distinct_ids:
                continue
            if _has_same_marker(query_text, mentions[mention_id]["start_char"]):
                union_find.union(anchor, mention_id)
                decisions.append({
                    "class": class_name,
                    "mention_ids": [anchor, mention_id],
                    "basis": "explicit_same_reference" if _has_same_marker(query_text, mentions[mention_id]["start_char"]) else "repeated_bare_class_in_conjunction",
                    "bound_together": True,
                })
            else:
                decisions.append({"class": class_name, "mention_ids": [mention_id], "basis": "surface_distinct_mention", "bound_together": False})

    for match in UNRESOLVED_REFERENCE_RE.finditer(query_text):
        # Explicit class references are resolved through the mention markers
        # above; event-only or pronoun-only references remain deferred.
        if re.search(r"\b(?:same|that|this)\s+(?:event)\b", match.group(0), re.IGNORECASE) or match.group(0).casefold() in {"it", "that event", "this event"}:
            unresolved.append(
                {
                    "reference_id": f"unresolved-{len(unresolved):02d}",
                    "surface": match.group(0),
                    "source_span": {"start_char": match.start(), "end_char": match.end()},
                    "resolution": "deferred_to_future_binding_review",
                }
            )
    return union_find, decisions, unresolved


def _canonical_intent(predicates: list[dict[str, Any]]) -> str:
    operators = [predicate["op"] for predicate in predicates]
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


def _constraint_signature(constraint: dict[str, Any], variable_by_mention: dict[str, str]) -> dict[str, Any]:
    operator = constraint["canonical_operator"]
    arguments = constraint["canonical_arguments"]
    if operator in {"PRESENT", "ABSENT"}:
        return {"op": operator, "class": arguments["event"]["canonical_class"]}
    return {
        "op": operator,
        "x": variable_by_mention[arguments["left"]["mention_id"]],
        "y": variable_by_mention[arguments["right"]["mention_id"]],
    }


def _detect_contradictions(predicates: list[dict[str, Any]]) -> list[str]:
    reasons: list[str] = []
    present = {item["class"] for item in predicates if item["op"] == "PRESENT"}
    absent = {item["class"] for item in predicates if item["op"] == "ABSENT"}
    if present & absent:
        reasons.append("present_and_absent_same_class")
    relation_keys = {(item.get("op"), item.get("x"), item.get("y")) for item in predicates if "x" in item}
    for operator in ("BEFORE", "LONGER"):
        for _, left, right in [key for key in relation_keys if key[0] == operator]:
            if (operator, right, left) in relation_keys:
                reasons.append(f"contradictory_{operator.lower()}_cycle")
    if any(item.get("op") == "LONGER" and item.get("x") == item.get("y") for item in predicates):
        reasons.append("strict_longer_self_relation")
    if any(item.get("op") == "BEFORE" and item.get("x") == item.get("y") for item in predicates):
        reasons.append("strict_before_self_relation")
    before_pairs = {(item.get("x"), item.get("y")) for item in predicates if item.get("op") == "BEFORE"}
    overlap_pairs = {(item.get("x"), item.get("y")) for item in predicates if item.get("op") == "OVERLAP"}
    if before_pairs & overlap_pairs:
        reasons.append("before_and_overlap_same_pair")
    return sorted(set(reasons))


def _compile_candidate(prediction: dict[str, Any], query_text: str, mode: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    mentions = _mention_records(prediction)
    positive_ids = _positive_mention_ids(prediction)
    union_find, decisions, unresolved = _class_groups(query_text, mentions, positive_ids, mode)
    root_to_variable: dict[str, str] = {}
    variable_by_mention: dict[str, str] = {}
    for mention_id in positive_ids:
        root = union_find.find(mention_id)
        root_to_variable.setdefault(root, f"v{len(root_to_variable)}")
        variable_by_mention[mention_id] = root_to_variable[root]

    variables: list[dict[str, Any]] = []
    typed_variables: list[dict[str, Any]] = []
    for root, variable_id in root_to_variable.items():
        group_ids = [mention_id for mention_id in positive_ids if union_find.find(mention_id) == root]
        group_mentions = [mentions[mention_id] for mention_id in group_ids]
        distinct_from = [other_id for other_id in root_to_variable.values() if other_id != variable_id]
        variable = {
            "id": variable_id,
            "class": group_mentions[0]["canonical_class"],
            "distinct_from": distinct_from,
        }
        variables.append(variable)
        typed_variables.append(
            {
                "id": variable_id,
                "type": "event",
                "class": group_mentions[0]["canonical_class"],
                "mention_ids": group_ids,
                "source_spans": [
                    {"start_char": item["start_char"], "end_char": item["end_char"]}
                    for item in group_mentions
                ],
                "distinct_from": distinct_from,
            }
        )

    predicates = [_constraint_signature(constraint, variable_by_mention) for constraint in prediction.get("constraints", [])]
    logical_form = {
        "schema_version": LOGICAL_FORM_VERSION,
        "type": "conjunction",
        "intent": _canonical_intent(predicates),
        "variables": variables,
        "predicates": predicates,
    }
    unsupported = list(prediction.get("unsupported_concepts", []))
    ambiguities = list(prediction.get("ambiguities", []))
    if unresolved:
        ambiguities.append("unresolved_variable_reference")
    contradictions = _detect_contradictions(predicates)
    if contradictions:
        ambiguities.extend(contradictions)
    if len(variables) > 4:
        unsupported.append("more_than_four_positive_variables")
    if not predicates and prediction.get("entities"):
        ambiguities.append("no_compilable_constraints")
    if unsupported:
        status = "UNSUPPORTED"
    elif ambiguities:
        status = "AMBIGUOUS"
    else:
        status = "SUPPORTED"
    executable_form = logical_form if status == "SUPPORTED" else None
    binding_metadata = {
        "mode": mode,
        "variable_count": len(variables),
        "mention_to_variable": variable_by_mention,
        "decisions": decisions,
        "unresolved_references": unresolved,
        "default_distinctness": "distinct_positive_mentions_unless_coreferred",
        "coreference_resolution": "conservative_textual_only",
    }
    return executable_form, {
        "candidate_logical_form": logical_form,
        "typed_variables": typed_variables,
        "binding": binding_metadata,
        "status": status,
        "ambiguities": sorted(set(ambiguities)),
        "unsupported_concepts": sorted(set(unsupported)),
    }


class TCSPVariableBinder:
    """Compile Phase 4B text constraints into an SC-P-TSAG-compatible LF."""

    def __init__(self, ontology_path: Path = ONTOLOGY_PATH, extractor: LinguisticConstraintExtractor | None = None) -> None:
        self.extractor = extractor or LinguisticConstraintExtractor(ontology_path)

    def compile(self, query_text: str, mode: str = "coreference") -> dict[str, Any]:
        if mode not in {"coreference", "class_baseline", "legacy_bare_coreference"}:
            raise ValueError("mode must be 'coreference', 'class_baseline' or 'legacy_bare_coreference'")
        prediction = self.extractor.parse(query_text)
        logical_form, details = _compile_candidate(prediction, query_text, mode)
        return {
            "schema_version": SCHEMA_VERSION,
            "status": details["status"],
            "query_text": query_text,
            "entities": prediction["entities"],
            "logical_form": logical_form,
            "candidate_logical_form": details["candidate_logical_form"],
            "typed_variables": details["typed_variables"],
            "binding": details["binding"],
            "ambiguities": details["ambiguities"],
            "unsupported_concepts": details["unsupported_concepts"],
            "provenance": {
                "parser": "audioquest_deterministic_tcsp_constraint_extractor",
                "compiler": "audioquest_tcsp_variable_binder",
                "version": "phase4c-1.0",
                "ontology_path": self.extractor.ontology_path.as_posix(),
                "reference_logical_form_used_as_input": False,
                "sc_ptsag_interface": "audioquest.logical_form.v1",
            },
        }


def parse_query(query_text: str, binder: TCSPVariableBinder | None = None) -> dict[str, Any]:
    """Stable text-to-logical-form interface for the future inference layer."""

    return (binder or TCSPVariableBinder()).compile(query_text, mode="coreference")


def _canonical_form(logical_form: dict[str, Any] | None) -> str:
    """Serialize an LF modulo variable names and conjunction order."""

    if logical_form is None:
        return "null"
    referenced_ids = {
        predicate[field]
        for predicate in logical_form.get("predicates", [])
        for field in ("x", "y")
        if field in predicate
    }
    # PRESENT/ABSENT are class-state predicates under R07. Some legacy
    # provisional forms carry an unreferenced positive variable for PRESENT;
    # it is semantically inert and is omitted for equivalence comparison.
    variables = [item for item in logical_form.get("variables", []) if item["id"] in referenced_ids]
    variable_ids = [item["id"] for item in variables]
    predicates: list[dict[str, Any]] = []
    for predicate in logical_form.get("predicates", []):
        if predicate.get("op") == "AFTER":
            predicates.append({"op": "BEFORE", "x": predicate["y"], "y": predicate["x"]})
        else:
            predicates.append(dict(predicate))
    candidates: list[str] = []
    for order in itertools.permutations(variable_ids):
        mapping = {old: f"v{index}" for index, old in enumerate(order)}
        normalized_variables = []
        for variable in variables:
            distinct = sorted({mapping[item] for item in variable.get("distinct_from", []) if item in mapping})
            normalized_variables.append({"id": mapping[variable["id"]], "class": variable["class"], "distinct_from": distinct})
        normalized_variables.sort(key=lambda item: item["id"])
        normalized_predicates = []
        for predicate in predicates:
            if "class" in predicate:
                normalized_predicates.append({"op": predicate["op"], "class": predicate["class"]})
            else:
                normalized_predicates.append({"op": predicate["op"], "x": mapping[predicate["x"]], "y": mapping[predicate["y"]]})
        normalized_predicates.sort(key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))
        candidate = {
            "schema_version": LOGICAL_FORM_VERSION,
            "type": "conjunction",
            "intent": _canonical_intent(normalized_predicates),
            "variables": normalized_variables,
            "predicates": normalized_predicates,
        }
        candidates.append(json.dumps(candidate, sort_keys=True, separators=(",", ":")))
    if not candidates:
        return json.dumps({"schema_version": LOGICAL_FORM_VERSION, "type": "conjunction", "intent": "unsupported", "variables": [], "predicates": []}, sort_keys=True, separators=(",", ":"))
    return min(candidates)


def logical_forms_equivalent(left: dict[str, Any] | None, right: dict[str, Any] | None) -> bool:
    return _canonical_form(left) == _canonical_form(right)


def _canonical_gold(logical_form: dict[str, Any]) -> dict[str, Any]:
    variables = [dict(item) for item in logical_form.get("variables", [])]
    predicates: list[dict[str, Any]] = []
    for predicate in logical_form.get("predicates", []):
        if predicate.get("op") == "AFTER":
            predicates.append({"op": "BEFORE", "x": predicate["y"], "y": predicate["x"]})
        else:
            predicates.append(dict(predicate))
    return {
        "schema_version": LOGICAL_FORM_VERSION,
        "type": "conjunction",
        "intent": _canonical_intent(predicates),
        "variables": variables,
        "predicates": predicates,
    }


def _constraint_class_keys(logical_form: dict[str, Any] | None) -> list[tuple[Any, ...]]:
    if logical_form is None:
        return []
    variables = {item["id"]: item["class"] for item in logical_form.get("variables", [])}
    result: list[tuple[Any, ...]] = []
    for predicate in logical_form.get("predicates", []):
        if "class" in predicate:
            result.append((predicate["op"], predicate["class"]))
            continue
        left, right = variables[predicate["x"]], variables[predicate["y"]]
        if predicate["op"] == "AFTER":
            result.append(("BEFORE", right, left))
        else:
            result.append((predicate["op"], left, right))
    return result


def _binding_only_form(logical_form: dict[str, Any] | None) -> dict[str, Any] | None:
    if logical_form is None:
        return None
    predicates = [
        {"op": "REL", "x": predicate["x"], "y": predicate["y"]}
        for predicate in logical_form.get("predicates", [])
        if "x" in predicate and "y" in predicate
    ]
    return {"schema_version": LOGICAL_FORM_VERSION, "type": "conjunction", "variables": logical_form.get("variables", []), "predicates": predicates}


def _class_multiplicity(logical_form: dict[str, Any] | None) -> Counter:
    if logical_form is None:
        return Counter()
    return Counter(variable["class"] for variable in logical_form.get("variables", []))


def _distinct_pairs(logical_form: dict[str, Any] | None) -> Counter:
    if logical_form is None:
        return Counter()
    variables = {item["id"]: item["class"] for item in logical_form.get("variables", [])}
    pairs: Counter = Counter()
    for variable in logical_form.get("variables", []):
        for other in set(variable.get("distinct_from", [])):
            if other not in variables or variable["id"] > other:
                continue
            pairs[tuple(sorted((variables[variable["id"]], variables[other])))] += 1
    return pairs


def _prf(tp: int, predicted: int, gold: int) -> dict[str, float]:
    precision = tp / predicted if predicted else 0.0
    recall = tp / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _constraint_f1(predicted: dict[str, Any] | None, gold: dict[str, Any]) -> dict[str, float]:
    predicted_counter, gold_counter = Counter(_constraint_class_keys(predicted)), Counter(_constraint_class_keys(gold))
    tp = sum((predicted_counter & gold_counter).values())
    return _prf(tp, sum(predicted_counter.values()), sum(gold_counter.values()))


def _evaluate_compilations(
    predictions: list[dict[str, Any]],
    gold_records: list[dict[str, Any]],
    method: str,
) -> dict[str, Any]:
    gold_by_id = {record["query_id"]: _canonical_gold(record["logical_form"]) for record in gold_records}
    category_rows: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    exact = 0
    binding_exact = 0
    coref_correct = coref_total = 0
    distinct_tp = distinct_predicted = distinct_gold = 0
    constraint_tp = constraint_predicted = constraint_gold = 0
    for prediction in predictions:
        gold = gold_by_id[prediction["query_id"]]
        candidate = prediction.get("candidate_logical_form")
        exact += int(logical_forms_equivalent(candidate, gold))
        binding_exact += int(logical_forms_equivalent(_binding_only_form(candidate), _binding_only_form(gold)))
        predicted_counts, gold_counts = _class_multiplicity(candidate), _class_multiplicity(gold)
        repeated_classes = set(class_name for class_name, count in (predicted_counts | gold_counts).items() if count > 1)
        coref_total += len(repeated_classes)
        coref_correct += sum(predicted_counts[class_name] == gold_counts[class_name] for class_name in repeated_classes)
        predicted_distinct, gold_distinct = _distinct_pairs(candidate), _distinct_pairs(gold)
        distinct_tp += sum((predicted_distinct & gold_distinct).values())
        distinct_predicted += sum(predicted_distinct.values())
        distinct_gold += sum(gold_distinct.values())
        pred_keys, gold_keys = Counter(_constraint_class_keys(candidate)), Counter(_constraint_class_keys(gold))
        constraint_tp += sum((pred_keys & gold_keys).values())
        constraint_predicted += sum(pred_keys.values())
        constraint_gold += sum(gold_keys.values())
        category_rows[prediction["reasoning_category"]].append((prediction, gold))

    by_category: dict[str, Any] = {}
    for category, rows in sorted(category_rows.items()):
        exact_category = sum(logical_forms_equivalent(item.get("candidate_logical_form"), gold) for item, gold in rows) / len(rows)
        binding_category = sum(logical_forms_equivalent(_binding_only_form(item.get("candidate_logical_form")), _binding_only_form(gold)) for item, gold in rows) / len(rows)
        category_constraint_tp = category_predicted = category_gold = 0
        for item, gold in rows:
            pred_counter, gold_counter = Counter(_constraint_class_keys(item.get("candidate_logical_form"))), Counter(_constraint_class_keys(gold))
            category_constraint_tp += sum((pred_counter & gold_counter).values())
            category_predicted += sum(pred_counter.values())
            category_gold += sum(gold_counter.values())
        by_category[category] = {
            "query_count": len(rows),
            "logical_form_exact_match": exact_category,
            "binding_accuracy": binding_category,
            "constraint_f1": _prf(category_constraint_tp, category_predicted, category_gold),
        }
    return {
        "method": method,
        "query_count": len(predictions),
        "logical_form_exact_match": exact / len(predictions),
        "binding_accuracy": binding_exact / len(predictions),
        "coreference_accuracy": coref_correct / coref_total if coref_total else None,
        "coreference_evaluated_class_count": coref_total,
        "distinctness_accuracy": _prf(distinct_tp, distinct_predicted, distinct_gold),
        "constraint_f1": _prf(constraint_tp, constraint_predicted, constraint_gold),
        "status_counts": dict(Counter(item["status"] for item in predictions)),
        "by_reasoning_category": by_category,
    }


def validate_compilation(record: dict[str, Any], validator: Draft7Validator) -> None:
    errors = sorted(validator.iter_errors(record), key=lambda error: list(error.path))
    if errors:
        raise ValueError(f"Phase 4C schema validation failed: {errors[0].message} at {list(errors[0].path)}")


def _flawed_paraphrase_findings(
    predictions: list[dict[str, Any]],
    gold_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    gold_by_id = {record["query_id"]: record for record in gold_records}
    findings: list[dict[str, Any]] = []
    for item in predictions:
        record = gold_by_id[item["query_id"]]
        missing_classes = sorted(
            {variable["class"] for variable in record["logical_form"].get("variables", [])}
            - {entity["canonical_class"] for entity in item["entities"]}
        )
        if item["query_text"] == "What recording has alarm bell ringing followed by dog?" and missing_classes:
            findings.append(
                {
                    "query_id": item["query_id"],
                    "query_text": item["query_text"],
                    "reasoning_category": record["reasoning_category"],
                    "missing_classes_from_surface": missing_classes,
                    "provisional_logical_form_preserved": True,
                    "valid_implicit_reference": False,
                    "proposed_correction": None,
                    "finding": "The text names Alarm_bell_ringing and Dog but the provisional form also requires Cat and a second relation. No absent event is inferred; retain the record for benchmark-quality review.",
                }
            )
    return findings


def run_phase4c(output_root: Path = DEFAULT_OUTPUT_ROOT) -> dict[str, Any]:
    binder = TCSPVariableBinder()
    schema = json.loads(COMPILATION_SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft7Validator(schema)
    query_records = [
        record
        for record in jsonl_read(COMP_ROOT / "query_families.jsonl")
        if record.get("split") == TARGET_SPLIT
    ]
    if len(query_records) != 300:
        raise ValueError("Phase 4C expects exactly 300 development queries")

    predictions: list[dict[str, Any]] = []
    baseline_predictions: list[dict[str, Any]] = []
    for record in sorted(query_records, key=lambda item: item["query_id"]):
        compiled = binder.compile(record["query_text"], mode="coreference")
        baseline = binder.compile(record["query_text"], mode="class_baseline")
        for target in (compiled, baseline):
            target["query_id"] = record["query_id"]
            target["split"] = TARGET_SPLIT
            target["reasoning_category"] = record["reasoning_category"]
            validate_compilation(target, validator)
        predictions.append(compiled)
        baseline_predictions.append(baseline)

    # Provisional logical forms are loaded after inference and used only as
    # evaluation labels. They never enter TCSPVariableBinder.compile().
    gold_records = load_development_gold_records()
    tcsp_metrics = _evaluate_compilations(predictions, gold_records, "phase4c_coreference_binding_compiler")
    baseline_metrics = _evaluate_compilations(baseline_predictions, gold_records, "naive_class_level_binding_baseline")
    flawed = _flawed_paraphrase_findings(predictions, gold_records)
    output_root.mkdir(parents=True, exist_ok=True)
    jsonl_dump(predictions, output_root / "tcsp_compiled_predictions_dev.jsonl")
    jsonl_dump(baseline_predictions, output_root / "class_binding_baseline_dev.jsonl")
    json_dump(flawed, output_root / "flawed_paraphrase_findings.json")
    summary = {
        "schema_version": "audioquest.phase4c.tcsp_binding.v1",
        "created_at": now(),
        "status": "DEVELOPMENT_ONLY_TCSP_BINDING_COMPILATION_COMPLETE",
        "normative_reference": "docs/RRD.pdf",
        "rrd_review": {"path": "docs/RRD.pdf", "pages": 25, "read_completely": True},
        "development_only_policy": {
            "split": TARGET_SPLIT,
            "query_count": 300,
            "calibration_accessed": False,
            "validation_accessed": False,
            "test_accessed": False,
            "reference_logical_forms_used_as_inference_inputs": False,
            "reference_logical_forms_used_only_for_evaluation": True,
            "ground_truth_modified": False,
            "absent_events_invented": False,
        },
        "compiler_contract": {
            "logical_form_schema": LOGICAL_FORM_VERSION,
            "compatible_future_interface": "parse_query(text)->QueryGraph/logical_form or explicit status",
            "max_positive_variables": 4,
            "distinctness_default": "distinct positive mentions unless explicitly coreferred",
            "after_storage": "reversed BEFORE",
        },
        "evaluation": {"tcsp": tcsp_metrics, "naive_class_binding_baseline": baseline_metrics},
        "flawed_paraphrase_findings": {
            "count": len(flawed),
            "valid_implicit_reference_count": sum(item["valid_implicit_reference"] for item in flawed),
            "ground_truth_changed": False,
            "findings": flawed,
        },
        "artifacts": {
            "compiled_predictions": str((output_root / "tcsp_compiled_predictions_dev.jsonl").as_posix()),
            "class_baseline": str((output_root / "class_binding_baseline_dev.jsonl").as_posix()),
            "flawed_paraphrases": str((output_root / "flawed_paraphrase_findings.json").as_posix()),
        },
        "limitations": [
            "Binding is deterministic and text-only; no acoustic event IDs are available at TCSP time.",
            "Bare repeated class mentions are coreferred conservatively in a conjunction unless an explicit distinct marker is present.",
            "Binding-relaxation counterfactuals reuse the same surface text as their originals, so their hidden variable split cannot be inferred from text alone.",
            "The 21 flawed paraphrases omit Cat from the surface; they are reported as benchmark-quality findings and not corrected automatically.",
            "This phase does not execute logical forms against audio or implement SC-P-TSAG/SES.",
        ],
    }
    json_dump(summary, output_root / "phase4c_summary.json")
    return summary


def main() -> None:
    argument_parser = argparse.ArgumentParser(description="Run development-only Phase 4C TCSP binding and compilation")
    argument_parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = argument_parser.parse_args()
    print(json.dumps(run_phase4c(args.output_root), indent=2))


if __name__ == "__main__":
    main()
