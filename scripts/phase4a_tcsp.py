"""Phase 4A deterministic TCSP foundation.

The parser consumes only query text and the approved pilot ontology. Gold
logical forms are loaded by a separate development-only evaluator after
inference and are never passed to the parser. This module implements ontology
entity recognition, conservative normalization, typed event variables,
source spans, supported operators, and explicit ambiguity/unsupported flags.
It does not construct acoustic graphs or implement SC-P-TSAG, SES, training,
or learned parsing.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

try:
    from jsonschema import Draft7Validator
except ImportError as exc:  # pragma: no cover - project requirements include jsonschema
    raise RuntimeError("Phase 4A requires jsonschema") from exc

try:
    from scripts.phase2_common import jsonl_read
except ModuleNotFoundError:
    from phase2_common import jsonl_read


PROJECT = Path(__file__).resolve().parents[1]
ONTOLOGY_PATH = PROJECT / "configs" / "tcsp_ontology.json"
PREDICTION_SCHEMA_PATH = PROJECT / "schemas" / "audioquest_tcsp_v1.schema.json"
COMP_ROOT = PROJECT / "datasets" / "processed" / "audioquest_comp_pilot"
DEFAULT_OUTPUT_ROOT = PROJECT / "tmp" / "phase4a_tcsp"
TARGET_SPLIT = "development"
SCHEMA_VERSION = "audioquest.tcsp.prediction.v1"


GRAMMAR_WORDS = {
    "a", "an", "and", "any", "are", "audio", "before", "by", "clip", "find", "followed",
    "for", "happen", "happens", "has", "in", "is", "lasts", "longer", "no", "occur",
    "occurs", "or", "recording", "than", "the", "together", "what", "where", "which",
    "with", "without", "present", "occurring", "after", "overlaps", "overlap", "is",
    "there", "either", "event", "events", "sound", "sounds", "any", "also",
}
UNSUPPORTED_MARKERS = {"or", "either", "unless", "except", "maybe", "possibly"}


@dataclass(frozen=True)
class EntityMention:
    mention_id: str
    canonical_class: str
    surface: str
    start_char: int
    end_char: int
    alias: str

    def as_record(self) -> dict[str, Any]:
        return {
            "mention_id": self.mention_id,
            "canonical_class": self.canonical_class,
            "surface": self.surface,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "alias": self.alias,
        }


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


def load_ontology(path: Path = ONTOLOGY_PATH) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    classes = data.get("canonical_classes", [])
    if len(classes) != 10:
        raise ValueError("Phase 4A expects the approved 10-class DESED ontology")
    aliases: list[dict[str, Any]] = []
    for item in classes:
        canonical = item["id"]
        for alias in set([canonical.replace("_", " ")] + item.get("aliases", [])):
            aliases.append({"canonical_class": canonical, "alias": alias.casefold()})
    return sorted(aliases, key=lambda item: (-len(item["alias"]), item["alias"], item["canonical_class"]))


def find_entities(query_text: str, ontology: list[dict[str, Any]]) -> list[EntityMention]:
    """Find longest non-overlapping ontology aliases with original char spans."""

    candidates: list[tuple[int, int, str, str]] = []
    lowered = query_text.casefold()
    for item in ontology:
        pattern = re.compile(r"(?<![\w])" + re.escape(item["alias"]) + r"(?![\w])", re.IGNORECASE)
        for match in pattern.finditer(lowered):
            candidates.append((match.start(), match.end(), item["canonical_class"], item["alias"]))
    chosen: list[tuple[int, int, str, str]] = []
    for candidate in sorted(candidates, key=lambda value: (-(value[1] - value[0]), value[0], value[2])):
        if any(candidate[0] < existing[1] and existing[0] < candidate[1] for existing in chosen):
            continue
        chosen.append(candidate)
    chosen.sort(key=lambda value: (value[0], value[1], value[2]))
    return [
        EntityMention(
            mention_id=f"mention-{index:02d}",
            canonical_class=canonical,
            surface=query_text[start:end],
            start_char=start,
            end_char=end,
            alias=alias,
        )
        for index, (start, end, canonical, alias) in enumerate(chosen)
    ]


def masked_query(query_text: str, mentions: list[EntityMention]) -> str:
    pieces: list[str] = []
    cursor = 0
    for index, mention in enumerate(mentions):
        pieces.append(query_text[cursor : mention.start_char])
        pieces.append(f"EVENT{index}")
        cursor = mention.end_char
    pieces.append(query_text[cursor:])
    return "".join(pieces).casefold()


def _entity_index(token: str) -> int:
    return int(token.removeprefix("event"))


def _extract_surface_predicates(masked: str) -> list[dict[str, Any]]:
    patterns: list[tuple[str, str]] = [
        ("BEFORE", r"\b(event\d+)\s+(?:is\s+)?before\s+(?:(?:a|an|the)\s+)?(event\d+)\b"),
        ("AFTER", r"\b(event\d+)\s+(?:is\s+)?after\s+(?:(?:a|an|the)\s+)?(event\d+)\b"),
        ("BEFORE", r"\b(event\d+)\s+followed\s+by\s+(?:(?:a|an|the)\s+)?(event\d+)\b"),
        ("OVERLAP", r"\b(event\d+)\s+overlaps?\s+(?:(?:a|an|the)\s+)?(event\d+)\b"),
        ("OVERLAP", r"\b(event\d+)\s+and\s+(?:(?:a|an|the)\s+)?(event\d+)\s+(?:happen|happens|occur|occurs|are)\s+together\b"),
        ("LONGER", r"\b(event\d+)\s+(?:lasts|is)\s+longer\s+than\s+(?:(?:a|an|the)\s+)?(event\d+)\b"),
    ]
    extracted: list[dict[str, Any]] = []
    for surface_operator, pattern in patterns:
        for match in re.finditer(pattern, masked):
            extracted.append(
                {
                    "surface_operator": surface_operator,
                    "left_mention_index": _entity_index(match.group(1)),
                    "right_mention_index": _entity_index(match.group(2)),
                    "masked_start": match.start(),
                    "masked_end": match.end(),
                }
            )
    return sorted(extracted, key=lambda item: (item["masked_start"], item["masked_end"], item["surface_operator"]))


def _extract_unary_predicates(masked: str) -> list[dict[str, Any]]:
    extracted: list[dict[str, Any]] = []
    for match in re.finditer(r"\b(event\d+)\s+(?:is\s+)?present\b|\b(event\d+)\s+occurring\b", masked):
        if re.search(r"(?:\bno|\bwithout(?:\s+any)?)\s*$", masked[max(0, match.start() - 16) : match.start()]):
            continue
        token = match.group(1) or match.group(2)
        extracted.append({"surface_operator": "PRESENT", "mention_index": _entity_index(token), "masked_start": match.start(), "masked_end": match.end()})
    for match in re.finditer(r"\b(?:no|without(?:\s+any)?)\s+(event\d+)(?:\s+is\s+present)?\b", masked):
        extracted.append({"surface_operator": "ABSENT", "mention_index": _entity_index(match.group(1)), "masked_start": match.start(), "masked_end": match.end()})
    return sorted(extracted, key=lambda item: (item["masked_start"], item["masked_end"], item["surface_operator"]))


def _unknown_content_terms(query_text: str, mentions: list[EntityMention], ontology: list[dict[str, Any]]) -> list[str]:
    recognized_spans = {(mention.start_char, mention.end_char) for mention in mentions}
    alias_tokens = {token for item in ontology for token in re.findall(r"[a-z0-9]+", item["alias"])}
    terms: list[str] = []
    for match in re.finditer(r"[A-Za-z][A-Za-z0-9'-]*", query_text.casefold()):
        if any(start <= match.start() < end for start, end in recognized_spans):
            continue
        token = match.group(0).replace("'", "")
        if token in GRAMMAR_WORDS or token in alias_tokens or len(token) <= 1:
            continue
        if token not in terms:
            terms.append(token)
    return terms


def _intent(predicates: list[dict[str, Any]]) -> str:
    operators = [predicate["op"] for predicate in predicates]
    if "LONGER" in operators:
        return "duration"
    if "OVERLAP" in operators:
        return "overlap" if operators.count("BEFORE") == 0 else "mixed_binding"
    if "ABSENT" in operators:
        return "negation"
    if operators.count("BEFORE") > 1:
        return "mixed_binding"
    if "BEFORE" in operators or "PRESENT" in operators:
        return "order" if "BEFORE" in operators else "presence"
    return "unsupported"


class DeterministicTCSP:
    """Conservative text-only parser using the approved ontology and grammar."""

    def __init__(self, ontology_path: Path = ONTOLOGY_PATH) -> None:
        self.ontology_path = ontology_path
        self.ontology = load_ontology(ontology_path)

    def parse(self, query_text: str) -> dict[str, Any]:
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError("query_text must be non-empty")
        mentions = find_entities(query_text, self.ontology)
        masked = masked_query(query_text, mentions)
        unknown_terms = _unknown_content_terms(query_text, mentions, self.ontology)
        ambiguities: list[str] = []
        unsupported: list[str] = []
        lower = query_text.casefold()
        if any(re.search(rf"\b{re.escape(marker)}\b", lower) for marker in UNSUPPORTED_MARKERS):
            unsupported.append("disjunction_or_uncertain_scope")
        if not mentions:
            unsupported.append("no_supported_event_entity")
        unsupported.extend(f"unknown_event_term:{term}" for term in unknown_terms)
        surface_predicates = _extract_surface_predicates(masked)
        unary_predicates = _extract_unary_predicates(masked)
        relation_cue_present = bool(re.search(r"\b(before|after|followed\s+by|overlaps?|longer\s+than|happen\s+together)\b", lower))
        if relation_cue_present and not surface_predicates:
            ambiguities.append("relation_missing_two_recognized_event_operands")
        if not surface_predicates and not unary_predicates and mentions:
            ambiguities.append("no_supported_operator")
        if len(mentions) > 4:
            unsupported.append("more_than_four_positive_variables_or_mentions")

        mention_by_index = {index: mention for index, mention in enumerate(mentions)}
        used_mentions: list[int] = []
        for item in surface_predicates:
            used_mentions.extend([item["left_mention_index"], item["right_mention_index"]])
        used_mentions.extend(item["mention_index"] for item in unary_predicates if item["surface_operator"] == "PRESENT")
        variable_by_class: dict[str, str] = {}
        variables: list[dict[str, Any]] = []
        typed_variables: list[dict[str, Any]] = []

        def variable_for(mention_index: int) -> str:
            mention = mention_by_index[mention_index]
            if mention.canonical_class not in variable_by_class:
                variable_id = chr(ord("x") + len(variable_by_class))
                if len(variable_by_class) >= 4:
                    unsupported.append("more_than_four_positive_variables_or_mentions")
                    variable_id = f"v{len(variable_by_class) + 1}"
                variable_by_class[mention.canonical_class] = variable_id
                variables.append({"id": variable_id, "class": mention.canonical_class, "distinct_from": []})
                typed_variables.append(
                    {
                        "id": variable_id,
                        "type": "event",
                        "class": mention.canonical_class,
                        "mention_ids": [],
                        "source_spans": [],
                        "distinct_from": [],
                    }
                )
            variable_id = variable_by_class[mention.canonical_class]
            typed = next(item for item in typed_variables if item["id"] == variable_id)
            if mention.mention_id not in typed["mention_ids"]:
                typed["mention_ids"].append(mention.mention_id)
                typed["source_spans"].append({"start_char": mention.start_char, "end_char": mention.end_char})
            return variable_id

        predicates: list[dict[str, Any]] = []
        surface_operator_records: list[dict[str, Any]] = []
        for item in surface_predicates:
            left = mention_by_index.get(item["left_mention_index"])
            right = mention_by_index.get(item["right_mention_index"])
            if left is None or right is None:
                ambiguities.append("relation_operand_out_of_range")
                continue
            left_variable = variable_for(item["left_mention_index"])
            right_variable = variable_for(item["right_mention_index"])
            surface_operator = item["surface_operator"]
            if surface_operator == "AFTER":
                op = "BEFORE"
                x, y = right_variable, left_variable
                canonicalization = "AFTER(x,y) -> BEFORE(y,x)"
            else:
                op = surface_operator
                x, y = left_variable, right_variable
                canonicalization = None
            predicate = {"op": op, "x": x, "y": y}
            predicates.append(predicate)
            surface_operator_records.append(
                {
                    "surface_operator": surface_operator,
                    "canonical_operator": op,
                    "left_mention_id": left.mention_id,
                    "right_mention_id": right.mention_id,
                    "canonical_arguments": [x, y],
                    "canonicalization": canonicalization,
                    "source_span": {"start_char": min(left.start_char, right.start_char), "end_char": max(left.end_char, right.end_char)},
                }
            )
        for item in unary_predicates:
            mention = mention_by_index.get(item["mention_index"])
            if mention is None:
                ambiguities.append("unary_operand_out_of_range")
                continue
            predicate: dict[str, Any] = {"op": item["surface_operator"], "class": mention.canonical_class}
            if item["surface_operator"] == "PRESENT":
                variable_for(item["mention_index"])
            predicates.append(predicate)
            surface_operator_records.append(
                {
                    "surface_operator": item["surface_operator"],
                    "canonical_operator": item["surface_operator"],
                    "mention_id": mention.mention_id,
                    "source_span": {"start_char": mention.start_char, "end_char": mention.end_char},
                }
            )

        for variable in variables:
            variable["distinct_from"] = [other["id"] for other in variables if other["id"] != variable["id"]]
        for variable in typed_variables:
            variable["distinct_from"] = list(next(item for item in variables if item["id"] == variable["id"])["distinct_from"])

        present_classes = {predicate["class"] for predicate in predicates if predicate["op"] == "PRESENT"}
        absent_classes = {predicate["class"] for predicate in predicates if predicate["op"] == "ABSENT"}
        if present_classes & absent_classes:
            ambiguities.append("same_class_present_and_absent_in_one_query")
        if len({predicate["op"] for predicate in predicates}) == 0 and mentions:
            ambiguities.append("no_executable_predicate")

        status = "SUPPORTED"
        if unsupported:
            status = "UNSUPPORTED"
        elif ambiguities:
            status = "AMBIGUOUS"
        logical_form: dict[str, Any] | None = None
        if status == "SUPPORTED":
            logical_form = {
                "schema_version": "audioquest.logical_form.v1",
                "type": "conjunction",
                "intent": _intent(predicates),
                "variables": variables,
                "predicates": predicates,
            }
        return {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "query_text": query_text,
            "entities": [mention.as_record() for mention in mentions],
            "typed_variables": typed_variables,
            "logical_form": logical_form,
            "surface_operators": surface_operator_records,
            "ambiguities": sorted(set(ambiguities)),
            "unsupported_concepts": sorted(set(unsupported)),
            "normalization": {
                "after_canonicalized_to_reversed_before": any(item["surface_operator"] == "AFTER" for item in surface_operator_records),
                "negation_scope": "clip_wide" if any(item["surface_operator"] == "ABSENT" for item in surface_operator_records) else None,
                "shared_class_mentions_reuse_variable": True,
            },
            "parser": {
                "name": "audioquest_deterministic_tcsp_foundation",
                "version": "phase4a-1.0",
                "ontology_path": str(self.ontology_path.as_posix()),
                "reference_logical_form_used_as_input": False,
            },
        }


def keyword_entity_classes(query_text: str, ontology: list[dict[str, Any]]) -> set[str]:
    """Simple exact alias baseline; it does not normalize operators or variables."""

    lowered = query_text.casefold()
    return {
        item["canonical_class"]
        for item in ontology
        if re.search(r"(?<![\w])" + re.escape(item["alias"]) + r"(?![\w])", lowered)
    }


def load_development_gold_records() -> list[dict[str, Any]]:
    """Load labels only for evaluation, after text-only inference is complete."""

    records: list[dict[str, Any]] = []
    for record in jsonl_read(COMP_ROOT / "query_families.jsonl"):
        if record.get("split") == TARGET_SPLIT:
            records.append(
                {
                    "query_id": record["query_id"],
                    "split": record["split"],
                    "reasoning_category": record["reasoning_category"],
                    "query_text": record["query_text"],
                    "logical_form": record["logical_form"],
                }
            )
    if len(records) != 300:
        raise ValueError("Phase 4A expects exactly 300 development queries")
    return sorted(records, key=lambda record: record["query_id"])


def gold_entity_classes(logical_form: dict[str, Any]) -> set[str]:
    return {
        item["class"]
        for item in logical_form.get("variables", [])
    } | {
        predicate["class"]
        for predicate in logical_form.get("predicates", [])
        if "class" in predicate
    }


def prf(tp: int, predicted: int, gold: int) -> dict[str, float]:
    precision = tp / predicted if predicted else 0.0
    recall = tp / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate_entity_extraction(predictions: list[dict[str, Any]], gold_records: list[dict[str, Any]], method: str) -> dict[str, Any]:
    gold_by_id = {record["query_id"]: record for record in gold_records}
    counts = Counter()
    macro_values: list[dict[str, float]] = []
    category_counts: dict[str, Counter] = defaultdict(Counter)
    exact = 0
    for prediction in predictions:
        gold = gold_by_id[prediction["query_id"]]
        predicted_classes = set(prediction["predicted_classes"])
        gold_classes = gold_entity_classes(gold["logical_form"])
        true_positive = len(predicted_classes & gold_classes)
        counts["tp"] += true_positive
        counts["predicted"] += len(predicted_classes)
        counts["gold"] += len(gold_classes)
        macro_values.append(prf(true_positive, len(predicted_classes), len(gold_classes)))
        if predicted_classes == gold_classes:
            exact += 1
        category = gold["reasoning_category"]
        category_counts[category].update({"tp": true_positive, "predicted": len(predicted_classes), "gold": len(gold_classes)})
    micro = prf(counts["tp"], counts["predicted"], counts["gold"])
    macro = {key: sum(value[key] for value in macro_values) / len(macro_values) for key in ("precision", "recall", "f1")}
    by_category: dict[str, Any] = {}
    for category, category_count in sorted(category_counts.items()):
        by_category[category] = {
            "query_count": sum(1 for record in gold_records if record["reasoning_category"] == category),
            **prf(category_count["tp"], category_count["predicted"], category_count["gold"]),
        }
    return {
        "method": method,
        "query_count": len(predictions),
        "micro": micro,
        "macro": macro,
        "exact_entity_set_accuracy": exact / len(predictions),
        "by_reasoning_category": by_category,
    }


def validate_prediction(prediction: dict[str, Any], validator: Draft7Validator) -> None:
    errors = sorted(validator.iter_errors(prediction), key=lambda error: list(error.path))
    if errors:
        raise ValueError(f"TCSP schema validation failed: {errors[0].message} at {list(errors[0].path)}")


def run_phase4a(output_root: Path = DEFAULT_OUTPUT_ROOT) -> dict[str, Any]:
    records = load_development_gold_records()
    parser = DeterministicTCSP()
    schema = json.loads(PREDICTION_SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft7Validator(schema)
    tcsp_predictions: list[dict[str, Any]] = []
    keyword_predictions: list[dict[str, Any]] = []
    for record in records:
        # Deliberately pass only query_text to inference. The reference logical
        # form remains in the evaluator's separate label record.
        parsed = parser.parse(record["query_text"])
        validate_prediction(parsed, validator)
        tcsp_predictions.append(
            {
                "query_id": record["query_id"],
                "split": TARGET_SPLIT,
                "reasoning_category": record["reasoning_category"],
                "query_text": record["query_text"],
                "status": parsed["status"],
                "predicted_classes": sorted({entity["canonical_class"] for entity in parsed["entities"]}),
                "prediction": parsed,
            }
        )
        keyword_predictions.append(
            {
                "query_id": record["query_id"],
                "split": TARGET_SPLIT,
                "reasoning_category": record["reasoning_category"],
                "query_text": record["query_text"],
                "predicted_classes": sorted(keyword_entity_classes(record["query_text"], parser.ontology)),
            }
        )
    output_root.mkdir(parents=True, exist_ok=True)
    jsonl_dump(tcsp_predictions, output_root / "tcsp_predictions_dev.jsonl")
    jsonl_dump(keyword_predictions, output_root / "keyword_predictions_dev.jsonl")
    tcsp_metrics = evaluate_entity_extraction(tcsp_predictions, records, "deterministic_tcsp_entity_extraction")
    keyword_metrics = evaluate_entity_extraction(keyword_predictions, records, "keyword_entity_baseline")
    status_counts = Counter(item["status"] for item in tcsp_predictions)
    failure_examples = [
        {
            "query_id": item["query_id"],
            "query_text": item["query_text"],
            "status": item["status"],
            "predicted_classes": item["predicted_classes"],
            "gold_classes": sorted(gold_entity_classes(next(record for record in records if record["query_id"] == item["query_id"])["logical_form"])),
            "ambiguities": item["prediction"]["ambiguities"],
            "unsupported_concepts": item["prediction"]["unsupported_concepts"],
        }
        for item in tcsp_predictions
        if set(item["predicted_classes"]) != gold_entity_classes(next(record for record in records if record["query_id"] == item["query_id"])["logical_form"])
    ]
    jsonl_dump(failure_examples, output_root / "entity_failure_examples_dev.jsonl")
    summary = {
        "schema_version": "audioquest.phase4a.tcsp_foundation.v1",
        "created_at": now(),
        "status": "DEVELOPMENT_ONLY_TCSP_FOUNDATION_COMPLETE",
        "normative_reference": "docs/RRD.pdf",
        "development_only_policy": {
            "split": TARGET_SPLIT,
            "query_count": len(records),
            "calibration_accessed": False,
            "validation_accessed": False,
            "test_accessed": False,
            "reference_logical_forms_used_as_inference_inputs": False,
            "reference_logical_forms_used_only_for_evaluation": True,
            "audio_or_generation_recipe_used": False,
        },
        "ontology": {
            "path": str(ONTOLOGY_PATH.as_posix()),
            "class_count": len({item["canonical_class"] for item in parser.ontology}),
            "ontology_version": "audioquest.tcsp.ontology.v1",
        },
        "parser": {
            "schema_version": SCHEMA_VERSION,
            "status_counts": dict(status_counts),
            "features": [
                "longest non-overlapping ontology alias matching",
                "multi-word event recognition",
                "original character source spans",
                "typed event variables with shared-class variable reuse",
                "explicit default distinctness",
                "PRESENT, ABSENT, BEFORE, AFTER, OVERLAP and LONGER cues",
                "AFTER canonicalized to reversed BEFORE",
                "explicit ambiguity and unsupported flags",
            ],
        },
        "entity_extraction_evaluation": {
            "tcsp": tcsp_metrics,
            "keyword_baseline": keyword_metrics,
        },
        "failure_examples": failure_examples,
        "artifacts": {
            "tcsp_predictions": str((output_root / "tcsp_predictions_dev.jsonl").as_posix()),
            "keyword_predictions": str((output_root / "keyword_predictions_dev.jsonl").as_posix()),
            "failure_examples": str((output_root / "entity_failure_examples_dev.jsonl").as_posix()),
        },
        "limitations": [
            "This is a deterministic TCSP foundation, not a complete grammar or learned parser.",
            "It does not infer acoustic evidence, timestamps, event existence probabilities, or RRD R07 relevance.",
            "Repeated same-class mentions are conservatively coreferred by canonical class; explicit coreference language remains a future ambiguity case.",
            "Evaluation uses provisional development logical forms as labels only; no held-out split was inspected.",
        ],
    }
    json_dump(summary, output_root / "phase4a_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the development-only Phase 4A TCSP foundation")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    print(json.dumps(run_phase4a(args.output_root), indent=2))


if __name__ == "__main__":
    main()
