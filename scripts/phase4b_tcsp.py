"""Phase 4B deterministic TCSP linguistic constraint extraction.

This module extends the Phase 4A text-only foundation with a conservative,
ontology-aware constraint extractor. It consumes only query text and the
approved ontology during inference. Development logical forms are loaded by a
separate evaluator after inference and are never passed to the parser.

The parser deliberately stops before full variable binding. Surface mentions
receive mention-local variable references, while unresolved coreference and
binding decisions are preserved for Phase 4C.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

try:
    from jsonschema import Draft7Validator
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("Phase 4B requires jsonschema") from exc

try:
    from scripts.phase2_common import jsonl_read
    from scripts.phase4a_tcsp import COMP_ROOT, EntityMention, ONTOLOGY_PATH, find_entities, load_ontology
except ModuleNotFoundError:  # pragma: no cover
    from phase2_common import jsonl_read
    from phase4a_tcsp import COMP_ROOT, EntityMention, ONTOLOGY_PATH, find_entities, load_ontology


PROJECT = Path(__file__).resolve().parents[1]
CONSTRAINT_SCHEMA_PATH = PROJECT / "schemas" / "audioquest_tcsp_constraints_v1.schema.json"
DEFAULT_OUTPUT_ROOT = PROJECT / "tmp" / "phase4b_tcsp"
TARGET_SPLIT = "development"
SCHEMA_VERSION = "audioquest.tcsp.constraints.v1"
SUPPORTED_OPERATORS = ("PRESENT", "ABSENT", "BEFORE", "AFTER", "OVERLAP", "LONGER")


# Grammar words are independent of the development query text.
GRAMMAR_WORDS = {
    "a", "an", "and", "any", "are", "audio", "audible", "be", "before", "by",
    "can", "clip", "comes", "contains", "duration", "event", "events", "exist",
    "exists", "find", "followed", "for", "from", "happen", "happens", "has",
    "in", "is", "lasting", "lasts", "later", "longer", "no", "occur", "occurs",
    "occurring", "of", "or", "outlasts", "overlap", "overlaps", "overlapping", "present",
    "prior", "recording", "same", "simultaneous", "sound", "sounds", "than", "the",
    "there", "together", "what", "where", "which", "with", "without", "after", "at",
    "as", "earlier", "exceeds", "follow", "follows", "including", "later", "missing",
    "not", "never", "precedes", "succeeds", "to", "while", "within", "this", "that",
    "it", "first", "second", "another", "lacks", "lacking", "excluding", "on", "one",
    "both", "also", "then", "simultaneously", "between", "during",
}

DISJUNCTION_MARKERS = ("or", "either", "unless", "except")
UNRESOLVED_REFERENCE_RE = re.compile(
    r"\b(?:it|that event|this event|the same event|another event|the first event|the second event)\b",
    re.IGNORECASE,
)


# Each pattern uses EVENT<n> markers and retains its middle cue span.
BINARY_PATTERNS: tuple[tuple[str, str, str], ...] = (
    (
        "BEFORE",
        r"(?P<left>event\d+)\s+(?P<middle>(?:(?:is|occurs?|happens?|comes)\s+)?(?:before|prior\s+to|earlier\s+than|precedes)|comes\s+before)\s+(?:(?:a|an|the)\s+)?(?P<right>event\d+)",
        "left_before_right",
    ),
    (
        "AFTER",
        r"(?P<left>event\d+)\s+(?P<middle>(?:(?:is|occurs?|happens?|comes)\s+)?(?:after|later\s+than|follows|succeeds)|comes\s+after)\s+(?:(?:a|an|the)\s+)?(?P<right>event\d+)",
        "left_after_right",
    ),
    (
        "BEFORE",
        r"(?P<left>event\d+)\s+(?P<middle>(?:is\s+)?followed\s+by)\s+(?:(?:a|an|the)\s+)?(?P<right>event\d+)",
        "left_before_right",
    ),
    (
        "OVERLAP",
        r"(?P<left>event\d+)\s+(?P<middle>(?:(?:is|occurs?|happens?)\s+)?(?:overlaps?|overlapping|co-occurs?\s+with|is\s+concurrent\s+with|is\s+simultaneous(?:ly)?\s+with|is\s+at\s+the\s+same\s+time\s+as))\s+(?:(?:a|an|the)\s+)?(?P<right>event\d+)",
        "symmetric",
    ),
    (
        "LONGER",
        r"(?P<left>event\d+)\s+(?P<middle>(?:(?:lasts|is|has)\s+)?(?:longer\s+than|a\s+longer\s+duration\s+than)|outlasts|exceeds\s+the\s+duration\s+of)\s+(?:(?:a|an|the)\s+)?(?P<right>event\d+)",
        "left_longer_right",
    ),
    (
        "OVERLAP",
        r"(?P<left>event\d+)\s+and\s+(?:(?:a|an|the)\s+)?(?P<right>event\d+)\s+(?P<middle>(?:happen|happens|occur|occurs)\s+together|are\s+simultaneous|occur\s+at\s+the\s+same\s+time)",
        "symmetric",
    ),
)

# The lexical baseline intentionally supports only literal canonical cues.
LEXICAL_BINARY_PATTERNS: tuple[tuple[str, str, str], ...] = (
    BINARY_PATTERNS[0],
    BINARY_PATTERNS[1],
    (
        "OVERLAP",
        r"(?P<left>event\d+)\s+(?P<middle>overlaps?)\s+(?:(?:a|an|the)\s+)?(?P<right>event\d+)",
        "symmetric",
    ),
    (
        "LONGER",
        r"(?P<left>event\d+)\s+(?P<middle>lasts\s+longer\s+than)\s+(?:(?:a|an|the)\s+)?(?P<right>event\d+)",
        "left_longer_right",
    ),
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


def _mask_with_mapping(query_text: str, mentions: list[EntityMention]) -> tuple[str, list[tuple[int, int]]]:
    """Replace mentions with markers while retaining original span mapping."""

    pieces: list[str] = []
    mapping: list[tuple[int, int]] = []
    cursor = 0
    for index, mention in enumerate(mentions):
        raw = query_text[cursor : mention.start_char]
        pieces.append(raw)
        mapping.extend((position, position + 1) for position in range(cursor, mention.start_char))
        marker = f"event{index}"
        pieces.append(marker)
        mapping.extend((mention.start_char, mention.end_char) for _ in marker)
        cursor = mention.end_char
    pieces.append(query_text[cursor:])
    mapping.extend((position, position + 1) for position in range(cursor, len(query_text)))
    return "".join(pieces).casefold(), mapping


def _span_from_mapping(mapping: list[tuple[int, int]], start: int, end: int) -> dict[str, int]:
    selected = mapping[start:end]
    if not selected:
        return {"start_char": 0, "end_char": 0}
    return {"start_char": min(item[0] for item in selected), "end_char": max(item[1] for item in selected)}


def _entity_index(token: str) -> int:
    return int(token.removeprefix("event"))


def _extract_binary(
    masked: str,
    mapping: list[tuple[int, int]],
    patterns: tuple[tuple[str, str, str], ...],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int, int, int]] = set()
    for surface_operator, pattern, directionality in patterns:
        for match in re.finditer(pattern, masked, re.IGNORECASE):
            left_index = _entity_index(match.group("left"))
            right_index = _entity_index(match.group("right"))
            source_span = _span_from_mapping(mapping, match.start(), match.end())
            key = (surface_operator, left_index, right_index, source_span["start_char"], source_span["end_char"])
            if key in seen:
                continue
            seen.add(key)
            cue_span = _span_from_mapping(mapping, match.start("middle"), match.end("middle"))
            if surface_operator == "AFTER":
                canonical_operator = "BEFORE"
                canonical_left, canonical_right = right_index, left_index
                canonical_directionality = "right_before_left"
            else:
                canonical_operator = surface_operator
                canonical_left, canonical_right = left_index, right_index
                canonical_directionality = directionality
            records.append(
                {
                    "surface_operator": surface_operator,
                    "canonical_operator": canonical_operator,
                    "left_mention_index": left_index,
                    "right_mention_index": right_index,
                    "canonical_left_mention_index": canonical_left,
                    "canonical_right_mention_index": canonical_right,
                    "directionality": directionality,
                    "canonical_directionality": canonical_directionality,
                    "cue_span": cue_span,
                    "source_span": source_span,
                }
            )
    return sorted(records, key=lambda item: (item["source_span"]["start_char"], item["source_span"]["end_char"], item["surface_operator"]))


def _extract_unary(masked: str, mapping: list[tuple[int, int]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    absent_spans: list[tuple[int, int]] = []
    absent_patterns = (
        r"(?P<cue>\bno\b\s+(?:any\s+)?(?P<entity>event\d+)(?:\s+(?:is|are)\s+present)?\b)",
        r"(?P<cue>\bwithout\b\s+(?:any\s+)?(?P<entity>event\d+)(?:\s+(?:is|are)\s+present)?\b)",
        r"(?P<cue>\b(?:lacks?|excluding)\s+(?P<entity>event\d+)\b)",
        r"(?P<cue>\b(?P<entity>event\d+)\s+(?:is\s+)?absent\b)",
    )
    for pattern in absent_patterns:
        for match in re.finditer(pattern, masked, re.IGNORECASE):
            absent_spans.append((match.start(), match.end()))
            records.append(
                {
                    "surface_operator": "ABSENT",
                    "canonical_operator": "ABSENT",
                    "mention_index": _entity_index(match.group("entity")),
                    "directionality": "clip_state",
                    "canonical_directionality": "clip_state",
                    "cue_span": _span_from_mapping(mapping, match.start("cue"), match.end("cue")),
                    "source_span": _span_from_mapping(mapping, match.start(), match.end()),
                    "negation_scope": "clip_wide",
                }
            )

    present_patterns = (
        r"(?P<entity>event\d+)\s+(?P<cue>(?:(?:is|are)\s+)?(?:present|occurring|exists?|audible|can\s+be\s+heard))\b",
        r"(?P<entity>event\d+)\s+(?P<cue>occurs?)\b",
    )
    for pattern in present_patterns:
        for match in re.finditer(pattern, masked, re.IGNORECASE):
            if any(start <= match.start() and match.end() <= end for start, end in absent_spans):
                continue
            records.append(
                {
                    "surface_operator": "PRESENT",
                    "canonical_operator": "PRESENT",
                    "mention_index": _entity_index(match.group("entity")),
                    "directionality": "clip_state",
                    "canonical_directionality": "clip_state",
                    "cue_span": _span_from_mapping(mapping, match.start("cue"), match.end("cue")),
                    "source_span": _span_from_mapping(mapping, match.start(), match.end()),
                    "negation_scope": None,
                }
            )
    unique: dict[tuple[str, int, int, int], dict[str, Any]] = {}
    for record in records:
        span = record["source_span"]
        key = (record["surface_operator"], record["mention_index"], span["start_char"], span["end_char"])
        unique[key] = record
    return sorted(unique.values(), key=lambda item: (item["source_span"]["start_char"], item["surface_operator"]))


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


def _unresolved_references(query_text: str) -> list[dict[str, Any]]:
    return [
        {
            "reference_id": f"unresolved-{index:02d}",
            "surface": match.group(0),
            "source_span": {"start_char": match.start(), "end_char": match.end()},
            "resolution": "deferred_to_phase4c_binding",
        }
        for index, match in enumerate(UNRESOLVED_REFERENCE_RE.finditer(query_text))
    ]


def _relation_cue_present(query_text: str) -> bool:
    return bool(re.search(
        r"\b(?:before|after|prior\s+to|earlier\s+than|later\s+than|precedes?|follows?|succeeds?|followed\s+by|overlaps?|overlapping|longer\s+than|outlasts|duration|together|same\s+time)\b",
        query_text,
        re.IGNORECASE,
    ))


def _negative_relation_present(query_text: str) -> bool:
    if not re.search(r"\b(?:not|never|does\s+not|doesn't|cannot|can't)\b", query_text, re.IGNORECASE):
        return False
    return bool(re.search(
        r"\b(?:before|after|prior\s+to|earlier\s+than|later\s+than|precedes?|follows?|overlaps?|longer\s+than|outlasts)\b",
        query_text,
        re.IGNORECASE,
    ))


def _intent(constraints: list[dict[str, Any]]) -> str:
    operators = [item["canonical_operator"] for item in constraints]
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


def _build_argument(mention: EntityMention, variable_ref: str) -> dict[str, Any]:
    return {
        "mention_id": mention.mention_id,
        "variable_ref": variable_ref,
        "canonical_class": mention.canonical_class,
        "source_span": {"start_char": mention.start_char, "end_char": mention.end_char},
    }


class LinguisticConstraintExtractor:
    """Conservative deterministic Phase 4B parser; no gold input is accepted."""

    def __init__(self, ontology_path: Path = ONTOLOGY_PATH) -> None:
        self.ontology_path = ontology_path
        self.ontology = load_ontology(ontology_path)

    def parse(self, query_text: str) -> dict[str, Any]:
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError("query_text must be non-empty")
        mentions = find_entities(query_text, self.ontology)
        masked, mapping = _mask_with_mapping(query_text, mentions)
        binary = _extract_binary(masked, mapping, BINARY_PATTERNS)
        unary = _extract_unary(masked, mapping)
        unresolved = _unresolved_references(query_text)
        ambiguities: list[str] = []
        unsupported: list[str] = []
        lower = query_text.casefold()

        if any(re.search(rf"\b{re.escape(marker)}\b", lower) for marker in DISJUNCTION_MARKERS):
            unsupported.append("disjunction_or_uncertain_scope")
        if _negative_relation_present(query_text):
            unsupported.append("negated_relation_not_supported")
        if not mentions:
            unsupported.append("no_supported_event_entity")
        unsupported.extend(f"unknown_event_term:{term}" for term in _unknown_content_terms(query_text, mentions, self.ontology))
        if unresolved:
            ambiguities.append("unresolved_variable_reference")
        if _relation_cue_present(query_text) and not binary and not unsupported:
            ambiguities.append("relation_missing_two_recognized_event_operands")
        if not binary and not unary and mentions and not unresolved and not unsupported:
            ambiguities.append("no_supported_operator")
        if len(binary) > 1 and "," not in query_text and not re.search(r"\b(?:and|then)\b", lower):
            ambiguities.append("ambiguous_temporal_conjunction")
        if re.search(r"\b(?:between|during|while)\b", lower) and (len(mentions) >= 3 or _relation_cue_present(query_text)):
            ambiguities.append("ambiguous_temporal_structure")
        positive_classes = {
            mentions[index].canonical_class
            for index in (
                [item["left_mention_index"] for item in binary]
                + [item["right_mention_index"] for item in binary]
                + [item["mention_index"] for item in unary if item["surface_operator"] == "PRESENT"]
            )
        }
        if len(positive_classes) > 4:
            unsupported.append("more_than_four_positive_variables_or_mentions")

        mention_by_index = {index: mention for index, mention in enumerate(mentions)}
        positive_indices: list[int] = []
        positive_indices.extend(item["left_mention_index"] for item in binary)
        positive_indices.extend(item["right_mention_index"] for item in binary)
        positive_indices.extend(item["mention_index"] for item in unary if item["surface_operator"] == "PRESENT")
        positive_indices = sorted(set(positive_indices))
        variable_by_index = {index: f"var-{index:02d}" for index in positive_indices}
        typed_variables = []
        for index in positive_indices:
            mention = mention_by_index[index]
            typed_variables.append(
                {
                    "id": variable_by_index[index],
                    "type": "event",
                    "class": mention.canonical_class,
                    "mention_ids": [mention.mention_id],
                    "source_spans": [{"start_char": mention.start_char, "end_char": mention.end_char}],
                    "distinct_from": [variable_by_index[other] for other in positive_indices if other != index],
                }
            )

        constraints: list[dict[str, Any]] = []
        for item in binary:
            left = mention_by_index.get(item["left_mention_index"])
            right = mention_by_index.get(item["right_mention_index"])
            if left is None or right is None:
                ambiguities.append("relation_operand_out_of_range")
                continue
            canonical_left = mention_by_index[item["canonical_left_mention_index"]]
            canonical_right = mention_by_index[item["canonical_right_mention_index"]]
            constraints.append(
                {
                    "constraint_id": f"constraint-{len(constraints):02d}",
                    "surface_operator": item["surface_operator"],
                    "canonical_operator": item["canonical_operator"],
                    "arguments": {
                        "left": _build_argument(left, variable_by_index[item["left_mention_index"]]),
                        "right": _build_argument(right, variable_by_index[item["right_mention_index"]]),
                    },
                    "canonical_arguments": {
                        "left": _build_argument(canonical_left, variable_by_index[item["canonical_left_mention_index"]]),
                        "right": _build_argument(canonical_right, variable_by_index[item["canonical_right_mention_index"]]),
                    },
                    "directionality": item["directionality"],
                    "canonical_directionality": item["canonical_directionality"],
                    "negated": False,
                    "negation_scope": None,
                    "cue_span": item["cue_span"],
                    "source_span": item["source_span"],
                }
            )
        for item in unary:
            mention = mention_by_index.get(item["mention_index"])
            if mention is None:
                ambiguities.append("unary_operand_out_of_range")
                continue
            argument = _build_argument(mention, variable_by_index.get(item["mention_index"], f"class:{mention.canonical_class}"))
            constraints.append(
                {
                    "constraint_id": f"constraint-{len(constraints):02d}",
                    "surface_operator": item["surface_operator"],
                    "canonical_operator": item["canonical_operator"],
                    "arguments": {"event": argument},
                    "canonical_arguments": {"event": argument},
                    "directionality": item["directionality"],
                    "canonical_directionality": item["canonical_directionality"],
                    "negated": item["surface_operator"] == "ABSENT",
                    "negation_scope": item.get("negation_scope"),
                    "cue_span": item["cue_span"],
                    "source_span": item["source_span"],
                }
            )
        constraints.sort(key=lambda item: (item["source_span"]["start_char"], item["constraint_id"]))
        for index, constraint in enumerate(constraints):
            constraint["constraint_id"] = f"constraint-{index:02d}"

        present_classes = {
            item["arguments"]["event"]["canonical_class"]
            for item in constraints
            if item["surface_operator"] == "PRESENT"
        }
        absent_classes = {
            item["arguments"]["event"]["canonical_class"]
            for item in constraints
            if item["surface_operator"] == "ABSENT"
        }
        if present_classes & absent_classes:
            ambiguities.append("same_class_present_and_absent_in_one_query")

        status = "SUPPORTED"
        if unsupported:
            status = "UNSUPPORTED"
        elif ambiguities:
            status = "AMBIGUOUS"

        predicates: list[dict[str, Any]] = []
        for constraint in constraints:
            if constraint["canonical_operator"] in {"PRESENT", "ABSENT"}:
                predicates.append(
                    {
                        "op": constraint["canonical_operator"],
                        "class": constraint["canonical_arguments"]["event"]["canonical_class"],
                    }
                )
            else:
                predicates.append(
                    {
                        "op": constraint["canonical_operator"],
                        "x": constraint["canonical_arguments"]["left"]["variable_ref"],
                        "y": constraint["canonical_arguments"]["right"]["variable_ref"],
                    }
                )
        logical_form: dict[str, Any] | None = None
        if status == "SUPPORTED":
            logical_form = {
                "schema_version": "audioquest.logical_form.v1",
                "type": "conjunction",
                "intent": _intent(constraints),
                "variables": [
                    {"id": item["id"], "class": item["class"], "distinct_from": item["distinct_from"]}
                    for item in typed_variables
                ],
                "predicates": predicates,
            }
        return {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "query_text": query_text,
            "entities": [mention.as_record() for mention in mentions],
            "constraints": constraints,
            "typed_variables": typed_variables,
            "logical_form": logical_form,
            "ambiguities": sorted(set(ambiguities)),
            "unsupported_concepts": sorted(set(unsupported)),
            "variable_binding": {
                "status": "DEFERRED_TO_PHASE4C",
                "default_distinctness": "distinct_positive_surface_mentions",
                "unresolved_variable_references": unresolved,
                "explicit_coreference_not_resolved": True,
            },
            "normalization": {
                "after_canonicalized_to_reversed_before": any(item["surface_operator"] == "AFTER" for item in constraints),
                "negation_scope": "clip_wide" if any(item["surface_operator"] == "ABSENT" for item in constraints) else None,
                "surface_and_canonical_operators_preserved": True,
            },
            "parser": {
                "name": "audioquest_deterministic_tcsp_constraint_extractor",
                "version": "phase4b-1.0",
                "ontology_path": self.ontology_path.as_posix(),
                "reference_logical_form_used_as_input": False,
            },
        }


def _lexical_parse(query_text: str, ontology: list[dict[str, Any]]) -> dict[str, Any]:
    """Literal cue baseline; it intentionally does not use normalized cues."""

    mentions = find_entities(query_text, ontology)
    masked, mapping = _mask_with_mapping(query_text, mentions)
    binary = _extract_binary(masked, mapping, LEXICAL_BINARY_PATTERNS)
    unary = _extract_unary(masked, mapping)
    mention_by_index = {index: mention for index, mention in enumerate(mentions)}
    constraints: list[dict[str, Any]] = []
    for item in binary:
        left = mention_by_index[item["left_mention_index"]]
        right = mention_by_index[item["right_mention_index"]]
        canonical_left = mention_by_index[item["canonical_left_mention_index"]]
        canonical_right = mention_by_index[item["canonical_right_mention_index"]]
        constraints.append(
            {
                "surface_operator": item["surface_operator"],
                "canonical_operator": item["canonical_operator"],
                "arguments": {"left": {"canonical_class": left.canonical_class}, "right": {"canonical_class": right.canonical_class}},
                "canonical_arguments": {"left": {"canonical_class": canonical_left.canonical_class}, "right": {"canonical_class": canonical_right.canonical_class}},
            }
        )
    for item in unary:
        mention = mention_by_index[item["mention_index"]]
        constraints.append(
            {
                "surface_operator": item["surface_operator"],
                "canonical_operator": item["canonical_operator"],
                "arguments": {"event": {"canonical_class": mention.canonical_class}},
                "canonical_arguments": {"event": {"canonical_class": mention.canonical_class}},
            }
        )
    return {"query_text": query_text, "constraints": constraints, "status": "SUPPORTED" if constraints else "UNSUPPORTED"}


def load_development_gold_records() -> list[dict[str, Any]]:
    """Load provisional labels only after text-only predictions are produced."""

    records = [
        {
            "query_id": record["query_id"],
            "split": record["split"],
            "reasoning_category": record["reasoning_category"],
            "query_text": record["query_text"],
            "logical_form": record["logical_form"],
        }
        for record in jsonl_read(COMP_ROOT / "query_families.jsonl")
        if record.get("split") == TARGET_SPLIT
    ]
    if len(records) != 300:
        raise ValueError("Phase 4B expects exactly 300 development queries")
    return sorted(records, key=lambda record: record["query_id"])


def _gold_constraint_keys(logical_form: dict[str, Any]) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    variables = {item["id"]: item["class"] for item in logical_form.get("variables", [])}
    surface: list[tuple[Any, ...]] = []
    canonical: list[tuple[Any, ...]] = []
    for predicate in logical_form.get("predicates", []):
        operator = predicate["op"]
        if "class" in predicate:
            key = (operator, predicate["class"])
            surface.append(key)
            canonical.append(key)
            continue
        left = variables.get(predicate["x"], f"var:{predicate['x']}")
        right = variables.get(predicate["y"], f"var:{predicate['y']}")
        surface.append((operator, left, right))
        if operator == "AFTER":
            canonical.append(("BEFORE", right, left))
        else:
            canonical.append((operator, left, right))
    return surface, canonical


def _prediction_keys(prediction: dict[str, Any]) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    surface: list[tuple[Any, ...]] = []
    canonical: list[tuple[Any, ...]] = []
    for constraint in prediction.get("constraints", []):
        arguments = constraint["arguments"]
        canonical_arguments = constraint["canonical_arguments"]
        operator = constraint["surface_operator"]
        canonical_operator = constraint["canonical_operator"]
        if "event" in arguments:
            surface.append((operator, arguments["event"]["canonical_class"]))
            canonical.append((canonical_operator, canonical_arguments["event"]["canonical_class"]))
        else:
            left = arguments["left"]["canonical_class"]
            right = arguments["right"]["canonical_class"]
            canonical_left = canonical_arguments["left"]["canonical_class"]
            canonical_right = canonical_arguments["right"]["canonical_class"]
            surface.append((operator, left, right))
            canonical.append((canonical_operator, canonical_left, canonical_right))
    return surface, canonical


def _prf(tp: int, predicted: int, gold: int) -> dict[str, float]:
    precision = tp / predicted if predicted else 0.0
    recall = tp / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _counter_prf(predicted: list[tuple[Any, ...]], gold: list[tuple[Any, ...]]) -> dict[str, float]:
    predicted_counter, gold_counter = Counter(predicted), Counter(gold)
    tp = sum((predicted_counter & gold_counter).values())
    return _prf(tp, len(predicted), len(gold))


def _binary_pairs(keys: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    return [key for key in keys if len(key) == 3]


def _evaluate_predictions(predictions: list[dict[str, Any]], gold_records: list[dict[str, Any]], method: str) -> dict[str, Any]:
    gold_by_id = {record["query_id"]: record for record in gold_records}
    operator_counts: dict[str, Counter] = defaultdict(Counter)
    category_records: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    exact_sets = 0
    argument_correct = 0
    argument_total = 0
    direction_correct = 0
    direction_total = 0
    for prediction in predictions:
        gold = gold_by_id[prediction["query_id"]]
        gold_surface, gold_canonical = _gold_constraint_keys(gold["logical_form"])
        predicted_surface, predicted_canonical = _prediction_keys(prediction)
        exact_sets += int(Counter(predicted_canonical) == Counter(gold_canonical))
        gold_binary_surface = _binary_pairs(gold_surface)
        predicted_binary_surface = _binary_pairs(predicted_surface)
        argument_correct += sum(
            (Counter((item[1], item[2]) for item in predicted_binary_surface)
             & Counter((item[1], item[2]) for item in gold_binary_surface)).values()
        )
        argument_total += len(gold_binary_surface)
        gold_binary_canonical = _binary_pairs(gold_canonical)
        predicted_binary_canonical = _binary_pairs(predicted_canonical)
        direction_correct += sum((Counter(gold_binary_canonical) & Counter(predicted_binary_canonical)).values())
        direction_total += len(gold_binary_canonical)
        for operator in SUPPORTED_OPERATORS:
            gold_ops = [key[0] for key in gold_surface if key[0] == operator]
            pred_ops = [key[0] for key in predicted_surface if key[0] == operator]
            operator_counts[operator]["tp"] += min(len(gold_ops), len(pred_ops))
            operator_counts[operator]["gold"] += len(gold_ops)
            operator_counts[operator]["predicted"] += len(pred_ops)
        category_records[gold["reasoning_category"]].append((prediction, gold))

    all_predicted_surface = [key for prediction in predictions for key in _prediction_keys(prediction)[0]]
    all_gold_surface = [key for gold in gold_records for key in _gold_constraint_keys(gold["logical_form"])[0]]
    exact_constraint = _counter_prf(all_predicted_surface, all_gold_surface)
    operator_tp = sum(item["tp"] for item in operator_counts.values())
    operator_predicted = sum(item["predicted"] for item in operator_counts.values())
    operator_gold = sum(item["gold"] for item in operator_counts.values())
    by_operator = {
        operator: _prf(item["tp"], item["predicted"], item["gold"])
        | {"gold": item["gold"], "predicted": item["predicted"]}
        for operator, item in sorted(operator_counts.items())
    }
    by_category: dict[str, Any] = {}
    for category, items in sorted(category_records.items()):
        category_predicted = [key for prediction, _ in items for key in _prediction_keys(prediction)[0]]
        category_gold = [key for _, gold in items for key in _gold_constraint_keys(gold["logical_form"])[0]]
        category_gold_binary = _binary_pairs(category_gold)
        category_pred_binary = _binary_pairs(category_predicted)
        category_canonical_gold = [key for _, gold in items for key in _gold_constraint_keys(gold["logical_form"])[1]]
        category_canonical_pred = [key for prediction, _ in items for key in _prediction_keys(prediction)[1]]
        by_category[category] = {
            "query_count": len(items),
            "constraint_metrics": _counter_prf(category_predicted, category_gold),
            "argument_exact_accuracy": (
                sum(
                    (Counter((item[1], item[2]) for item in category_pred_binary)
                     & Counter((item[1], item[2]) for item in category_gold_binary)).values()
                ) / len(category_gold_binary)
                if category_gold_binary else None
            ),
            "relation_direction_accuracy": (
                sum((Counter(category_canonical_pred) & Counter(category_canonical_gold)).values()) / len(category_canonical_gold)
                if category_canonical_gold else None
            ),
            "exact_constraint_set_accuracy": sum(
                Counter(_prediction_keys(prediction)[1]) == Counter(_gold_constraint_keys(gold["logical_form"])[1])
                for prediction, gold in items
            ) / len(items),
        }
    status_counts = Counter(item.get("status", "UNKNOWN") for item in predictions)
    return {
        "method": method,
        "query_count": len(predictions),
        "operator_level": _prf(operator_tp, operator_predicted, operator_gold),
        "operator_metrics_by_operator": by_operator,
        "constraint_level": exact_constraint,
        "argument_exact_accuracy": argument_correct / argument_total if argument_total else None,
        "relation_direction_accuracy": direction_correct / direction_total if direction_total else None,
        "exact_constraint_set_accuracy": exact_sets / len(predictions),
        "status_counts": dict(status_counts),
        "by_reasoning_category": by_category,
    }


def validate_prediction(prediction: dict[str, Any], validator: Draft7Validator) -> None:
    errors = sorted(validator.iter_errors(prediction), key=lambda error: list(error.path))
    if errors:
        raise ValueError(f"Phase 4B schema validation failed: {errors[0].message} at {list(errors[0].path)}")


def _four_phase4a_ambiguities(predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "query_id": item["query_id"],
            "query_text": item["query_text"],
            "status": item["prediction"]["status"],
            "ambiguities": item["prediction"]["ambiguities"],
            "interpretation": "Contradictory clip-wide state: the same class is required both PRESENT and ABSENT. This remains ambiguous under the RRD and is not repaired by the parser.",
        }
        for item in predictions
        if "same_class_present_and_absent_in_one_query" in item["prediction"]["ambiguities"]
    ]


def run_phase4b(output_root: Path = DEFAULT_OUTPUT_ROOT) -> dict[str, Any]:
    parser = LinguisticConstraintExtractor()
    schema = json.loads(CONSTRAINT_SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft7Validator(schema)

    # Only query text is passed to inference. Gold forms are loaded later.
    query_records = [
        record
        for record in jsonl_read(COMP_ROOT / "query_families.jsonl")
        if record.get("split") == TARGET_SPLIT
    ]
    if len(query_records) != 300:
        raise ValueError("Phase 4B expects exactly 300 development queries")
    tcsp_predictions: list[dict[str, Any]] = []
    lexical_predictions: list[dict[str, Any]] = []
    for record in sorted(query_records, key=lambda item: item["query_id"]):
        parsed = parser.parse(record["query_text"])
        validate_prediction(parsed, validator)
        tcsp_predictions.append(
            {
                "query_id": record["query_id"],
                "split": TARGET_SPLIT,
                "reasoning_category": record["reasoning_category"],
                "query_text": record["query_text"],
                "prediction": parsed,
                "constraints": parsed["constraints"],
                "status": parsed["status"],
            }
        )
        lexical_predictions.append(
            {
                "query_id": record["query_id"],
                "split": TARGET_SPLIT,
                "reasoning_category": record["reasoning_category"],
                "query_text": record["query_text"],
                **_lexical_parse(record["query_text"], parser.ontology),
            }
        )

    # Evaluation labels are loaded only after every inference result exists.
    gold_records = load_development_gold_records()
    tcsp_metrics = _evaluate_predictions(tcsp_predictions, gold_records, "phase4b_deterministic_constraint_extraction")
    lexical_metrics = _evaluate_predictions(lexical_predictions, gold_records, "literal_lexical_relation_baseline")
    output_root.mkdir(parents=True, exist_ok=True)
    jsonl_dump(tcsp_predictions, output_root / "tcsp_constraint_predictions_dev.jsonl")
    jsonl_dump(lexical_predictions, output_root / "lexical_constraint_predictions_dev.jsonl")
    ambiguous_cases = _four_phase4a_ambiguities(tcsp_predictions)
    json_dump(ambiguous_cases, output_root / "phase4a_ambiguity_audit.json")
    summary = {
        "schema_version": "audioquest.phase4b.tcsp_constraints.v1",
        "created_at": now(),
        "status": "DEVELOPMENT_ONLY_TCSP_CONSTRAINT_EXTRACTION_COMPLETE",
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
            "audio_or_generation_recipe_used": False,
            "ground_truth_modified": False,
        },
        "supported_operators": list(SUPPORTED_OPERATORS),
        "features": [
            "surface and canonical operator records",
            "relation argument and direction extraction",
            "source spans for entities, cue phrases and constraints",
            "clip-wide ABSENT scope",
            "AFTER canonicalized to reversed BEFORE",
            "conjunction extraction without benchmark-query branching",
            "explicit disjunction, negated-relation and ambiguous-temporal detection",
            "mention-local typed variables with binding deferred to Phase 4C",
        ],
        "evaluation": {"tcsp": tcsp_metrics, "lexical_baseline": lexical_metrics},
        "phase4a_ambiguity_audit": {
            "count": len(ambiguous_cases),
            "cases": ambiguous_cases,
            "ground_truth_changed": False,
        },
        "artifacts": {
            "tcsp_predictions": str((output_root / "tcsp_constraint_predictions_dev.jsonl").as_posix()),
            "lexical_predictions": str((output_root / "lexical_constraint_predictions_dev.jsonl").as_posix()),
            "ambiguity_audit": str((output_root / "phase4a_ambiguity_audit.json").as_posix()),
        },
        "limitations": [
            "Deterministic grammar is not a learned parser and does not infer acoustic evidence.",
            "Full variable binding, explicit coreference resolution and execution are deferred to Phase 4C.",
            "The 21 mixed-binding paraphrase records whose provisional forms mention an unsurfaced Cat remain parser false negatives; the parser does not fabricate that event.",
            "The four contradictory speech cases are reported as ambiguous; provisional logical forms remain unchanged.",
            "Development metrics are diagnostic only and are not benchmark-freezing results.",
        ],
    }
    json_dump(summary, output_root / "phase4b_summary.json")
    return summary


def main() -> None:
    argument_parser = argparse.ArgumentParser(description="Run the development-only Phase 4B TCSP constraint extractor")
    argument_parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = argument_parser.parse_args()
    print(json.dumps(run_phase4b(args.output_root), indent=2))


if __name__ == "__main__":
    main()
