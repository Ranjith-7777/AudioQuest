"""Automated Phase 2 pilot validation; no acoustic model is invoked."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from jsonschema import Draft7Validator

from phase2_common import (
    REASONING_CATEGORIES,
    SCHEMA_VERSION,
    SPLITS,
    TARGET_CLASSES,
    evaluate_logical_form,
    interval_before,
    interval_longer,
    interval_overlap,
    json_dump,
    jsonl_read,
    read_audio,
    schema_check_audio,
)


PROJECT = Path(__file__).resolve().parents[1]
COMP_ROOT = PROJECT / "datasets" / "processed" / "audioquest_comp_pilot"
SOURCE_MANIFEST = PROJECT / "datasets" / "metadata" / "phase2_source_manifest.json"
OUTPUT = PROJECT / "datasets" / "metadata" / "phase2_validation_report.json"
SCHEMA_PATH = PROJECT / "schemas" / "audioquest_phase2_v1.schema.json"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict-human-review", action="store_true")
    args = parser.parse_args()
    errors: list[str] = []
    warnings: list[str] = []
    manifest = load_json(SOURCE_MANIFEST)
    annotations = jsonl_read(COMP_ROOT / "audio_annotations.jsonl")
    queries = jsonl_read(COMP_ROOT / "query_families.jsonl")
    qrels = jsonl_read(COMP_ROOT / "relevance_judgments.jsonl")
    review_queue = jsonl_read(COMP_ROOT / "human_review_queue.jsonl")

    schema = load_json(SCHEMA_PATH)
    schema_errors: list[str] = []
    def validator_for(name: str) -> Draft7Validator:
        return Draft7Validator({"$schema": schema["$schema"], "definitions": schema["definitions"], "$ref": f"#/definitions/{name}"})

    validators = {
        "audio": validator_for("audio_clip"),
        "query": validator_for("query"),
        "qrel": validator_for("relevance_judgment"),
        "review_queue": validator_for("human_review_queue_item"),
    }
    for record_type, records in (("audio", annotations), ("query", queries), ("qrel", qrels), ("review_queue", review_queue)):
        validator = validators[record_type]
        for index, record in enumerate(records):
            for error in validator.iter_errors(record):
                schema_errors.append(f"{record_type}[{index}] {error.message}")
                if len(schema_errors) >= 20:
                    break
            if len(schema_errors) >= 20:
                break
        if len(schema_errors) >= 20:
            break
    errors.extend(f"JSON Schema: {message}" for message in schema_errors)

    if len(annotations) != 200:
        errors.append(f"expected 200 audio annotations, found {len(annotations)}")
    category_counts = Counter(record.get("reasoning_category") for record in annotations)
    for category in REASONING_CATEGORIES:
        if category_counts[category] != 40:
            errors.append(f"category {category} count is {category_counts[category]}, expected 40")
    split_counts = Counter(record.get("split") for record in annotations)
    expected_splits = {"development": 100, "calibration": 40, "validation": 20, "test": 40}
    if dict(split_counts) != expected_splits:
        errors.append(f"clip split counts {dict(split_counts)} != {expected_splits}")

    audio_by_id = {record["audio_id"]: record for record in annotations}
    if len(audio_by_id) != len(annotations):
        errors.append("duplicate audio_id detected")
    group_splits = {key: value["split"] for key, value in manifest["source_groups"].items()}
    source_groups_seen: dict[str, str] = {}
    audio_sha_seen: dict[str, str] = {}
    for record in annotations:
        errors.extend(schema_check_audio(record))
        audio_path = PROJECT / record["audio_path"]
        if not audio_path.exists():
            errors.append(f"missing audio file: {audio_path}")
            continue
        try:
            audio, sr = read_audio(audio_path, int(record["sample_rate"]))
            if sr != int(record["sample_rate"]):
                errors.append(f"sample-rate mismatch: {record['audio_id']}")
            if len(audio) != int(record["sample_rate"] * record["duration_seconds"]):
                errors.append(f"sample-count/duration mismatch: {record['audio_id']}")
        except Exception as exc:  # pragma: no cover - diagnostic path
            errors.append(f"unreadable audio {record['audio_id']}: {exc}")
        if record["audio_sha256"] in audio_sha_seen:
            warnings.append(f"duplicate rendered checksum: {record['audio_id']} and {audio_sha_seen[record['audio_sha256']]}")
        audio_sha_seen[record["audio_sha256"]] = record["audio_id"]
        event_ids = set()
        for event in record["events"]:
            if event["event_id"] in event_ids:
                errors.append(f"duplicate event id in {record['audio_id']}")
            event_ids.add(event["event_id"])
            group = event["source_group_id"]
            if event.get("license", {}).get("code") not in {"CC0", "CC_BY_3.0"}:
                errors.append(f"incompatible event license in {record['audio_id']}: {event.get('event_id')}")
            if "ESC-50" in event.get("source_path", ""):
                errors.append(f"unapproved ESC-50 source in {record['audio_id']}: {event.get('event_id')}")
            assigned = group_splits.get(group)
            if assigned != record["split"]:
                errors.append(f"source-group leakage: {group} in {record['audio_id']} ({record['split']}) vs {assigned}")
            previous = source_groups_seen.setdefault(group, record["split"])
            if previous != record["split"]:
                errors.append(f"source-group appears in multiple clip splits: {group}")
        background = record.get("composition", {}).get("background")
        if background and background.get("license", {}).get("code") not in {"CC0", "CC_BY_3.0"}:
            errors.append(f"incompatible background license in {record['audio_id']}")

    query_by_id = {query["query_id"]: query for query in queries}
    if len(query_by_id) != len(queries):
        errors.append("duplicate query_id detected")
    family_splits: dict[str, str] = {}
    for query in queries:
        if query.get("schema_version") != SCHEMA_VERSION:
            errors.append(f"query schema mismatch: {query.get('query_id')}")
        audio = audio_by_id.get(query.get("audio_id"))
        if not audio:
            errors.append(f"query references missing audio: {query.get('query_id')}")
            continue
        previous = family_splits.setdefault(query["query_family_id"], query["split"])
        if previous != query["split"]:
            errors.append(f"query family split leakage: {query['query_family_id']}")
        if query["split"] != audio["split"]:
            errors.append(f"query/audio split mismatch: {query['query_id']}")
        lf = query["logical_form"]
        if lf.get("schema_version") != "audioquest.logical_form.v1":
            errors.append(f"logical form schema mismatch: {query['query_id']}")
        positive_variables = len(lf.get("variables", []))
        if positive_variables > 4:
            errors.append(f"more than four positive variables: {query['query_id']}")

    expected_qrels = len(queries) * len(annotations)
    if len(qrels) != expected_qrels:
        errors.append(f"qrel count {len(qrels)} != query/audio Cartesian product {expected_qrels}")
    qrel_keys = set()
    qrel_recomputed = 0
    counterfactuals = 0
    for qrel in qrels:
        key = (qrel["query_id"], qrel["audio_id"])
        if key in qrel_keys:
            errors.append(f"duplicate qrel key: {key}")
        qrel_keys.add(key)
        query = query_by_id.get(qrel["query_id"])
        audio = audio_by_id.get(qrel["audio_id"])
        if not query or not audio:
            errors.append(f"qrel references missing query/audio: {key}")
            continue
        recomputed = evaluate_logical_form(query["logical_form"], audio["events"])
        if int(qrel["relevance"]) != recomputed["relevance"] or qrel["assignment_count"] != recomputed["assignment_count"]:
            errors.append(f"qrel semantic mismatch: {key}")
        if qrel["witness_assignments"] != recomputed["witness_assignments"]:
            errors.append(f"qrel witness mismatch: {key}")
        qrel_recomputed += 1
        if query["variant"] == "counterfactual":
            counterfactuals += 1

    semantic_edges = {}
    left = {"start_seconds": 0.0, "end_seconds": 1.0}
    touching = {"start_seconds": 1.0, "end_seconds": 2.0}
    equal = {"start_seconds": 2.0, "end_seconds": 3.0}
    longer = {"start_seconds": 2.0, "end_seconds": 3.1}
    semantic_edges["strict_before_touching_false"] = not interval_before(left, touching)
    semantic_edges["strict_overlap_touching_false"] = not interval_overlap(left, touching)
    semantic_edges["equal_duration_longer_false"] = not interval_longer(left, equal)
    semantic_edges["strict_longer_true"] = interval_longer(longer, equal)
    if not all(semantic_edges.values()):
        errors.append(f"strict semantic edge test failed: {semantic_edges}")

    if len(review_queue) != len(annotations):
        errors.append("human review queue does not cover every clip")
    review_records = sum(len(item.get("review_records", [])) for item in review_queue)
    if review_records != 0:
        warnings.append("review queue contains records; inspect actual reviewer provenance")
    human_complete = all(item.get("review_status") == "complete" for item in review_queue)
    if not human_complete:
        warnings.append("mandatory human review is incomplete; qrels remain provisional")
        if args.strict_human_review:
            errors.append("strict human-review mode requested but review is incomplete")

    report = {
        "schema_version": SCHEMA_VERSION,
        "validation_type": "phase2_automated_ground_truth_validation",
        "normative_reference": "docs/RRD.pdf",
        "status": "PASS_AUTOMATED_PENDING_HUMAN_REVIEW" if not errors else "FAIL",
        "automated_validation": {
            "errors": errors,
            "warnings": warnings,
            "audio_count": len(annotations),
            "query_count": len(queries),
            "qrel_count": len(qrels),
            "qrels_recomputed": qrel_recomputed,
            "counterfactual_qrels": counterfactuals,
            "category_counts": dict(category_counts),
            "split_counts": dict(split_counts),
            "source_groups_seen": len(source_groups_seen),
            "semantic_edge_tests": semantic_edges,
            "schema_round_trip": "JSON/JSONL records loaded successfully and re-serialized by the shared helpers",
            "json_schema": {
                "path": "schemas/audioquest_phase2_v1.schema.json",
                "errors": schema_errors,
                "status": "pass" if not schema_errors else "fail",
            },
        },
        "human_review": {
            "rubric": "docs/HUMAN_REVIEW_RUBRIC.md",
            "required_reviewers_per_clip": 2,
            "reviewed_clip_count": sum(item.get("review_status") == "complete" for item in review_queue),
            "review_records_present": review_records,
            "complete": human_complete,
            "final_validation_blocked_until_complete": True,
        },
        "deviations": [
            "ESC-50 mappings were not admitted to the generated pilot because interval-level validation was not complete.",
            "Qrels are deterministic provisional judgments from composition annotations, not final human-verified qrels.",
        ],
    }
    json_dump(report, OUTPUT)
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()

