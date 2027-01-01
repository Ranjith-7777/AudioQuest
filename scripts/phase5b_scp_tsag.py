"""Phase 5B SC-P-TSAG probabilistic temporal relation modelling.

The implementation follows the RRD v1.0 R07 semantics. A world is sampled
once per Monte Carlo draw and every predicate and assignment in that world uses
the same event instances, preserving dependence from shared variables. The
frame_mn10 development graphs are accepted as the primary detector source, but
their uncalibrated scores are never converted into probabilities: production
probabilistic execution abstains and exposes the missing calibration. Synthetic
diagnostics may provide explicit distributions and paired boundary residuals.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    from jsonschema import Draft7Validator
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("Phase 5B requires jsonschema") from exc

try:
    from scripts.phase2_common import jsonl_read, logical_form_with_aliases
    from scripts.phase3a_clap_baseline import PROJECT, load_development_inputs
    from scripts.phase4c_tcsp import parse_query
    from scripts.phase5a_acoustic_graph import build_oracle_graph, load_development_annotations
except ModuleNotFoundError:  # pragma: no cover
    from phase2_common import jsonl_read, logical_form_with_aliases
    from phase3a_clap_baseline import PROJECT, load_development_inputs
    from phase4c_tcsp import parse_query
    from phase5a_acoustic_graph import build_oracle_graph, load_development_annotations


SCHEMA_VERSION = "audioquest.scp_tsag.v1"
SEMANTICS_VERSION = "RRD-v1.0-R07"
WORLD_SCHEMA_VERSION = "audioquest.probabilistic_world.v1"
PROJECT_ROOT = PROJECT
GRAPH_SCHEMA_PATH = PROJECT / "schemas" / "audioquest_scp_tsag_v1.schema.json"
EXAMPLES_PATH = PROJECT / "examples" / "phase5b_scp_tsag_examples.json"
PRIMARY_GRAPH_PATH = PROJECT / "tmp" / "phase5a_r2_frame_mn10" / "frame_mn10_graphs_score_0.20.jsonl"
OUTPUT_ROOT = PROJECT / "tmp" / "phase5b_scp_tsag"
DEFAULT_M = 512
M_SWEEP = (128, 512, 1024)
MAX_POSITIVE_VARIABLES = 4
OPERATORS = {"PRESENT", "ABSENT", "BEFORE", "AFTER", "OVERLAP", "LONGER"}


class CalibrationUnavailable(RuntimeError):
    """Raised when probabilistic execution would require invented calibration."""


class InvalidWorld(RuntimeError):
    """Raised when a sampled boundary violates the RRD interval contract."""


def json_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def jsonl_dump(records: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _finite_interval(event: dict[str, Any], duration_seconds: float | None = None) -> tuple[float, float]:
    start = float(event["start_seconds"])
    end = float(event["end_seconds"])
    if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
        raise InvalidWorld(f"Invalid interval for {event.get('event_id')}: {start}, {end}")
    if duration_seconds is not None and end > duration_seconds:
        raise InvalidWorld(f"Interval exceeds clip duration for {event.get('event_id')}")
    return start, end


def relation_truth(operator: str, left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Evaluate the exact strict RRD relation semantics."""
    if operator not in {"BEFORE", "AFTER", "OVERLAP", "LONGER"}:
        raise ValueError(f"Unsupported relation operator: {operator}")
    left_start, left_end = _finite_interval(left)
    right_start, right_end = _finite_interval(right)
    if operator == "BEFORE":
        return left_end < right_start
    if operator == "AFTER":
        return right_end < left_start
    if operator == "OVERLAP":
        return max(left_start, right_start) < min(left_end, right_end)
    return (left_end - left_start) > (right_end - right_start)


def distinct_pairs(logical_form: dict[str, Any]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for variable in logical_form.get("variables", []):
        left = variable["id"]
        for right in variable.get("distinct_from", []):
            pairs.add(tuple(sorted((left, right))))
    return pairs


def _world_events(world: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {event["event_id"]: event for event in world.get("events", [])}


def _evaluate_world(query: dict[str, Any], world: dict[str, Any]) -> dict[str, Any]:
    """Return existential truth and all witnesses for one shared world."""
    events_by_id = _world_events(world)
    class_presence = world.get("class_presence", {})
    unknown_presence = False
    for predicate in query.get("predicates", []):
        operator = predicate.get("op")
        if operator not in OPERATORS:
            return {"truth": False, "unknown_presence": False, "witnesses": [], "reason": f"unsupported_operator:{operator}"}
        if operator in {"PRESENT", "ABSENT"}:
            state = class_presence.get(predicate.get("class"))
            if state is None and world.get("presence_complete"):
                state = False
            if state is None:
                unknown_presence = True
            elif operator == "PRESENT" and not state:
                return {"truth": False, "unknown_presence": unknown_presence, "witnesses": []}
            elif operator == "ABSENT" and state:
                return {"truth": False, "unknown_presence": unknown_presence, "witnesses": []}

    variables = query.get("variables", [])
    if len(variables) > MAX_POSITIVE_VARIABLES:
        return {"truth": False, "unknown_presence": unknown_presence, "witnesses": [], "reason": "more_than_four_positive_variables"}
    domains: list[list[dict[str, Any]]] = []
    for variable in variables:
        domains.append([event for event in events_by_id.values() if event.get("event_class") == variable.get("class")])
    if any(not domain for domain in domains):
        return {"truth": False, "unknown_presence": unknown_presence, "witnesses": []}
    if not variables:
        return {"truth": not unknown_presence, "unknown_presence": unknown_presence, "witnesses": [{}] if not unknown_presence else []}
    pairs = distinct_pairs(query)
    witnesses: list[dict[str, str]] = []
    for values in itertools.product(*domains):
        assignment = {variable["id"]: event["event_id"] for variable, event in zip(variables, values)}
        if any(assignment[left] == assignment[right] for left, right in pairs):
            continue
        valid = True
        for predicate in query.get("predicates", []):
            operator = predicate.get("op")
            if operator in {"PRESENT", "ABSENT"}:
                continue
            left = events_by_id[assignment[predicate["x"]]]
            right = events_by_id[assignment[predicate["y"]]]
            if not relation_truth(operator, left, right):
                valid = False
                break
        if valid:
            witnesses.append(assignment)
    return {"truth": bool(witnesses) and not unknown_presence, "unknown_presence": unknown_presence, "witnesses": witnesses}


def _class_state_from_events(events: list[dict[str, Any]], known_complete: bool) -> dict[str, bool | None]:
    classes = {event.get("event_class") for event in events}
    if known_complete:
        # The caller can query arbitrary ontology classes. Missing classes are
        # explicitly false only for an oracle/complete graph.
        return defaultdict(lambda: False, {class_name: True for class_name in classes})  # type: ignore[return-value]
    return {class_name: True for class_name in classes}


def hard_world_from_events(events: list[dict[str, Any]], *, known_complete: bool) -> dict[str, Any]:
    normalized = []
    for event in events:
        start, end = _finite_interval(event)
        normalized.append({"event_id": event["event_id"], "event_class": event["event_class"], "start_seconds": start, "end_seconds": end})
    return {
        "schema_version": WORLD_SCHEMA_VERSION,
        "events": normalized,
        "class_presence": _class_state_from_events(normalized, known_complete),
        "presence_complete": bool(known_complete),
        "calibration_status": "oracle_diagnostic" if known_complete else "uncalibrated_abstention",
    }


def probabilistic_graph_from_acoustic_graph(graph: dict[str, Any]) -> dict[str, Any]:
    """Adapt a v1 acoustic graph without inventing probabilities."""
    nodes = []
    for node in graph.get("nodes", []):
        nodes.append({
            "event_id": node["event_id"],
            "event_class": node["event_class"],
            "point_start_seconds": float(node["start_seconds"]),
            "point_end_seconds": float(node["end_seconds"]),
            "existence": {"probability": None, "calibrated": False, "raw_score": node.get("raw_score"), "status": "uncalibrated_detector_score"},
            "identity": {"distribution": [{"class": node["event_class"], "probability": 1.0}], "calibrated": False, "status": "mapped_heuristically"},
            "boundary": {"calibrated": False, "paired_residuals": None, "distribution_id": None, "status": "window_limited_uncalibrated"},
        })
    return {
        "schema_version": "audioquest.probabilistic_acoustic_graph.v1",
        "audio_id": graph["audio_id"],
        "duration_seconds": float(graph["duration_seconds"]),
        "nodes": nodes,
        "presence_state": {
            "status": "deferred_D01",
            "residual_presence_probability_by_class": None,
            "detector_failure_is_not_absence": True,
        },
        "provenance": {
            "detector_source": "frame_mn10",
            "reference_annotations_used_as_inference_input": False,
            "calibration_status": "uncalibrated_abstention",
            "notes": "Raw frame_mn10 scores remain uncalibrated; no Bernoulli or boundary distribution is inferred.",
        },
    }


def _distribution_choice(distribution: list[dict[str, Any]], rng: np.random.Generator) -> str:
    if not distribution:
        raise InvalidWorld("empty identity distribution")
    values = [str(item["class"]) for item in distribution]
    weights = np.asarray([float(item["probability"]) for item in distribution], dtype=float)
    if np.any(weights < 0) or not np.isclose(float(weights.sum()), 1.0, atol=1e-6):
        raise ValueError("identity probabilities must be non-negative and sum to one")
    return values[int(rng.choice(len(values), p=weights))]


def _sample_node(node: dict[str, Any], duration_seconds: float, rng: np.random.Generator, allow_uncalibrated: bool) -> dict[str, Any] | None:
    existence = node.get("existence", {})
    probability = existence.get("probability")
    calibrated = bool(existence.get("calibrated"))
    if probability is None or not calibrated:
        if not allow_uncalibrated:
            raise CalibrationUnavailable(f"existence calibration missing for {node['event_id']}")
        included = True  # Point diagnostic: a returned detector proposal is not a probability.
    else:
        included = bool(rng.random() < float(probability))
    if not included:
        return None
    identity = node.get("identity", {})
    if not identity.get("calibrated") and not allow_uncalibrated:
        raise CalibrationUnavailable(f"identity calibration missing for {node['event_id']}")
    event_class = _distribution_choice(identity.get("distribution", [{"class": node["event_class"], "probability": 1.0}]), rng)
    start = float(node.get("point_start_seconds", node.get("start_seconds")))
    end = float(node.get("point_end_seconds", node.get("end_seconds")))
    boundary = node.get("boundary", {})
    paired = boundary.get("paired_residuals")
    if paired:
        if not boundary.get("calibrated") and not allow_uncalibrated:
            raise CalibrationUnavailable(f"boundary calibration missing for {node['event_id']}")
        pair = paired[int(rng.integers(0, len(paired)))]
        start += float(pair["onset_seconds"])
        end += float(pair["offset_seconds"])
    elif not boundary.get("calibrated") and not allow_uncalibrated:
        raise CalibrationUnavailable(f"paired boundary distribution missing for {node['event_id']}")
    if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end <= duration_seconds:
        raise InvalidWorld(f"sampled invalid interval for {node['event_id']}")
    return {"event_id": node["event_id"], "event_class": event_class, "start_seconds": start, "end_seconds": end}


def sample_worlds(graph: dict[str, Any], world_count: int = DEFAULT_M, seed: int = 0, *, allow_uncalibrated: bool = False) -> list[dict[str, Any]]:
    """Sample shared worlds; paired residuals are sampled as pairs."""
    if world_count <= 0:
        raise ValueError("world_count must be positive")
    if len(graph.get("nodes", [])) == 0 and graph.get("provenance", {}).get("calibration_status") == "uncalibrated_abstention":
        raise CalibrationUnavailable("uncalibrated detector graph cannot produce probabilistic worlds")
    rng = np.random.default_rng(seed)
    worlds: list[dict[str, Any]] = []
    invalid_draws = 0
    max_attempts = max(world_count * 20, world_count)
    while len(worlds) < world_count and (len(worlds) + invalid_draws) < max_attempts:
        try:
            events = []
            for node in graph.get("nodes", []):
                event = _sample_node(node, float(graph["duration_seconds"]), rng, allow_uncalibrated)
                if event is not None:
                    events.append(event)
            residual_map = graph.get("presence_state", {}).get("residual_presence_probability_by_class")
            status = graph.get("presence_state", {}).get("status")
            event_classes = {event["event_class"] for event in events}
            if isinstance(residual_map, dict):
                class_names = set(residual_map) | event_classes
                class_presence: dict[str, bool | None] = {}
                for class_name in class_names:
                    if class_name in event_classes:
                        class_presence[class_name] = True
                    else:
                        class_presence[class_name] = bool(rng.random() < float(residual_map[class_name]))
            elif status in {"calibrated", "oracle_complete"}:
                class_presence = {class_name: True for class_name in event_classes}
            elif allow_uncalibrated:
                class_presence = {class_name: True for class_name in event_classes}
            else:
                class_presence = {class_name: True for class_name in event_classes}
            worlds.append({
                "schema_version": WORLD_SCHEMA_VERSION,
                "world_index": len(worlds),
                "events": sorted(events, key=lambda item: item["event_id"]),
                "class_presence": class_presence,
                "calibration_status": "uncalibrated_point_diagnostic" if allow_uncalibrated else "calibrated",
            })
        except InvalidWorld:
            invalid_draws += 1
    if len(worlds) < world_count:
        raise RuntimeError(f"Could not obtain {world_count} valid worlds; accepted={len(worlds)}, rejected={invalid_draws}")
    return worlds


def compute_ptsag(query: dict[str, Any], worlds: list[dict[str, Any]]) -> dict[str, Any]:
    if not worlds:
        raise ValueError("world list must not be empty")
    truths = [_evaluate_world(query, world) for world in worlds]
    values = np.asarray([bool(item["truth"]) for item in truths], dtype=float)
    joint = float(values.mean())
    return {
        "joint_probability": joint,
        "mc_standard_error": math.sqrt(joint * (1.0 - joint) / len(worlds)),
        "unknown_presence_worlds": sum(bool(item.get("unknown_presence")) for item in truths),
        "witnesses_by_world": [item["witnesses"] for item in truths],
        "truths": [bool(item["truth"]) for item in truths],
        "world_count": len(worlds),
        "shared_world_for_all_constraints": True,
    }


def hard_relation_diagnostic(query: dict[str, Any], events: list[dict[str, Any]], *, known_complete: bool) -> dict[str, Any]:
    world = hard_world_from_events(events, known_complete=known_complete)
    result = _evaluate_world(query, world)
    return {"truth": bool(result["truth"]), "unknown_presence": bool(result.get("unknown_presence")), "witnesses": result["witnesses"], "calibration_status": world["calibration_status"]}


def constraint_gap(query: dict[str, Any], worlds: list[dict[str, Any]], predicate_index: int) -> float:
    if predicate_index < 0 or predicate_index >= len(query.get("predicates", [])):
        raise IndexError(predicate_index)
    reduced = copy.deepcopy(query)
    del reduced["predicates"][predicate_index]
    return max(0.0, compute_ptsag(reduced, worlds)["joint_probability"] - compute_ptsag(query, worlds)["joint_probability"])


def binding_gap(query: dict[str, Any], worlds: list[dict[str, Any]]) -> float:
    relaxed = logical_form_with_aliases(query)
    return max(0.0, compute_ptsag(relaxed, worlds)["joint_probability"] - compute_ptsag(query, worlds)["joint_probability"])


def counterfactual_recording_states(original: dict[str, Any], alternative: dict[str, Any], worlds: list[dict[str, Any]]) -> dict[str, Any]:
    pairs = Counter()
    unknown = 0
    for world in worlds:
        left = _evaluate_world(original, world)
        right = _evaluate_world(alternative, world)
        if left.get("unknown_presence") or right.get("unknown_presence"):
            unknown += 1
        key = (bool(left["truth"]), bool(right["truth"]))
        pairs[key] += 1
    total = len(worlds)
    return {
        "recording_state_probabilities": {
            "original_only": pairs[(True, False)] / total,
            "alternative_only": pairs[(False, True)] / total,
            "both_supported": pairs[(True, True)] / total,
            "neither_supported": pairs[(False, False)] / total,
        },
        "assignment_state_evidence_is_nonexclusive": True,
        "unknown_presence_worlds": unknown,
        "no_context": None,
    }


def result_record(audio_id: str, query_id: str, result: dict[str, Any], *, detector_source: str, status: str, world_count: int, seed: int | None, reason: str | None = None) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "audio_id": audio_id,
        "query_id": query_id,
        "provenance": {
            "detector_source": detector_source,
            "reference_annotations_used_as_inference_input": False,
            "calibration_status": "uncalibrated_abstention" if status == "CALIBRATION_UNAVAILABLE" else "oracle_diagnostic" if detector_source == "oracle_graph" else "synthetic_diagnostic",
            "semantics_version": SEMANTICS_VERSION,
            "notes": "D01 and D05 remain deferred; no final detector threshold or calibrated probability is claimed.",
        },
        "sampling": {
            "method": "not_run" if status == "CALIBRATION_UNAVAILABLE" else "monte_carlo_shared_worlds",
            "world_count": world_count,
            "seed": seed,
            "invalid_draw_policy": "reject_and_fail_if_no_valid_draw",
            "boundary_sampling": "paired_bootstrap_residuals_or_explicit_point_diagnostic",
            "shared_world_for_all_constraints": True,
        },
        "result": {
            "joint_probability": result.get("joint_probability"),
            "mc_standard_error": result.get("mc_standard_error"),
            "unknown_presence_worlds": int(result.get("unknown_presence_worlds", 0)),
            "witness_policy": "existential_assignment_over_existing_event_ids",
            "constraint_gaps": result.get("constraint_gaps", {}),
            "binding_gap": result.get("binding_gap"),
            "contextual_probability": result.get("contextual_probability"),
            "reason": reason,
        },
    }


def validate_result(record: dict[str, Any]) -> None:
    schema = json.loads(GRAPH_SCHEMA_PATH.read_text(encoding="utf-8"))
    errors = sorted(Draft7Validator(schema).iter_errors(record), key=lambda error: list(error.path))
    if errors:
        raise ValueError("Invalid SC-P-TSAG result: " + "; ".join(error.message for error in errors[:3]))


def _load_dev_queries() -> list[dict[str, Any]]:
    _, queries, _ = load_development_inputs()
    if len(queries) != 300 or any(item.get("split") != "development" for item in queries):
        raise ValueError("Phase 5B requires exactly 300 development queries")
    return queries


def _parse_dev_queries(queries: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    parsed = []
    failures = []
    for query in queries:
        try:
            prediction = parse_query(query["query_text"])
            form = prediction.get("logical_form") or prediction.get("candidate_logical_form")
            if form is None or prediction.get("status") != "SUPPORTED":
                failures.append({"query_id": query["query_id"], "status": prediction.get("status"), "ambiguities": prediction.get("ambiguities", []), "unsupported": prediction.get("unsupported_concepts", [])})
                continue
            parsed.append({**query, "logical_form": form})
        except Exception as exc:  # pragma: no cover - parser diagnostics are data-dependent
            failures.append({"query_id": query["query_id"], "status": "ERROR", "reason": str(exc)})
    return parsed, failures


def run(output_root: Path = OUTPUT_ROOT) -> dict[str, Any]:
    clips, queries, _ = load_development_inputs()
    if len(clips) != 100 or any(clip.get("split") != "development" for clip in clips):
        raise ValueError("Phase 5B requires exactly 100 development clips")
    annotations = load_development_annotations({clip["audio_id"] for clip in clips})
    if not PRIMARY_GRAPH_PATH.exists():
        raise RuntimeError("Primary frame_mn10 graph cache is missing; run Phase 5A-R2 first")
    predicted_graphs = jsonl_read(PRIMARY_GRAPH_PATH)
    predicted_by_id = {graph["audio_id"]: graph for graph in predicted_graphs}
    oracle_by_id = {annotation["audio_id"]: build_oracle_graph(annotation) for annotation in annotations}
    parsed_queries, parse_failures = _parse_dev_queries(queries)

    predicted_hard = []
    oracle_hard = []
    for query in parsed_queries:
        audio_id = query["audio_id"]
        logical_form = query["logical_form"]
        predicted_events = [
            {"event_id": node["event_id"], "event_class": node["event_class"], "start_seconds": node["start_seconds"], "end_seconds": node["end_seconds"]}
            for node in predicted_by_id[audio_id].get("nodes", [])
        ]
        oracle_events = [
            {"event_id": node["event_id"], "event_class": node["event_class"], "start_seconds": node["start_seconds"], "end_seconds": node["end_seconds"]}
            for node in oracle_by_id[audio_id].get("nodes", [])
        ]
        predicted_hard.append({"query_id": query["query_id"], "reasoning_category": query["reasoning_category"], **hard_relation_diagnostic(logical_form, predicted_events, known_complete=False)})
        oracle_hard.append({"query_id": query["query_id"], "reasoning_category": query["reasoning_category"], **hard_relation_diagnostic(logical_form, oracle_events, known_complete=True)})

    calibration_blockers = []
    predicted_probabilistic_status = []
    for graph in predicted_graphs:
        probabilistic = probabilistic_graph_from_acoustic_graph(graph)
        try:
            sample_worlds(probabilistic, DEFAULT_M, seed=20260211)
        except CalibrationUnavailable as exc:
            calibration_blockers.append({"audio_id": graph["audio_id"], "reason": str(exc)})
            predicted_probabilistic_status.append({"audio_id": graph["audio_id"], "status": "CALIBRATION_UNAVAILABLE"})

    examples = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))
    edge_example = next(item for item in examples["examples"] if item["example_id"] == "strict_endpoint_and_duration_edges")
    edge_results = {}
    edge_events = edge_example["events"]
    for expression, expected in edge_example["expected"].items():
        operator, args = expression.split("(")
        left_id, right_id = args.rstrip(")").split(",")
        left = next(item for item in edge_events if item["event_id"] == left_id)
        right = next(item for item in edge_events if item["event_id"] == right_id)
        actual = relation_truth(operator, left, right)
        edge_results[expression] = {"expected": expected, "actual": actual, "passed": actual == expected}

    dependence_example = next(item for item in examples["examples"] if item["example_id"] == "shared_world_dependence")
    dependence_worlds = [hard_world_from_events(item["events"], known_complete=True) for item in dependence_example["worlds"]]
    dependence_result = compute_ptsag(dependence_example["query"], dependence_worlds)
    uncertainty_example = next(item for item in examples["examples"] if item["example_id"] == "paired_boundary_residuals")
    uncertainty_world_graph = uncertainty_example["graph"]
    uncertainty_sweep = {}
    for world_count in M_SWEEP:
        worlds = sample_worlds(uncertainty_world_graph, world_count, seed=20260211)
        uncertainty_sweep[str(world_count)] = compute_ptsag(uncertainty_example["query"], worlds)

    # Validate output records for the synthetic uncertainty run and for the
    # uncalibrated primary-detector abstention contract.
    records = []
    synthetic_result = result_record("synthetic-paired", "synthetic-before", uncertainty_sweep[str(DEFAULT_M)], detector_source="synthetic_diagnostic", status="EXECUTED", world_count=DEFAULT_M, seed=20260211)
    validate_result(synthetic_result)
    records.append(synthetic_result)
    abstention = result_record("dev-source", "dev-query", {}, detector_source="frame_mn10", status="CALIBRATION_UNAVAILABLE", world_count=0, seed=None, reason="frame_mn10 proposals contain uncalibrated scores and no paired calibration residual distribution")
    validate_result(abstention)
    records.append(abstention)

    def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(rows),
            "truth_count": sum(row["truth"] for row in rows),
            "unknown_presence_count": sum(row["unknown_presence"] for row in rows),
            "by_category": {
                category: {"count": sum(row["reasoning_category"] == category for row in rows), "truth_count": sum(row["truth"] for row in rows if row["reasoning_category"] == category)}
                for category in sorted({row["reasoning_category"] for row in rows})
            },
        }

    summary = {
        "schema_version": "audioquest.phase5b.scp_tsag_run.v1",
        "status": "DEVELOPMENT_ONLY_UNCALIBRATED_PRIMARY_DETECTOR",
        "normative_reference": "docs/RRD.pdf",
        "scope": {"split": "development", "clip_count": 100, "query_count": 300, "heldout_accessed": False, "reference_annotations_used_as_inference_input": False, "primary_detector": "frame_mn10", "ast_and_clap_role": "diagnostic_baselines_only"},
        "source_group_scope_clarification": {
            "connected_component_analysis_scope": "100 development clips only",
            "development_component_count": 1,
            "development_component_size": 100,
            "cross_split_leakage_status": "Phase 2 aggregate validation reports no source group in more than one benchmark clip split; no calibration, validation or test records were read in this phase.",
            "supervised_inner_split_implication": "A five-way clip OOF split remains invalid within development; this phase does not create a new split or tune on held-out data."
        },
        "semantics": {
            "version": SEMANTICS_VERSION,
            "BEFORE": "end(x) < start(y)",
            "AFTER": "end(y) < start(x)",
            "OVERLAP": "max(start(x), start(y)) < min(end(x), end(y))",
            "LONGER": "duration(x) > duration(y)",
            "PRESENT": "class presence state is true",
            "ABSENT": "complement of the same class presence state",
            "touching_endpoints": "false for BEFORE and OVERLAP",
            "equal_duration": "false for LONGER",
            "assignment": "one existential assignment over existing event IDs with explicit distinctness",
            "shared_world": "all constraints evaluate against one sampled world; no independent relation resampling"
        },
        "primary_detector": {
            "graph_cache": str(PRIMARY_GRAPH_PATH),
            "graph_count": len(predicted_graphs),
            "probabilistic_execution": "abstained",
            "abstention_count": len(calibration_blockers),
            "reason": "frame_mn10 confidence, identity mapping and boundary residuals are uncalibrated; D01/D05 prevent probability claims or inferred absence"
        },
        "oracle_graph_diagnostic": {
            "hard_semantics": aggregate(oracle_hard),
            "reference_annotations_used_only_after_prediction": True,
            "not_a_detector_or_retrieval_result": True
        },
        "predicted_graph_diagnostic": {
            "hard_point_semantics": aggregate(predicted_hard),
            "absent_queries_with_unknown_presence": sum(row["unknown_presence"] for row in predicted_hard),
            "not_calibrated": True
        },
        "parser_scope": {"parsed_supported_queries": len(parsed_queries), "unsupported_or_ambiguous": len(parse_failures), "failures": parse_failures[:20], "reference_logical_forms_used_as_inference_inputs": False},
        "synthetic_numerical_diagnostics": {
            "examples_file": str(EXAMPLES_PATH),
            "edge_cases": edge_results,
            "all_edge_cases_passed": all(item["passed"] for item in edge_results.values()),
            "shared_world_dependence": {"joint_probability": dependence_result["joint_probability"], "expected_joint_probability": dependence_example["expected_joint_probability"], "incorrect_independent_product": dependence_example["incorrect_independent_product"], "joint_matches_expected": math.isclose(dependence_result["joint_probability"], dependence_example["expected_joint_probability"])},
            "paired_boundary_uncertainty_sweep": {key: {"joint_probability": value["joint_probability"], "mc_standard_error": value["mc_standard_error"]} for key, value in uncertainty_sweep.items()}
        },
        "calibration_decisions": {
            "D01": "deferred; coherent class-presence inference and missed-event residual model are not calibrated",
            "D05": "deferred; frame_mn10 thresholds, proposal matching and class calibration are not frozen",
            "probability_policy": "uncalibrated detector scores are not probabilities; synthetic distributions are labelled diagnostics only",
            "absence_policy": "missed proposal is not absence; ABSENT requires a known complementary class-presence state"
        },
        "preserved_diagnostic_baselines": ["Phase 5A AST original", "Phase 5A-R AST short-window", "Phase 5A-R zero-shot CLAP", "Phase 5A-R2 frame_mn10"],
        "limitations": [
            "No held-out calibration data was accessed, so production probability execution is intentionally unavailable.",
            "Synthetic diagnostics do not validate detector calibration, production relation probabilities or benchmark relevance.",
            "The primary frame_mn10 graph is a thresholded development diagnostic; no final threshold is selected.",
            "Human review remains pending and the benchmark is not frozen."
        ]
    }
    output_root.mkdir(parents=True, exist_ok=True)
    json_dump(summary, output_root / "phase5b_scp_tsag_summary.json")
    jsonl_dump(records, output_root / "phase5b_result_contract_examples.jsonl")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run development-only SC-P-TSAG semantics and calibration-gated diagnostics")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    print(json.dumps(run(args.output_root), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
