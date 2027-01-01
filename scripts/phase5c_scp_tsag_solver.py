"""Phase 5C shared-variable SC-P-TSAG constraint solver.

This module adds exact typed-domain reasoning to the Phase 5B world semantics.
Structured arc-consistency pruning is followed by deterministic backtracking;
exhaustive enumeration and two intentionally weaker baselines remain available
for correctness and false-positive analysis. No solver result converts an
uncalibrated frame_mn10 score into probability.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

try:
    from jsonschema import Draft7Validator
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("Phase 5C requires jsonschema") from exc

try:
    from scripts.phase2_common import jsonl_read
    from scripts.phase3a_clap_baseline import PROJECT, load_development_inputs
    from scripts.phase4c_tcsp import parse_query
    from scripts.phase5a_acoustic_graph import build_oracle_graph, load_development_annotations
    from scripts.phase5b_scp_tsag import (
        DEFAULT_M,
        EXAMPLES_PATH as PHASE5B_EXAMPLES_PATH,
        GRAPH_SCHEMA_PATH as PHASE5B_RESULT_SCHEMA,
        OPERATORS,
        _evaluate_world,
        compute_ptsag,
        hard_world_from_events,
        probabilistic_graph_from_acoustic_graph,
        sample_worlds,
    )
except ModuleNotFoundError:  # pragma: no cover
    from phase2_common import jsonl_read
    from phase3a_clap_baseline import PROJECT, load_development_inputs
    from phase4c_tcsp import parse_query
    from phase5a_acoustic_graph import build_oracle_graph, load_development_annotations
    from phase5b_scp_tsag import DEFAULT_M, EXAMPLES_PATH as PHASE5B_EXAMPLES_PATH, GRAPH_SCHEMA_PATH as PHASE5B_RESULT_SCHEMA, OPERATORS, _evaluate_world, compute_ptsag, hard_world_from_events, probabilistic_graph_from_acoustic_graph, sample_worlds


SCHEMA_VERSION = "audioquest.scp_tsag.solver.v1"
SEMANTICS_VERSION = "RRD-v1.0-R07"
SOLVER_SCHEMA_PATH = PROJECT / "schemas" / "audioquest_scp_tsag_solver_v1.schema.json"
EXAMPLES_PATH = PROJECT / "examples" / "phase5c_solver_examples.json"
PRIMARY_GRAPH_PATH = PROJECT / "tmp" / "phase5a_r2_frame_mn10" / "frame_mn10_graphs_score_0.20.jsonl"
OUTPUT_ROOT = PROJECT / "tmp" / "phase5c_scp_tsag"
MAX_POSITIVE_VARIABLES = 4


def json_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def jsonl_dump(records: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _relation_truth(operator: str, left: dict[str, Any], right: dict[str, Any]) -> bool:
    try:
        from scripts.phase5b_scp_tsag import relation_truth
    except ModuleNotFoundError:  # pragma: no cover
        from phase5b_scp_tsag import relation_truth
    return relation_truth(operator, left, right)


def _variable_map(query: dict[str, Any]) -> dict[str, dict[str, Any]]:
    variables = query.get("variables", [])
    if len(variables) > MAX_POSITIVE_VARIABLES:
        raise ValueError("more_than_four_positive_variables")
    result = {variable["id"]: variable for variable in variables}
    if len(result) != len(variables):
        raise ValueError("duplicate_variable_id")
    return result


def _presence_precheck(query: dict[str, Any], world: dict[str, Any]) -> tuple[str | None, str | None]:
    """Return (terminal status, reason) before assigning event instances."""
    try:
        variables = _variable_map(query)
    except ValueError as exc:
        return "UNSUPPORTED", str(exc)
    class_presence = world.get("class_presence", {})
    presence_complete = bool(world.get("presence_complete"))
    for predicate in query.get("predicates", []):
        operator = predicate.get("op")
        if operator not in OPERATORS:
            return "UNSUPPORTED", f"unsupported_operator:{operator}"
        if operator in {"PRESENT", "ABSENT"}:
            state = class_presence.get(predicate.get("class"))
            if state is None and presence_complete:
                state = False
            if state is None:
                return "UNKNOWN_PRESENCE", f"presence_state_unknown:{predicate.get('class')}"
            if operator == "PRESENT" and not state:
                return "UNSAT", "present_class_state_false"
            if operator == "ABSENT" and state:
                return "UNSAT", "absent_class_state_true"
    for variable in variables.values():
        state = class_presence.get(variable["class"])
        if state is None and presence_complete:
            state = False
        if state is None:
            return "UNKNOWN_PRESENCE", f"positive_class_state_unknown:{variable['class']}"
        if not state:
            return "UNSAT", f"positive_class_state_false:{variable['class']}"
    return None, None


def _initial_domains(query: dict[str, Any], world: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    events = list(world.get("events", []))
    variables = _variable_map(query)
    return {
        variable_id: [event for event in events if event.get("event_class") == variable["class"]]
        for variable_id, variable in variables.items()
    }


def _distinct_pair_set(query: dict[str, Any]) -> set[tuple[str, str]]:
    result: set[tuple[str, str]] = set()
    for variable in query.get("variables", []):
        for other in variable.get("distinct_from", []):
            result.add(tuple(sorted((variable["id"], other))))
    return result


def _binary_constraints(query: dict[str, Any]) -> list[tuple[str, str, str]]:
    constraints = []
    for predicate in query.get("predicates", []):
        operator = predicate.get("op")
        if operator in {"BEFORE", "AFTER", "OVERLAP", "LONGER"}:
            constraints.append((operator, predicate["x"], predicate["y"]))
    return constraints


def _compatible(query: dict[str, Any], operator: str, left_id: str, left: dict[str, Any], right_id: str, right: dict[str, Any]) -> bool:
    if tuple(sorted((left_id, right_id))) in _distinct_pair_set(query) and left["event_id"] == right["event_id"]:
        return False
    return _relation_truth(operator, left, right)


def _arc_consistency(query: dict[str, Any], domains: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, list[dict[str, Any]]], int, int]:
    """Safe AC-style pruning; an event is removed only without a support."""
    domains = {key: list(value) for key, value in domains.items()}
    rounds = 0
    pruned = 0
    changed = True
    while changed:
        changed = False
        rounds += 1
        for operator, left_id, right_id in _binary_constraints(query):
            if left_id not in domains or right_id not in domains:
                continue
            kept_left = [left for left in domains[left_id] if any(_compatible(query, operator, left_id, left, right_id, right) for right in domains[right_id])]
            if len(kept_left) != len(domains[left_id]):
                pruned += len(domains[left_id]) - len(kept_left)
                domains[left_id] = kept_left
                changed = True
            # For asymmetric BEFORE/AFTER, test the reverse direction using
            # the inverse relation so the original predicate remains intact.
            inverse = {"BEFORE": "AFTER", "AFTER": "BEFORE", "OVERLAP": "OVERLAP", "LONGER": None}[operator]
            if inverse is not None:
                kept_right = [right for right in domains[right_id] if any(_compatible(query, inverse, right_id, right, left_id, left) for left in domains[left_id])]
            else:
                kept_right = [right for right in domains[right_id] if any(_compatible(query, operator, left_id, left, right_id, right) for left in domains[left_id])]
            if len(kept_right) != len(domains[right_id]):
                pruned += len(domains[right_id]) - len(kept_right)
                domains[right_id] = kept_right
                changed = True
        for left_id, right_id in _distinct_pair_set(query):
            if left_id not in domains or right_id not in domains:
                continue
            kept_left = [left for left in domains[left_id] if any(left["event_id"] != right["event_id"] for right in domains[right_id])]
            kept_right = [right for right in domains[right_id] if any(left["event_id"] != right["event_id"] for left in domains[left_id])]
            if len(kept_left) != len(domains[left_id]):
                pruned += len(domains[left_id]) - len(kept_left)
                domains[left_id] = kept_left
                changed = True
            if len(kept_right) != len(domains[right_id]):
                pruned += len(domains[right_id]) - len(kept_right)
                domains[right_id] = kept_right
                changed = True
        if rounds > 1 + sum(len(value) for value in domains.values()):
            break
    return domains, rounds, pruned


def _check_partial(query: dict[str, Any], assignment: dict[str, dict[str, Any]]) -> bool:
    for left_id, right_id in _distinct_pair_set(query):
        if left_id in assignment and right_id in assignment and assignment[left_id]["event_id"] == assignment[right_id]["event_id"]:
            return False
    for operator, left_id, right_id in _binary_constraints(query):
        if left_id in assignment and right_id in assignment and not _relation_truth(operator, assignment[left_id], assignment[right_id]):
            return False
    return True


def _final_result(status: str, truth: bool | None, witnesses: list[dict[str, str]], initial: dict[str, list[dict[str, Any]]], final: dict[str, list[dict[str, Any]]], *, algorithm: str, started: float, examined: int, pruned: int, order: list[str], rounds: int, reason: str | None = None, calibration_status: str = "oracle_diagnostic") -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "algorithm": algorithm,
        "truth": truth,
        "witness_assignments": witnesses,
        "domains": {"initial": {key: [event["event_id"] for event in value] for key, value in initial.items()}, "final": {key: [event["event_id"] for event in value] for key, value in final.items()}},
        "statistics": {"runtime_seconds": time.perf_counter() - started, "candidate_assignments_examined": examined, "pruned_assignments": pruned, "variable_order": order, "arc_consistency_rounds": rounds, "assignment_count": len(witnesses)},
        "provenance": {"semantics_version": SEMANTICS_VERSION, "reference_annotations_used_as_inference_input": False, "calibration_status": calibration_status, "notes": reason or "Exact existential assignment solver."},
    }


def solve_structured(query: dict[str, Any], world: dict[str, Any], *, calibration_status: str = "oracle_diagnostic") -> dict[str, Any]:
    started = time.perf_counter()
    terminal, reason = _presence_precheck(query, world)
    initial = _initial_domains(query, world) if terminal not in {"UNSUPPORTED", "UNKNOWN_PRESENCE"} else {}
    if terminal is not None:
        return _final_result(terminal, True if terminal == "SAT" else None if terminal == "UNKNOWN_PRESENCE" else False, [], initial, initial, algorithm="structured_pruning", started=started, examined=0, pruned=0, order=[], rounds=0, reason=reason, calibration_status=calibration_status)
    pruned_domains, rounds, arc_pruned = _arc_consistency(query, initial)
    if any(not value for value in pruned_domains.values()):
        return _final_result("UNSAT", False, [], initial, pruned_domains, algorithm="structured_pruning", started=started, examined=0, pruned=arc_pruned, order=[], rounds=rounds, reason="arc_consistency_empty_domain", calibration_status=calibration_status)
    variable_ids = list(pruned_domains)
    degree = Counter()
    for _, left_id, right_id in _binary_constraints(query):
        degree[left_id] += 1
        degree[right_id] += 1
    assignment: dict[str, dict[str, Any]] = {}
    witnesses: list[dict[str, str]] = []
    examined = 0
    pruned = arc_pruned
    order: list[str] = []

    def backtrack() -> None:
        nonlocal examined, pruned
        if len(assignment) == len(variable_ids):
            examined += 1
            if _check_partial(query, assignment):
                witnesses.append({key: assignment[key]["event_id"] for key in variable_ids})
            return
        unassigned = [variable_id for variable_id in variable_ids if variable_id not in assignment]
        variable_id = min(unassigned, key=lambda item: (len(pruned_domains[item]), -degree[item], item))
        if variable_id not in order:
            order.append(variable_id)
        for candidate in pruned_domains[variable_id]:
            assignment[variable_id] = candidate
            if _check_partial(query, assignment):
                backtrack()
            else:
                pruned += 1
            del assignment[variable_id]

    backtrack()
    return _final_result("SAT" if witnesses else "UNSAT", bool(witnesses), witnesses, initial, pruned_domains, algorithm="structured_pruning", started=started, examined=examined, pruned=pruned, order=order, rounds=rounds, calibration_status=calibration_status)


def solve_no_structured_pruning(query: dict[str, Any], world: dict[str, Any], *, calibration_status: str = "oracle_diagnostic") -> dict[str, Any]:
    started = time.perf_counter()
    terminal, reason = _presence_precheck(query, world)
    initial = _initial_domains(query, world) if terminal not in {"UNSUPPORTED", "UNKNOWN_PRESENCE"} else {}
    if terminal is not None:
        return _final_result(terminal, True if terminal == "SAT" else None if terminal == "UNKNOWN_PRESENCE" else False, [], initial, initial, algorithm="no_structured_pruning", started=started, examined=0, pruned=0, order=list(initial), rounds=0, reason=reason, calibration_status=calibration_status)
    variables = list(initial)
    witnesses: list[dict[str, str]] = []
    assignment: dict[str, dict[str, Any]] = {}
    examined = 0
    pruned = 0

    def backtrack(index: int) -> None:
        nonlocal examined, pruned
        if index == len(variables):
            examined += 1
            if _check_partial(query, assignment):
                witnesses.append({key: assignment[key]["event_id"] for key in variables})
            return
        variable_id = variables[index]
        for candidate in initial[variable_id]:
            assignment[variable_id] = candidate
            if _check_partial(query, assignment):
                backtrack(index + 1)
            else:
                pruned += 1
            del assignment[variable_id]

    backtrack(0)
    return _final_result("SAT" if witnesses else "UNSAT", bool(witnesses), witnesses, initial, initial, algorithm="no_structured_pruning", started=started, examined=examined, pruned=pruned, order=variables, rounds=0, calibration_status=calibration_status)


def solve_exhaustive(query: dict[str, Any], world: dict[str, Any], *, calibration_status: str = "oracle_diagnostic") -> dict[str, Any]:
    started = time.perf_counter()
    terminal, reason = _presence_precheck(query, world)
    initial = _initial_domains(query, world) if terminal not in {"UNSUPPORTED", "UNKNOWN_PRESENCE"} else {}
    if terminal is not None:
        return _final_result(terminal, True if terminal == "SAT" else None if terminal == "UNKNOWN_PRESENCE" else False, [], initial, initial, algorithm="exhaustive", started=started, examined=0, pruned=0, order=list(initial), rounds=0, reason=reason, calibration_status=calibration_status)
    variables = list(initial)
    witnesses: list[dict[str, str]] = []
    examined = 0
    for values in itertools.product(*(initial[variable_id] for variable_id in variables)):
        examined += 1
        assignment = {variable_id: value for variable_id, value in zip(variables, values)}
        if _check_partial(query, assignment):
            witnesses.append({key: assignment[key]["event_id"] for key in variables})
    return _final_result("SAT" if witnesses else "UNSAT", bool(witnesses), witnesses, initial, initial, algorithm="exhaustive", started=started, examined=examined, pruned=0, order=variables, rounds=0, calibration_status=calibration_status)


def solve_independent_constraints(query: dict[str, Any], world: dict[str, Any], *, class_level: bool = False, calibration_status: str = "oracle_diagnostic") -> dict[str, Any]:
    started = time.perf_counter()
    terminal, reason = _presence_precheck(query, world)
    initial = _initial_domains(query, world) if terminal not in {"UNSUPPORTED", "UNKNOWN_PRESENCE"} else {}
    if terminal is not None:
        algorithm = "class_level_matching" if class_level else "independent_constraints"
        return _final_result(terminal, True if terminal == "SAT" else None if terminal == "UNKNOWN_PRESENCE" else False, [], initial, initial, algorithm=algorithm, started=started, examined=0, pruned=0, order=list(initial), rounds=0, reason=reason, calibration_status=calibration_status)
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in world.get("events", []):
        by_class[event["event_class"]].append(event)
    independent_truth = True
    evidence_count = 0
    for operator, left_id, right_id in _binary_constraints(query):
        left_class = next(variable["class"] for variable in query["variables"] if variable["id"] == left_id)
        right_class = next(variable["class"] for variable in query["variables"] if variable["id"] == right_id)
        relation_exists = any(_relation_truth(operator, left, right) for left in by_class[left_class] for right in by_class[right_class])
        independent_truth = independent_truth and relation_exists
        evidence_count += int(relation_exists)
    algorithm = "class_level_matching" if class_level else "independent_constraints"
    return _final_result("SAT" if independent_truth else "UNSAT", independent_truth, [], initial, initial, algorithm=algorithm, started=started, examined=evidence_count, pruned=0, order=list(initial), rounds=0, reason="each relation may use a different event assignment; shared identity is intentionally ignored", calibration_status=calibration_status)


def solve_query_world(query: dict[str, Any], world: dict[str, Any], algorithm: str = "structured_pruning", *, calibration_status: str = "oracle_diagnostic") -> dict[str, Any]:
    if algorithm == "structured_pruning":
        return solve_structured(query, world, calibration_status=calibration_status)
    if algorithm == "no_structured_pruning":
        return solve_no_structured_pruning(query, world, calibration_status=calibration_status)
    if algorithm == "exhaustive":
        return solve_exhaustive(query, world, calibration_status=calibration_status)
    if algorithm == "independent_constraints":
        return solve_independent_constraints(query, world, calibration_status=calibration_status)
    if algorithm == "class_level_matching":
        return solve_independent_constraints(query, world, class_level=True, calibration_status=calibration_status)
    raise ValueError(f"unknown solver algorithm: {algorithm}")


def estimate_joint(query: dict[str, Any], worlds: list[dict[str, Any]], algorithm: str = "structured_pruning") -> dict[str, Any]:
    rows = [solve_query_world(query, world, algorithm=algorithm, calibration_status=world.get("calibration_status", "synthetic_diagnostic")) for world in worlds]
    if any(row["status"] == "UNKNOWN_PRESENCE" for row in rows):
        return {"status": "UNKNOWN_PRESENCE", "joint_probability": None, "mc_standard_error": None, "world_count": len(worlds), "unknown_worlds": sum(row["status"] == "UNKNOWN_PRESENCE" for row in rows), "solver_rows": rows}
    values = [bool(row["truth"]) for row in rows]
    joint = sum(values) / len(values)
    return {"status": "EXECUTED", "joint_probability": joint, "mc_standard_error": math.sqrt(joint * (1 - joint) / len(values)), "world_count": len(values), "unknown_worlds": 0, "solver_rows": rows}


def _parse_dev_queries(queries: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    parsed = []
    failures = []
    for query in queries:
        try:
            prediction = parse_query(query["query_text"])
            form = prediction.get("logical_form") or prediction.get("candidate_logical_form")
            if form is None or prediction.get("status") != "SUPPORTED":
                failures.append({"query_id": query["query_id"], "status": prediction.get("status"), "ambiguities": prediction.get("ambiguities", []), "unsupported": prediction.get("unsupported_concepts", [])})
            else:
                parsed.append({**query, "logical_form": form})
        except Exception as exc:  # pragma: no cover
            failures.append({"query_id": query["query_id"], "status": "ERROR", "reason": str(exc)})
    return parsed, failures


def _aggregate_solver_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(field: str) -> float | None:
        values = [float(row["statistics"][field]) for row in rows if row.get("statistics", {}).get(field) is not None]
        return statistics.mean(values) if values else None
    return {
        "count": len(rows),
        "sat_count": sum(row["status"] == "SAT" for row in rows),
        "unsat_count": sum(row["status"] == "UNSAT" for row in rows),
        "unknown_presence_count": sum(row["status"] == "UNKNOWN_PRESENCE" for row in rows),
        "mean_runtime_seconds": mean("runtime_seconds"),
        "mean_candidate_assignments_examined": mean("candidate_assignments_examined"),
        "mean_pruned_assignments": mean("pruned_assignments"),
        "mean_witness_count": statistics.mean(len(row["witness_assignments"]) for row in rows) if rows else None,
    }


def _comparison_metrics(rows_by_algorithm: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    reference = rows_by_algorithm["exhaustive"]
    result: dict[str, Any] = {}
    for algorithm, rows in rows_by_algorithm.items():
        if algorithm == "exhaustive":
            continue
        exact = sum(row["truth"] == ref["truth"] for row, ref in zip(rows, reference) if row["truth"] is not None and ref["truth"] is not None)
        comparable = sum(row["truth"] is not None and ref["truth"] is not None for row, ref in zip(rows, reference))
        false_positives = sum(bool(row["truth"]) and not bool(ref["truth"]) for row, ref in zip(rows, reference) if row["truth"] is not None and ref["truth"] is not None)
        false_negatives = sum((not bool(row["truth"])) and bool(ref["truth"]) for row, ref in zip(rows, reference) if row["truth"] is not None and ref["truth"] is not None)
        result[algorithm] = {"comparable": comparable, "truth_agreement": exact / comparable if comparable else None, "false_positives_vs_exhaustive": false_positives, "false_negatives_vs_exhaustive": false_negatives, "aggregate": _aggregate_solver_rows(rows)}
    return result


FUTURE_CALIBRATION_PROTOCOL = {
    "required_data": "source-group-isolated calibration split with two independent human reviewers per clip and adjudicated event identity, onset, offset, incidental sounds and presence/absence",
    "event_existence": "match detector proposals to adjudicated events; fit class-wise p=sigmoid(a_c*u+b_c), pooling scarce classes only by approved change control; retain no-proposal negatives",
    "boundaries": "sample paired onset/offset residuals from matched calibration events, preserve pair dependence, reject invalid 0<=start<end<=T draws, report rejection rate",
    "presence_state_D01": "calibrate class-level state as OR of sampled proposals plus a residual missed-event flag conditional on no sampled proposal; PRESENT and ABSENT must be complements in every world; residual flags do not invent event intervals",
    "identity_uncertainty_D05": "calibrate class-label distributions or use a conservative abstention for ambiguous mappings; do not freeze ontology or thresholds until calibration review",
    "acceptance": "report reliability diagrams, Brier score, calibration error, interval coverage, residual validity, class-stratified results and a versioned calibration identifier before enabling production probabilistic execution",
    "leakage_control": "calibration source groups, related recordings, foreground and background sources must be disjoint from development/test uses according to the global source manifest",
}


def run(output_root: Path = OUTPUT_ROOT) -> dict[str, Any]:
    clips, queries, _ = load_development_inputs()
    if len(clips) != 100 or len(queries) != 300:
        raise ValueError("Phase 5C requires exactly 100 development clips and 300 development queries")
    annotations = load_development_annotations({clip["audio_id"] for clip in clips})
    if not PRIMARY_GRAPH_PATH.exists():
        raise RuntimeError("frame_mn10 graph cache is missing; run Phase 5A-R2 first")
    predicted_graphs = jsonl_read(PRIMARY_GRAPH_PATH)
    predicted_by_id = {graph["audio_id"]: graph for graph in predicted_graphs}
    parsed_queries, parse_failures = _parse_dev_queries(queries)

    oracle_rows: dict[str, list[dict[str, Any]]] = {algorithm: [] for algorithm in ["structured_pruning", "no_structured_pruning", "exhaustive", "independent_constraints", "class_level_matching"]}
    predicted_rows: list[dict[str, Any]] = []
    category_rows: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for query in parsed_queries:
        annotation = next(item for item in annotations if item["audio_id"] == query["audio_id"])
        oracle_graph = build_oracle_graph(annotation)
        oracle_events = [{"event_id": node["event_id"], "event_class": node["event_class"], "start_seconds": node["start_seconds"], "end_seconds": node["end_seconds"]} for node in oracle_graph["nodes"]]
        oracle_world = hard_world_from_events(oracle_events, known_complete=True)
        for algorithm in oracle_rows:
            row = solve_query_world(query["logical_form"], oracle_world, algorithm=algorithm, calibration_status="oracle_diagnostic")
            oracle_rows[algorithm].append(row)
            category_rows[query["reasoning_category"]][algorithm].append(row)
        predicted_graph = predicted_by_id[query["audio_id"]]
        predicted_events = [{"event_id": node["event_id"], "event_class": node["event_class"], "start_seconds": node["start_seconds"], "end_seconds": node["end_seconds"]} for node in predicted_graph.get("nodes", [])]
        predicted_world = hard_world_from_events(predicted_events, known_complete=False)
        predicted_rows.append(solve_query_world(query["logical_form"], predicted_world, calibration_status="uncalibrated_point_diagnostic"))

    examples = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))
    synthetic_rows = []
    synthetic_checks = []
    for example in examples["examples"]:
        events = example["events"]
        world = hard_world_from_events(events, known_complete=True)
        exact = solve_structured(example["query"], world)
        exhaustive = solve_exhaustive(example["query"], world)
        independent = solve_independent_constraints(example["query"], world)
        class_level = solve_independent_constraints(example["query"], world, class_level=True)
        check = {
            "example_id": example["example_id"],
            "structured_truth": exact["truth"],
            "exhaustive_truth": exhaustive["truth"],
            "independent_truth": independent["truth"],
            "class_level_truth": class_level["truth"],
            "structured_equals_exhaustive": exact["truth"] == exhaustive["truth"],
            "witness_count": len(exact["witness_assignments"]),
            "expected": example.get("expected", {}),
        }
        synthetic_checks.append(check)
        synthetic_rows.extend([{"example_id": example["example_id"], "algorithm": algorithm, "result": result} for algorithm, result in [("structured_pruning", exact), ("exhaustive", exhaustive), ("independent_constraints", independent), ("class_level_matching", class_level)]])

    phase5b_examples = json.loads(PHASE5B_EXAMPLES_PATH.read_text(encoding="utf-8"))
    uncertainty_example = next(item for item in phase5b_examples["examples"] if item["example_id"] == "paired_boundary_residuals")
    convergence = {}
    for world_count in (128, 512, 1024):
        worlds = sample_worlds(uncertainty_example["graph"], world_count, seed=20260211)
        estimate = estimate_joint(uncertainty_example["query"], worlds)
        convergence[str(world_count)] = {key: value for key, value in estimate.items() if key != "solver_rows"}
    repeat_worlds = sample_worlds(uncertainty_example["graph"], 512, seed=20260211)
    repeat = estimate_joint(uncertainty_example["query"], repeat_worlds)
    reproducible = math.isclose(float(convergence["512"]["joint_probability"]), float(repeat["joint_probability"]))

    for record in synthetic_rows[:1]:
        errors = sorted(Draft7Validator(json.loads(SOLVER_SCHEMA_PATH.read_text(encoding="utf-8"))).iter_errors(record["result"]), key=lambda error: list(error.path))
        if errors:
            raise ValueError("Invalid solver result: " + "; ".join(error.message for error in errors[:3]))

    comparison = _comparison_metrics(oracle_rows)
    category_comparison = {category: _comparison_metrics(rows) for category, rows in category_rows.items()}
    summary = {
        "schema_version": "audioquest.phase5c.solver_run.v1",
        "status": "DEVELOPMENT_ONLY_SOLVER_COMPLETE",
        "normative_reference": "docs/RRD.pdf",
        "scope": {"split": "development", "clip_count": 100, "query_count": 300, "parsed_supported_queries": len(parsed_queries), "heldout_accessed": False, "reference_logical_forms_used_as_inference_inputs": False, "primary_detector": "frame_mn10", "calibration_status": "abstained_for_predicted_graphs"},
        "solver": {"typed_domains": True, "constraint_propagation": "arc_consistency_without_unsound_truncation", "shared_variable_enforcement": True, "distinctness_enforcement": True, "existential_assignment": True, "witness_assignments_returned": True, "max_positive_variables": MAX_POSITIVE_VARIABLES, "exhaustive_reference": True, "unknown_presence_policy": "explicit UNKNOWN_PRESENCE; never inferred absence"},
        "oracle_semantic_comparison": {"algorithm_comparison": comparison, "category_comparison": category_comparison, "structured_matches_exhaustive": comparison["structured_pruning"]["truth_agreement"] == 1.0, "false_positive_counts_are_oracle_diagnostics": True},
        "predicted_point_graph_diagnostic": {"aggregate": _aggregate_solver_rows(predicted_rows), "calibration_abstained": True, "not_end_to_end_retrieval": True},
        "synthetic_examples": {"path": str(EXAMPLES_PATH), "checks": synthetic_checks, "all_structured_equal_exhaustive": all(item["structured_equals_exhaustive"] for item in synthetic_checks), "independent_and_class_level_are_weaker_baselines": True},
        "monte_carlo_convergence": {"world_counts": convergence, "same_seed_reproducible_at_512": reproducible, "shared_worlds": True, "synthetic_only": True},
        "future_calibration_protocol": FUTURE_CALIBRATION_PROTOCOL,
        "limitations": [
            "Oracle graphs are semantic diagnostics and are not detector or retrieval performance.",
            "frame_mn10 graphs remain uncalibrated; no probabilistic query score is reported for them.",
            "Human verification is incomplete, the benchmark is provisional and no threshold is frozen.",
            "SES and later ranking/explanation components are intentionally out of scope."
        ],
        "parser_failures": parse_failures,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    json_dump(summary, output_root / "phase5c_solver_summary.json")
    jsonl_dump(synthetic_rows, output_root / "phase5c_synthetic_solver_results.jsonl")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5C shared-variable solver diagnostics on development data only")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    print(json.dumps(run(args.output_root), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
