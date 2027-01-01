"""Phase 5D integrated SC-P-TSAG reasoning evaluation.

Four deliberately separate configurations are evaluated on development data:

1. reference logical forms + oracle graphs (semantic control only);
2. predicted TCSP forms + oracle graphs (linguistic isolation);
3. predicted TCSP forms + predicted frame_mn10 point graphs (uncalibrated end-to-end diagnostic);
4. synthetic calibrated distributions (probabilistic reasoning correctness).

All 300 development queries are evaluated against all 100 development clips
where applicable. No qrels, calibration, validation or test data are read.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from scripts.phase2_common import jsonl_read, logical_form_with_aliases
    from scripts.phase3a_clap_baseline import PROJECT, load_development_inputs
    from scripts.phase4c_tcsp import parse_query
    from scripts.phase5a_acoustic_graph import build_oracle_graph, load_development_annotations
    from scripts.phase5b_scp_tsag import (
        hard_world_from_events,
        sample_worlds,
        _evaluate_world,
    )
    from scripts.phase5c_scp_tsag_solver import (
        solve_query_world,
        estimate_joint,
    )
except ModuleNotFoundError:  # pragma: no cover
    from phase2_common import jsonl_read, logical_form_with_aliases
    from phase3a_clap_baseline import PROJECT, load_development_inputs
    from phase4c_tcsp import parse_query
    from phase5a_acoustic_graph import build_oracle_graph, load_development_annotations
    from phase5b_scp_tsag import hard_world_from_events, sample_worlds, _evaluate_world
    from phase5c_scp_tsag_solver import solve_query_world, estimate_joint


OUTPUT_ROOT = PROJECT / "tmp" / "phase5d_integrated"
COMP_ROOT = PROJECT / "datasets" / "processed" / "audioquest_comp_pilot"
PRIMARY_GRAPH_PATH = PROJECT / "tmp" / "phase5a_r2_frame_mn10" / "frame_mn10_graphs_score_0.20.jsonl"
SEMANTICS_VERSION = "RRD-v1.0-R07"
ALGORITHMS = ("structured_pruning", "no_structured_pruning", "exhaustive", "independent_constraints", "class_level_matching")
RELATION_OPERATORS = {"BEFORE", "AFTER", "OVERLAP", "LONGER"}


def json_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def jsonl_dump(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def unknown_result(status: str, reason: str, calibration_status: str = "oracle_diagnostic") -> dict[str, Any]:
    return {
        "status": status,
        "truth": None,
        "witness_assignments": [],
        "statistics": {"runtime_seconds": 0.0, "candidate_assignments_examined": 0, "pruned_assignments": 0, "variable_order": [], "assignment_count": 0},
        "provenance": {"semantics_version": SEMANTICS_VERSION, "reference_annotations_used_as_inference_input": False, "calibration_status": calibration_status, "notes": reason},
    }


def prediction_metrics(rows: list[dict[str, Any]], gold: list[bool]) -> dict[str, Any]:
    if len(rows) != len(gold):
        raise ValueError("row/gold length mismatch")
    tp = fp = tn = fn = abstained_positive = abstained_negative = 0
    status_counts = defaultdict(int)
    runtime = []
    for row, label in zip(rows, gold):
        status = row.get("status", "UNKNOWN")
        status_counts[status] += 1
        runtime.append(float(row.get("statistics", {}).get("runtime_seconds", 0.0)))
        if status == "SAT":
            if label: tp += 1
            else: fp += 1
        elif status == "UNSAT":
            if label: fn += 1
            else: tn += 1
        else:
            if label: abstained_positive += 1
            else: abstained_negative += 1
    decided = tp + fp + tn + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "total_pairs": len(rows),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "abstained_positive": abstained_positive,
        "abstained_negative": abstained_negative,
        "decided_pairs": decided,
        "execution_coverage": decided / len(rows) if rows else 0.0,
        "abstention_rate": (len(rows) - decided) / len(rows) if rows else 0.0,
        "precision_on_decided": precision,
        "recall_on_decided": recall,
        "f1_on_decided": f1,
        "status_counts": dict(sorted(status_counts.items())),
        "mean_runtime_seconds": statistics.mean(runtime) if runtime else None,
        "p95_runtime_seconds": sorted(runtime)[min(len(runtime) - 1, int(math.ceil(len(runtime) * 0.95)) - 1)] if runtime else None,
    }


def category_metrics(rows: list[dict[str, Any]], gold: list[bool], categories: list[str]) -> dict[str, Any]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, category in enumerate(categories):
        grouped[category].append(index)
    return {category: prediction_metrics([rows[index] for index in indices], [gold[index] for index in indices]) for category, indices in sorted(grouped.items())}


def graph_worlds(annotations: list[dict[str, Any]], predicted_graphs: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    oracle: dict[str, dict[str, Any]] = {}
    predicted: dict[str, dict[str, Any]] = {}
    for annotation in annotations:
        oracle_graph = build_oracle_graph(annotation)
        oracle_events = [{"event_id": node["event_id"], "event_class": node["event_class"], "start_seconds": node["start_seconds"], "end_seconds": node["end_seconds"]} for node in oracle_graph["nodes"]]
        oracle[annotation["audio_id"]] = hard_world_from_events(oracle_events, known_complete=True)
    for graph in predicted_graphs:
        predicted_events = [{"event_id": node["event_id"], "event_class": node["event_class"], "start_seconds": node["start_seconds"], "end_seconds": node["end_seconds"]} for node in graph.get("nodes", [])]
        predicted[graph["audio_id"]] = hard_world_from_events(predicted_events, known_complete=False)
    return oracle, predicted


def load_reference_queries(queries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    records = {record["query_id"]: record for record in jsonl_read(COMP_ROOT / "query_families.jsonl") if record.get("split") == "development"}
    if set(records) != {query["query_id"] for query in queries}:
        raise ValueError("development reference query manifest mismatch")
    if any("logical_form" not in records[query["query_id"]] for query in queries):
        raise ValueError("reference logical form missing")
    return records


def parse_predictions(queries: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    forms: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    for query in queries:
        try:
            parsed = parse_query(query["query_text"])
            form = parsed.get("logical_form") or parsed.get("candidate_logical_form")
            if form is None or parsed.get("status") != "SUPPORTED":
                failures.append({"query_id": query["query_id"], "status": parsed.get("status"), "ambiguities": parsed.get("ambiguities", []), "unsupported": parsed.get("unsupported_concepts", [])})
            else:
                forms[query["query_id"]] = form
        except Exception as exc:  # pragma: no cover
            failures.append({"query_id": query["query_id"], "status": "ERROR", "reason": str(exc)})
    return forms, failures


def evaluate_pairs(forms: dict[str, dict[str, Any]], queries: list[dict[str, Any]], clip_ids: list[str], worlds: dict[str, dict[str, Any]], *, calibration_status: str, missing_form_status: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    rows = []
    for query in queries:
        form = forms.get(query["query_id"])
        for audio_id in clip_ids:
            if form is None:
                result = copy.deepcopy(missing_form_status or unknown_result("AMBIGUOUS", "TCSP did not return a supported logical form", calibration_status))
            else:
                result = solve_query_world(form, worlds[audio_id], algorithm="structured_pruning", calibration_status=calibration_status)
            rows.append({"query_id": query["query_id"], "audio_id": audio_id, "reasoning_category": query["reasoning_category"], **result})
    return rows


def evaluate_algorithm_pairs(forms: dict[str, dict[str, Any]], queries: list[dict[str, Any]], clip_ids: list[str], worlds: dict[str, dict[str, Any]], algorithm: str, *, calibration_status: str, missing_form_status: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    rows = []
    for query in queries:
        form = forms.get(query["query_id"])
        for audio_id in clip_ids:
            result = copy.deepcopy(missing_form_status or unknown_result("AMBIGUOUS", "TCSP did not return a supported logical form", calibration_status)) if form is None else solve_query_world(form, worlds[audio_id], algorithm=algorithm, calibration_status=calibration_status)
            rows.append({"query_id": query["query_id"], "audio_id": audio_id, "reasoning_category": query["reasoning_category"], **result})
    return rows


def remove_distinctness(form: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(form)
    for variable in result.get("variables", []):
        variable["distinct_from"] = []
    return result


def remove_temporal_constraints(form: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(form)
    result["predicates"] = [predicate for predicate in result.get("predicates", []) if predicate.get("op") not in RELATION_OPERATORS]
    return result


def evaluate_ablation(forms: dict[str, dict[str, Any]], queries: list[dict[str, Any]], clip_ids: list[str], worlds: dict[str, dict[str, Any]], variant: str) -> list[dict[str, Any]]:
    rows = []
    for query in queries:
        form = forms.get(query["query_id"])
        if form is None:
            modified = None
        elif variant == "distinctness_removed":
            modified = remove_distinctness(form)
        elif variant == "shared_binding_relaxed":
            modified = logical_form_with_aliases(form)
        elif variant == "temporal_constraints_removed":
            modified = remove_temporal_constraints(form)
        else:
            raise ValueError(variant)
        for audio_id in clip_ids:
            result = unknown_result("AMBIGUOUS", "ablation unavailable because predicted TCSP form was ambiguous") if modified is None else solve_query_world(modified, worlds[audio_id], algorithm="structured_pruning", calibration_status="oracle_diagnostic")
            rows.append({"query_id": query["query_id"], "audio_id": audio_id, "reasoning_category": query["reasoning_category"], **result})
    return rows


def ablation_metrics(rows: list[dict[str, Any]], gold: list[bool]) -> dict[str, Any]:
    return prediction_metrics(rows, gold)


def run(output_root: Path = OUTPUT_ROOT) -> dict[str, Any]:
    clips, queries, _ = load_development_inputs()
    if len(clips) != 100 or len(queries) != 300 or any(item.get("split") != "development" for item in clips + queries):
        raise ValueError("Phase 5D requires only 100 development clips and 300 development queries")
    annotations = load_development_annotations({clip["audio_id"] for clip in clips})
    if not PRIMARY_GRAPH_PATH.exists():
        raise RuntimeError("frame_mn10 predicted graph cache is missing; run Phase 5A-R2 first")
    predicted_graphs = jsonl_read(PRIMARY_GRAPH_PATH)
    clip_ids = [clip["audio_id"] for clip in clips]
    oracle_worlds, predicted_worlds = graph_worlds(annotations, predicted_graphs)
    reference_queries = load_reference_queries(queries)
    predicted_forms, parse_failures = parse_predictions(queries)

    # Configuration 1 is a semantic control: reference forms define both the
    # control execution and its gold labels. It is not a retrieval result.
    reference_forms = {query["query_id"]: reference_queries[query["query_id"]]["logical_form"] for query in queries}
    control_rows = evaluate_pairs(reference_forms, queries, clip_ids, oracle_worlds, calibration_status="oracle_diagnostic")
    gold = [bool(row["truth"]) for row in control_rows]
    config1_metrics = prediction_metrics(control_rows, gold)
    config1_categories = category_metrics(control_rows, gold, [row["reasoning_category"] for row in control_rows])

    # Configuration 2 isolates linguistic parsing from acoustic grounding.
    missing_parse = unknown_result("AMBIGUOUS", "TCSP query is ambiguous or unsupported", "oracle_diagnostic")
    config2_rows = evaluate_pairs(predicted_forms, queries, clip_ids, oracle_worlds, calibration_status="oracle_diagnostic", missing_form_status=missing_parse)
    config2_metrics = prediction_metrics(config2_rows, gold)
    config2_categories = category_metrics(config2_rows, gold, [row["reasoning_category"] for row in config2_rows])

    # Configuration 3 is the uncalibrated point-graph diagnostic.
    config3_rows = evaluate_pairs(predicted_forms, queries, clip_ids, predicted_worlds, calibration_status="uncalibrated_point_diagnostic", missing_form_status=unknown_result("AMBIGUOUS", "TCSP query is ambiguous or unsupported", "uncalibrated_point_diagnostic"))
    config3_metrics = prediction_metrics(config3_rows, gold)
    config3_categories = category_metrics(config3_rows, gold, [row["reasoning_category"] for row in config3_rows])

    baseline_comparison = {}
    for config_name, forms, worlds, calibration_status in [
        ("predicted_tcsp_oracle_graph", predicted_forms, oracle_worlds, "oracle_diagnostic"),
        ("predicted_tcsp_predicted_point_graph", predicted_forms, predicted_worlds, "uncalibrated_point_diagnostic"),
    ]:
        baseline_rows = {}
        for algorithm in ("structured_pruning", "no_structured_pruning", "exhaustive", "independent_constraints", "class_level_matching"):
            baseline_rows[algorithm] = evaluate_algorithm_pairs(forms, queries, clip_ids, worlds, algorithm, calibration_status=calibration_status, missing_form_status=unknown_result("AMBIGUOUS", "TCSP query is ambiguous or unsupported", calibration_status))
        reference = baseline_rows["exhaustive"]
        agreements = {}
        for algorithm, rows in baseline_rows.items():
            comparable = [(row, ref) for row, ref in zip(rows, reference) if row.get("truth") is not None and ref.get("truth") is not None]
            agreements[algorithm] = {
                "truth_agreement_with_exhaustive": sum(row["truth"] == ref["truth"] for row, ref in comparable) / len(comparable) if comparable else None,
                "false_positives_vs_exhaustive": sum(bool(row["truth"]) and not bool(ref["truth"]) for row, ref in comparable),
                "false_negatives_vs_exhaustive": sum((not bool(row["truth"])) and bool(ref["truth"]) for row, ref in comparable),
                "metrics_vs_control": prediction_metrics(rows, gold),
            }
        baseline_comparison[config_name] = agreements

    ablations = {}
    for variant in ("distinctness_removed", "shared_binding_relaxed", "temporal_constraints_removed"):
        rows = evaluate_ablation(predicted_forms, queries, clip_ids, oracle_worlds, variant)
        ablations[variant] = {"metrics_vs_control": ablation_metrics(rows, gold), "category_metrics": category_metrics(rows, gold, [row["reasoning_category"] for row in rows])}
    no_pruning_rows = evaluate_algorithm_pairs(predicted_forms, queries, clip_ids, oracle_worlds, "no_structured_pruning", calibration_status="oracle_diagnostic", missing_form_status=missing_parse)
    exhaustive_rows = evaluate_algorithm_pairs(predicted_forms, queries, clip_ids, oracle_worlds, "exhaustive", calibration_status="oracle_diagnostic", missing_form_status=missing_parse)
    ablations["arc_consistency_pruning_removed"] = {
        "metrics_vs_control": prediction_metrics(no_pruning_rows, gold),
        "truth_agreement_with_exhaustive": sum(row["truth"] == ref["truth"] for row, ref in zip(no_pruning_rows, exhaustive_rows) if row.get("truth") is not None and ref.get("truth") is not None) / sum(row.get("truth") is not None and ref.get("truth") is not None for row, ref in zip(no_pruning_rows, exhaustive_rows)),
    }

    # Configuration 4 uses explicit synthetic calibrated distributions only.
    phase5b_examples = json.loads((PROJECT / "examples" / "phase5b_scp_tsag_examples.json").read_text(encoding="utf-8"))
    uncertainty_example = next(item for item in phase5b_examples["examples"] if item["example_id"] == "paired_boundary_residuals")
    synthetic_convergence = {}
    synthetic_correctness = {}
    for world_count in (128, 512, 1024):
        worlds = sample_worlds(uncertainty_example["graph"], world_count, seed=20260211)
        estimate = estimate_joint(uncertainty_example["query"], worlds)
        exhaustive_truths = [bool(_evaluate_world(uncertainty_example["query"], world)["truth"]) for world in worlds]
        solver_truths = [bool(row["truth"]) for row in estimate["solver_rows"]]
        synthetic_convergence[str(world_count)] = {key: value for key, value in estimate.items() if key != "solver_rows"}
        synthetic_correctness[str(world_count)] = {"solver_matches_reference": solver_truths == exhaustive_truths, "mismatch_count": sum(left != right for left, right in zip(solver_truths, exhaustive_truths))}

    # Error attribution is kept diagnostic and never relabelled as retrieval.
    tcsp_error_pairs = sum(row["truth"] != control["truth"] for row, control in zip(config2_rows, control_rows) if row["truth"] is not None)
    tcsp_abstentions = sum(row["truth"] is None for row in config2_rows)
    acoustic_unknown_pairs = sum(row["status"] == "UNKNOWN_PRESENCE" for row in config3_rows)
    acoustic_decision_delta = sum(row["truth"] != linguistic["truth"] for row, linguistic in zip(config3_rows, config2_rows) if row["truth"] is not None and linguistic["truth"] is not None)
    reasoning_mismatches = sum(row["truth"] != exhaustive["truth"] for row, exhaustive in zip(config2_rows, exhaustive_rows) if row["truth"] is not None and exhaustive["truth"] is not None)

    summary = {
        "schema_version": "audioquest.phase5d.integrated.v1",
        "status": "DEVELOPMENT_ONLY_INTEGRATED_EVALUATION_COMPLETE",
        "normative_reference": "docs/RRD.pdf",
        "scope": {"split": "development", "clip_count": 100, "query_count": 300, "query_clip_pairs": len(control_rows), "heldout_accessed": False, "qrels_used": False, "benchmark_frozen": False, "ses_implemented": False},
        "configuration_1_reference_lf_oracle_graph": {"role": "semantic_correctness_control_only", "metrics": config1_metrics, "category_metrics": config1_categories, "positive_control_count": sum(gold)},
        "configuration_2_predicted_tcsp_oracle_graph": {"role": "linguistic_parsing_isolation", "metrics": config2_metrics, "category_metrics": config2_categories, "parser_failures": parse_failures},
        "configuration_3_predicted_tcsp_predicted_point_graph": {"role": "uncalibrated_end_to_end_diagnostic", "metrics": config3_metrics, "category_metrics": config3_categories, "calibration_unavailable_is_explicit": True, "no_probability_claim": True},
        "configuration_4_synthetic_calibrated_fixtures": {"role": "probabilistic_reasoning_correctness_only", "synthetic_only": True, "convergence": synthetic_convergence, "solver_vs_exhaustive": synthetic_correctness},
        "solver_comparison": baseline_comparison,
        "ablations": ablations,
        "error_attribution": {"tcsp_parse_mismatch_pairs_vs_control": tcsp_error_pairs, "tcsp_abstention_pairs": tcsp_abstentions, "acoustic_unknown_presence_pairs": acoustic_unknown_pairs, "acoustic_decision_delta_pairs_where_decided": acoustic_decision_delta, "reasoning_mismatch_pairs_structured_vs_exhaustive": reasoning_mismatches, "interpretation": "Counts are component diagnostics on development query-clip pairs, not end-to-end retrieval superiority claims."},
        "calibration_readiness_checklist": {
            "source_group_isolated_calibration_split": False,
            "two_independent_human_reviewers_and_adjudication": False,
            "event_identity_onset_offset_incidental_review": False,
            "classwise_existence_calibration_with_no_proposal_cases": False,
            "paired_boundary_residual_distributions": False,
            "D01_coherent_presence_residual_model": False,
            "D05_ontology_matching_threshold_approval": False,
            "reliability_brier_and_interval_coverage_reported": False,
            "calibration_identifier_and_model_hash_registered": False,
            "ready_for_probabilistic_production_execution": False,
            "required_next_evidence": "Human-adjudicated, source-group-isolated calibration data with proposal matches, no-proposal negatives, paired interval residuals, coherent class presence states, reliability/Brier analysis and explicit D01/D05 approval."
        },
        "limitations": [
            "Configuration 1 is a semantic control and not evidence of retrieval superiority.",
            "Configuration 3 abstentions are not counted as false negatives; unknown presence remains explicit.",
            "Configuration 4 uses synthetic calibrated distributions and does not validate detector calibration.",
            "Human verification is incomplete and the benchmark remains provisional.",
            "SES, held-out evaluation and Phase 5D follow-on work are out of scope."
        ]
    }
    output_root.mkdir(parents=True, exist_ok=True)
    json_dump(summary, output_root / "phase5d_integrated_summary.json")
    jsonl_dump(control_rows + config2_rows + config3_rows, output_root / "phase5d_query_clip_results.jsonl")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5D integrated development-only SC-P-TSAG evaluation")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    print(json.dumps(run(args.output_root), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
