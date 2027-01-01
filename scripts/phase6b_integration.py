"""Phase 6B development-only end-to-end AudioQuest retrieval integration.

This module connects the cached Phase 3C RRF candidate set to the TCSP parser,
predicted frame_mn10 point graphs, the SC-P-TSAG point-graph diagnostic and the
Phase 6A SES interface.  It deliberately keeps the production path abstaining:
frame_mn10 has no approved calibrated existence, identity or boundary model,
so no J value or combined score is fabricated for real development searches.

Synthetic calibrated fixtures are accepted by ``rank_candidates`` solely for
mathematical integration tests.  They are not benchmark data and do not select
alpha or any production ranking policy.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

try:
    from jsonschema import Draft7Validator
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("Phase 6B requires jsonschema") from exc

try:
    from scripts.phase2_common import jsonl_read
    from scripts.phase3a_clap_baseline import PROJECT, load_development_inputs
    from scripts.phase3c_hybrid_rrf import (
        BASELINE_RRF_K,
        DEFAULT_OUTPUT_ROOT as PHASE3C_OUTPUT_ROOT,
        VIEW_ORDER,
        load_source_rankings,
        rrf_scores,
    )
    from scripts.phase4c_tcsp import parse_query
    from scripts.phase5b_scp_tsag import hard_world_from_events
    from scripts.phase5c_scp_tsag_solver import solve_query_world
    from scripts.phase6a_ses import fallback_ses, rank_with_ses, validate_ses
except ModuleNotFoundError:  # pragma: no cover
    from phase2_common import jsonl_read
    from phase3a_clap_baseline import PROJECT, load_development_inputs
    from phase3c_hybrid_rrf import BASELINE_RRF_K, DEFAULT_OUTPUT_ROOT as PHASE3C_OUTPUT_ROOT, VIEW_ORDER, load_source_rankings, rrf_scores
    from phase4c_tcsp import parse_query
    from phase5b_scp_tsag import hard_world_from_events
    from phase5c_scp_tsag_solver import solve_query_world
    from phase6a_ses import fallback_ses, rank_with_ses, validate_ses


SCHEMA_VERSION = "audioquest.search.v1"
PHASE3C_SCHEMA_VERSION = "audioquest.phase3c.rrf.v1"
TARGET_SPLIT = "development"
PRIMARY_CANDIDATE_BUDGET = 50
PRIMARY_RRF_K = BASELINE_RRF_K
FRAME_GRAPH_PATH = PROJECT / "tmp" / "phase5a_r2_frame_mn10" / "frame_mn10_graphs_score_0.20.jsonl"
SCHEMA_PATH = PROJECT / "schemas" / "audioquest_search_v1.schema.json"
DEFAULT_OUTPUT_ROOT = PROJECT / "tmp" / "phase6b_integration"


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


def load_predicted_graphs(path: Path = FRAME_GRAPH_PATH) -> dict[str, dict[str, Any]]:
    """Load only predicted acoustic graphs; reference annotations are excluded."""

    if not path.exists():
        raise FileNotFoundError(f"frame_mn10 graph cache is missing: {path}")
    graphs = {record["audio_id"]: record for record in jsonl_read(path)}
    if not graphs:
        raise ValueError("frame_mn10 graph cache is empty")
    for graph in graphs.values():
        if graph.get("split") != TARGET_SPLIT:
            raise ValueError("Phase 6B graph cache contains a non-development graph")
        if graph.get("provenance", {}).get("reference_annotations_used_as_model_input"):
            raise ValueError("refusing graph cache that used reference annotations as input")
    return graphs


def _ordered_candidates(
    source_rankings: dict[str, dict[str, list[str]]],
    query_id: str,
    views: tuple[str, ...],
    candidate_budget: int,
    rrf_k: int,
) -> list[dict[str, Any]]:
    if candidate_budget <= 0:
        raise ValueError("candidate_budget must be positive")
    scores = rrf_scores(source_rankings, query_id, views, candidate_budget, rrf_k)
    # This is the Phase 3C tie policy: descending RRF score, then audio_id.
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [
        {"audio_id": audio_id, "retrieval_score": float(score), "baseline_rank": rank}
        for rank, (audio_id, score) in enumerate(ordered, start=1)
    ]


def _event_evidence(graph: dict[str, Any]) -> list[dict[str, Any]]:
    """Copy predicted event evidence without converting scores to probabilities."""

    evidence = []
    for node in graph.get("nodes", []):
        evidence.append(
            {
                "event_id": node.get("event_id"),
                "event_class": node.get("event_class"),
                "start_seconds": node.get("start_seconds"),
                "end_seconds": node.get("end_seconds"),
                "duration_seconds": node.get("duration_seconds"),
                "source_label": node.get("source_label"),
                "raw_score": node.get("raw_score"),
                "confidence": node.get("confidence"),
                "uncertainty": node.get("uncertainty"),
                "evidence_status": "predicted_point_event_uncalibrated",
            }
        )
    return evidence


def _constraint_evidence(form: dict[str, Any] | None, solver: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not form:
        return []
    rows = []
    solver_status = solver.get("status") if solver else "not_executed"
    solver_truth = solver.get("truth") if solver else None
    for index, predicate in enumerate(form.get("predicates", [])):
        rows.append(
            {
                "predicate_index": index,
                "operator": predicate.get("op"),
                "arguments": {key: value for key, value in predicate.items() if key in {"x", "y", "class"}},
                "solver_status": solver_status,
                "solver_truth": solver_truth,
                "evidence_status": "uncalibrated_point_graph_diagnostic",
                "calibrated_probability": None,
            }
        )
    return rows


def _abstaining_ses(form: dict[str, Any], query_id: str, audio_id: str, reason: str, parser_status: str) -> dict[str, Any]:
    ses = fallback_ses(
        form,
        query_id=query_id,
        audio_id=audio_id,
        detector_source="frame_mn10",
        reason=reason,
    )
    if parser_status in {"AMBIGUOUS", "UNSUPPORTED"}:
        ses["status"] = parser_status
        ses["fallback"]["reason"] = reason
        ses["U"]["limitations"].append(f"TCSP parser status: {parser_status}")
    validate_ses(ses)
    return ses


def _candidate_reasoning(
    form: dict[str, Any] | None,
    parser_status: str,
    query_id: str,
    audio_id: str,
    graph: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run point-graph SC-P-TSAG diagnostics and return SES plus explanation."""

    if form is None:
        ses = _abstaining_ses({}, query_id, audio_id, "query has no executable logical form", parser_status)
        return ses, {"status": parser_status, "solver_status": "not_executed", "witness_assignments": []}
    predicted_events = []
    if graph:
        predicted_events = [
            {
                "event_id": node["event_id"],
                "event_class": node["event_class"],
                "start_seconds": node["start_seconds"],
                "end_seconds": node["end_seconds"],
            }
            for node in graph.get("nodes", [])
        ]
    point_world = hard_world_from_events(predicted_events, known_complete=False)
    if parser_status == "SUPPORTED":
        solver = solve_query_world(
            form,
            point_world,
            algorithm="structured_pruning",
            calibration_status="uncalibrated_point_diagnostic",
        )
    else:
        solver = None
    ses = _abstaining_ses(
        form,
        query_id,
        audio_id,
        "frame_mn10 existence, identity and boundary distributions are uncalibrated; SC-P-TSAG result is diagnostic only",
        parser_status,
    )
    explanation = {
        "status": parser_status,
        "solver_status": solver.get("status") if solver else "not_executed",
        "solver_truth": solver.get("truth") if solver else None,
        "witness_assignments": solver.get("witness_assignments", []) if solver else [],
        "solver_algorithm": solver.get("algorithm") if solver else None,
        "solver_provenance": solver.get("provenance") if solver else None,
        "event_evidence": _event_evidence(graph or {}),
        "constraint_evidence": _constraint_evidence(form, solver),
        "counterfactual_evidence": {
            "status": "not_scored_calibration_unavailable",
            "original_and_counterfactual_not_compared": True,
        },
        "uncertainty": {
            "status": "uncalibrated_abstention",
            "detector_source": "frame_mn10",
            "presence_state": (graph or {}).get("presence_state", {}).get("status", "missing_graph"),
            "detector_failure_is_not_absence": True,
        },
    }
    return ses, explanation


def rank_candidates(candidates: list[dict[str, Any]], *, alpha: float | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply SES ranking only when every candidate has comparable calibrated J.

    ``alpha`` is always an explicit development-only argument.  With no alpha,
    or with any missing/abstaining J, the baseline ordering is returned exactly
    and every combined score is null.  This prevents incompatible calibrated and
    fallback scores from being compared in one list.
    """

    ordered_baseline = sorted(candidates, key=lambda item: (int(item["baseline_rank"]), item["audio_id"]))
    calibrated = all(
        item.get("ses", {}).get("status") == "EXECUTED"
        and item.get("ses", {}).get("J", {}).get("probability") is not None
        and item.get("normalized_similarity") is not None
        for item in ordered_baseline
    )
    valid_alpha = alpha is not None and 0.0 <= float(alpha) <= 1.0
    if not calibrated or not valid_alpha:
        reason = "calibrated SES unavailable for at least one candidate" if not calibrated else "alpha not supplied; no production value selected"
        output = []
        for item in ordered_baseline:
            row = dict(item)
            row["combined_score"] = None
            row["ranking_status"] = "ABSTAINED"
            row["alpha"] = None if alpha is None else float(alpha)
            row["alpha_status"] = "development_only_not_selected"
            output.append(row)
        return output, {
            "mode": "similarity_only_fallback",
            "combined_score": None,
            "alpha": None if alpha is None else float(alpha),
            "alpha_status": "development_only_not_selected",
            "fallback_reason": reason,
            "baseline_preserved": True,
            "calibrated_candidate_count": 0,
        }
    alpha_value = float(alpha)
    output = []
    for item in ordered_baseline:
        ses = item["ses"]
        # rank_with_ses is the single implementation of R = alpha*S+(1-alpha)*J.
        ranked = rank_with_ses(float(item["normalized_similarity"]), ses, alpha_value)
        row = dict(item)
        row.update({"combined_score": ranked["combined_score"], "ranking_status": ranked["status"], "alpha": alpha_value, "alpha_status": ranked["alpha_status"]})
        output.append(row)
    output.sort(key=lambda item: (-float(item["combined_score"]), item["audio_id"]))
    for rank, item in enumerate(output, start=1):
        item["rank"] = rank
    return output, {
        "mode": "ses_combined",
        "combined_score": "available",
        "alpha": alpha_value,
        "alpha_status": "development_only_not_selected",
        "fallback_reason": None,
        "baseline_preserved": False,
        "calibrated_candidate_count": len(output),
    }


def search_audio(
    query_text: str,
    *,
    query_id: str | None,
    source_rankings: dict[str, dict[str, list[str]]],
    graphs: dict[str, dict[str, Any]],
    candidate_budget: int = PRIMARY_CANDIDATE_BUDGET,
    rrf_k: int = PRIMARY_RRF_K,
    views: tuple[str, ...] = VIEW_ORDER,
    alpha: float | None = None,
) -> dict[str, Any]:
    """Run versioned development search from cached ranking views."""

    started = time.perf_counter()
    if not query_id or any(view not in source_rankings or query_id not in source_rankings[view] for view in views):
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "MISSING_RANKINGS",
            "query": {"query_id": query_id, "query_text": query_text, "parser_status": "NOT_RUN", "logical_form": None, "ambiguities": [], "unsupported_concepts": []},
            "retrieval": {"schema_version": PHASE3C_SCHEMA_VERSION, "views": list(views), "candidate_budget_per_view": candidate_budget, "rrf_k": rrf_k, "candidate_count": 0, "cache_only": True},
            "ranking": {"mode": "no_results", "combined_score": None, "alpha": None, "alpha_status": "development_only_not_selected", "fallback_reason": "cached development ranking is unavailable", "baseline_preserved": True, "calibrated_candidate_count": 0},
            "results": [],
            "provenance": {"created_at": now(), "split": TARGET_SPLIT, "latency_ms": (time.perf_counter() - started) * 1000.0},
        }
    parsed = parse_query(query_text)
    parser_status = str(parsed.get("status", "UNSUPPORTED"))
    form = parsed.get("logical_form") or parsed.get("candidate_logical_form")
    base = _ordered_candidates(source_rankings, query_id, views, candidate_budget, rrf_k)
    for item in base:
        graph = graphs.get(item["audio_id"])
        ses, explanation = _candidate_reasoning(form, parser_status, query_id, item["audio_id"], graph)
        item["ses"] = ses
        item["explanation"] = explanation
        item["normalized_similarity"] = None
        item["combined_score"] = None
    ranked, ranking = rank_candidates(base, alpha=alpha)
    results = []
    for rank, item in enumerate(ranked, start=1):
        results.append(
            {
                "rank": rank,
                "audio_id": item["audio_id"],
                "retrieval_score": item["retrieval_score"],
                "baseline_rank": item["baseline_rank"],
                "combined_score": item["combined_score"],
                "reasoning_status": item["explanation"]["solver_status"],
                "ses_status": item["ses"]["status"],
                "ses": item["ses"],
                "explanation": item["explanation"],
            }
        )
    status = parser_status if parser_status in {"AMBIGUOUS", "UNSUPPORTED"} else "OK"
    record = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "query": {
            "query_id": query_id,
            "query_text": query_text,
            "parser_status": parser_status,
            "logical_form": form,
            "ambiguities": parsed.get("ambiguities", []),
            "unsupported_concepts": parsed.get("unsupported_concepts", []),
        },
        "retrieval": {"schema_version": PHASE3C_SCHEMA_VERSION, "views": list(views), "candidate_budget_per_view": candidate_budget, "rrf_k": rrf_k, "candidate_count": len(results), "cache_only": True},
        "ranking": ranking,
        "results": results,
        "provenance": {
            "created_at": now(),
            "split": TARGET_SPLIT,
            "tcsp_reference_logical_form_used_as_input": False,
            "acoustic_reference_annotations_used_as_input": False,
            "detector_source": "frame_mn10",
            "calibration_status": "unavailable_abstention",
            "latency_ms": (time.perf_counter() - started) * 1000.0,
        },
    }
    validate_search(record)
    return record


def validate_search(record: dict[str, Any]) -> None:
    errors = sorted(Draft7Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))).iter_errors(record), key=lambda error: list(error.path))
    if errors:
        raise ValueError("invalid search record: " + "; ".join(error.message for error in errors[:3]))


def _load_rankings_for_development(output_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, list[str]]], dict[str, Any]]:
    clips, queries, _ = load_development_inputs()
    candidate_ids = [clip["audio_id"] for clip in clips]
    rankings, cache_audit = load_source_rankings(clips, queries, candidate_ids, PHASE3C_OUTPUT_ROOT)
    json_dump(cache_audit, output_root / "phase3_cache_audit.json")
    return clips, queries, rankings, cache_audit


def _synthetic_reranking_fixture() -> dict[str, Any]:
    """A non-benchmark fixture where structured evidence changes the order."""

    candidates = [
        {"audio_id": "synthetic-a", "baseline_rank": 1, "retrieval_score": 0.90, "normalized_similarity": 0.90, "ses": {"status": "EXECUTED", "J": {"probability": 0.10}}},
        {"audio_id": "synthetic-b", "baseline_rank": 2, "retrieval_score": 0.80, "normalized_similarity": 0.80, "ses": {"status": "EXECUTED", "J": {"probability": 0.95}}},
    ]
    ranked, policy = rank_candidates(candidates, alpha=0.40)
    return {
        "synthetic_only": True,
        "alpha": 0.40,
        "alpha_status": "development_only_not_selected",
        "before": [item["audio_id"] for item in candidates],
        "after": [item["audio_id"] for item in ranked],
        "combined_scores": {item["audio_id"]: item["combined_score"] for item in ranked},
        "policy": policy,
        "interpretation": "Calibrated SES evidence changes the order only in this synthetic fixture; no real development graph receives a combined score.",
    }


def run(output_root: Path = DEFAULT_OUTPUT_ROOT, *, candidate_budget: int = PRIMARY_CANDIDATE_BUDGET, rrf_k: int = PRIMARY_RRF_K, alpha: float | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    output_root.mkdir(parents=True, exist_ok=True)
    clips, queries, source_rankings, cache_audit = _load_rankings_for_development(output_root)
    graphs = load_predicted_graphs()
    if set(graphs) != {clip["audio_id"] for clip in clips}:
        raise ValueError("predicted graph cache does not match the 100 development clips")
    records = []
    ordering_consistent = 0
    parser_statuses: Counter[str] = Counter()
    solver_statuses: Counter[str] = Counter()
    ses_statuses: Counter[str] = Counter()
    latencies = []
    candidate_counts = []
    for query in queries:
        record = search_audio(
            query["query_text"],
            query_id=query["query_id"],
            source_rankings=source_rankings,
            graphs=graphs,
            candidate_budget=candidate_budget,
            rrf_k=rrf_k,
            alpha=alpha,
        )
        records.append(record)
        parser_statuses[record["query"]["parser_status"]] += 1
        ses_statuses.update(result["ses_status"] for result in record["results"])
        solver_statuses.update(result["reasoning_status"] for result in record["results"])
        latencies.append(float(record["provenance"]["latency_ms"]))
        candidate_counts.append(len(record["results"]))
        expected = [item["audio_id"] for item in _ordered_candidates(source_rankings, query["query_id"], VIEW_ORDER, candidate_budget, rrf_k)]
        actual = [item["audio_id"] for item in record["results"]]
        ordering_consistent += int(expected == actual)
    jsonl_dump(records, output_root / "search_records.jsonl")
    synthetic = _synthetic_reranking_fixture()
    json_dump(synthetic, output_root / "synthetic_reranking_fixture.json")
    fallback_count = sum(1 for record in records if record["ranking"]["mode"] == "similarity_only_fallback")
    result = {
        "schema_version": "audioquest.phase6b.integration.v1",
        "created_at": now(),
        "status": "DEVELOPMENT_ONLY_INTEGRATION_COMPLETE_PENDING_CALIBRATION_AND_HUMAN_REVIEW",
        "normative_reference": "docs/RRD.pdf",
        "development_only_policy": {
            "split": TARGET_SPLIT,
            "clip_count": len(clips),
            "query_count": len(queries),
            "candidate_budget_per_view": candidate_budget,
            "rrf_k": rrf_k,
            "views": list(VIEW_ORDER),
            "held_out_access": False,
            "reference_annotations_as_retrieval_input": False,
            "reference_logical_forms_as_parser_input": False,
        },
        "ranking_policy": {
            "rrd_formula": "R_rank = alpha*S(full_query,a) + (1-alpha)*J",
            "alpha": alpha,
            "alpha_status": "development_only_not_selected",
            "real_graph_policy": "similarity-only fallback whenever any candidate lacks comparable calibrated J",
            "combined_score_null_on_fallback": True,
            "tie_breaking": "baseline RRF rank, then audio_id ascending; combined synthetic scores use descending score, then audio_id ascending",
            "missing_result_handling": "union of per-view cached entries; missing view entries contribute zero RRF",
        },
        "coverage": {
            "queries_processed": len(records),
            "queries_by_parser_status": dict(parser_statuses),
            "candidate_results": sum(candidate_counts),
            "ses_statuses": dict(ses_statuses),
            "solver_statuses": dict(solver_statuses),
            "calibrated_execution_count": ses_statuses.get("EXECUTED", 0),
            "fallback_query_count": fallback_count,
            "fallback_frequency": fallback_count / len(records) if records else None,
            "execution_coverage": ses_statuses.get("EXECUTED", 0) / sum(candidate_counts) if candidate_counts and sum(candidate_counts) else None,
        },
        "consistency_and_runtime": {
            "baseline_order_consistent_queries": ordering_consistent,
            "baseline_order_consistency": ordering_consistent / len(records) if records else None,
            "total_runtime_seconds": time.perf_counter() - started,
            "mean_query_latency_ms": statistics.mean(latencies) if latencies else None,
            "p50_query_latency_ms": statistics.median(latencies) if latencies else None,
            "max_query_latency_ms": max(latencies) if latencies else None,
            "mean_candidate_count": statistics.mean(candidate_counts) if candidate_counts else None,
        },
        "cache_audit": cache_audit,
        "synthetic_fixture": synthetic,
        "artifacts": {
            "search_records_local": "tmp/phase6b_integration/search_records.jsonl",
            "synthetic_fixture_local": "tmp/phase6b_integration/synthetic_reranking_fixture.json",
            "shareable_report": "docs/PHASE_6B_REPORT.md",
        },
        "limitations": [
            "frame_mn10 graphs are point detections with uncalibrated existence, identity and boundary uncertainty; real SES J remains null",
            "no final alpha, candidate budget beyond the approved development baseline, or calibration policy is selected",
            "synthetic re-ranking is a mathematical interface test only and is not a benchmark result",
            "human review is pending and the benchmark is not frozen",
        ],
    }
    json_dump(result, output_root / "phase6b_summary.json")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6B development-only retrieval integration")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--candidate-budget", type=int, default=PRIMARY_CANDIDATE_BUDGET)
    parser.add_argument("--rrf-k", type=int, default=PRIMARY_RRF_K)
    parser.add_argument("--alpha", type=float, default=None, help="synthetic/development-only alpha; never selected as final")
    args = parser.parse_args()
    summary = run(args.output_root, candidate_budget=args.candidate_budget, rrf_k=args.rrf_k, alpha=args.alpha)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
