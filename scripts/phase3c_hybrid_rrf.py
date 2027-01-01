"""Development-only hybrid retrieval and Reciprocal Rank Fusion.

Phase 3C consumes only Phase 3A/3B local caches and the stripped development
loader. It never loads a model, audio waveform, event annotation, recipe, or
logical form. Full source rankings are reconstructed from cached embeddings and
the cached AST tag text so that RRF candidate budgets 20/50/100 are possible
without rerunning inference.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    from scripts.phase2_common import jsonl_read
    from scripts.phase3a_clap_baseline import PROJECT, evaluate_rankings, load_development_inputs, rank_indices
    from scripts.phase3b_audio_text_baselines import BM25Index, cache_key, json_dump, jsonl_dump
except ModuleNotFoundError:
    from phase2_common import jsonl_read
    from phase3a_clap_baseline import PROJECT, evaluate_rankings, load_development_inputs, rank_indices
    from phase3b_audio_text_baselines import BM25Index, cache_key, json_dump, jsonl_dump


DEFAULT_OUTPUT_ROOT = PROJECT / "tmp" / "phase3c_rrf"
PHASE3A_ROOT = PROJECT / "tmp" / "phase3a_clap"
PHASE3B_ROOT = PROJECT / "tmp" / "phase3b_audio_text"
TARGET_SPLIT = "development"
SCHEMA_VERSION = "audioquest.phase3c.rrf.v1"
BASELINE_RRF_K = 60
DEFAULT_BUDGETS = (20, 50, 100)
SENSITIVITY_RRF_K = (30, 60, 100)
VIEW_ORDER = ("clap_whole", "clap_window", "bm25", "dense")
VIEW_LABELS = {
    "clap_whole": "CLAP whole clip",
    "clap_window": "CLAP window max",
    "bm25": "AST tags BM25",
    "dense": "AST tags MiniLM dense",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_cached_top10(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        raise FileNotFoundError(f"Required cached ranking is missing: {path}")
    records = jsonl_read(path)
    result: dict[str, list[str]] = {}
    for record in records:
        query_id = record["query_id"]
        result[query_id] = [item["audio_id"] for item in record["top_results"]]
    return result


def validate_rankings(
    source_name: str,
    full_rankings: dict[str, list[str]],
    cached_top10: dict[str, list[str]],
    query_ids: list[str],
) -> None:
    if set(full_rankings) != set(query_ids) or set(cached_top10) != set(query_ids):
        raise ValueError(f"{source_name} does not contain exactly the 300 development queries")
    mismatches = [query_id for query_id in query_ids if full_rankings[query_id][:10] != cached_top10[query_id][:10]]
    if mismatches:
        raise ValueError(f"{source_name} cached top-10 mismatch for {len(mismatches)} queries; refusing fusion")


def rankings_from_scores(scores: np.ndarray, queries: list[dict[str, Any]], candidate_ids: list[str]) -> dict[str, list[str]]:
    return {
        query["query_id"]: [candidate_ids[index] for index in rank_indices(scores[row], candidate_ids)]
        for row, query in enumerate(queries)
    }


def window_max_scores(text_embeddings: np.ndarray, window_embeddings: np.ndarray, window_index: list[dict[str, Any]], candidate_ids: list[str]) -> np.ndarray:
    scores = np.full((len(text_embeddings), len(candidate_ids)), -np.inf, dtype=np.float32)
    candidate_columns = {audio_id: index for index, audio_id in enumerate(candidate_ids)}
    window_scores = text_embeddings @ window_embeddings.T
    for window_column, record in enumerate(window_index):
        candidate_column = candidate_columns[record["audio_id"]]
        scores[:, candidate_column] = np.maximum(scores[:, candidate_column], window_scores[:, window_column])
    return scores


def load_source_rankings(
    clips: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    candidate_ids: list[str],
    output_root: Path,
) -> tuple[dict[str, dict[str, list[str]]], dict[str, Any]]:
    query_ids = [query["query_id"] for query in queries]
    started = time.perf_counter()
    whole_embeddings = np.load(PHASE3A_ROOT / "whole_audio_embeddings.npy")
    text_embeddings = np.load(PHASE3A_ROOT / "text_embeddings.npy")
    window_embeddings = np.load(PHASE3A_ROOT / "window_audio_embeddings.npy")
    window_index = jsonl_read(PHASE3A_ROOT / "window_index.jsonl")
    if whole_embeddings.shape[0] != len(candidate_ids) or text_embeddings.shape[0] != len(queries):
        raise ValueError("Phase 3A cache dimensions do not match development inputs")
    whole_scores = text_embeddings @ whole_embeddings.T
    window_scores = window_max_scores(text_embeddings, window_embeddings, window_index, candidate_ids)
    descriptions = {record["audio_id"]: record["description"] for record in jsonl_read(PHASE3B_ROOT / "audio_text_cache.jsonl")}
    if set(descriptions) != set(candidate_ids):
        raise ValueError("AST description cache does not match development candidates")
    documents = [descriptions[audio_id] for audio_id in candidate_ids]
    bm25 = BM25Index(documents)
    bm25_scores = np.asarray([bm25.score(query["query_text"]) for query in queries], dtype=np.float32)
    description_embeddings = np.load(PHASE3B_ROOT / "description_embeddings.npy")
    query_embeddings = np.load(PHASE3B_ROOT / "query_embeddings.npy")
    if description_embeddings.shape[0] != len(candidate_ids) or query_embeddings.shape[0] != len(queries):
        raise ValueError("Phase 3B cache dimensions do not match development inputs")
    dense_scores = query_embeddings @ description_embeddings.T
    matrices = {
        "clap_whole": whole_scores,
        "clap_window": window_scores,
        "bm25": bm25_scores,
        "dense": dense_scores,
    }
    rankings: dict[str, dict[str, list[str]]] = {}
    for view, matrix in matrices.items():
        full = rankings_from_scores(matrix, queries, candidate_ids)
        cached_path = {
            "clap_whole": PHASE3A_ROOT / "rankings_whole_clip.jsonl",
            "clap_window": PHASE3A_ROOT / "rankings_window_max.jsonl",
            "bm25": PHASE3B_ROOT / "rankings_bm25.jsonl",
            "dense": PHASE3B_ROOT / "rankings_dense.jsonl",
        }[view]
        validate_rankings(view, full, load_cached_top10(cached_path), query_ids)
        rankings[view] = full
    timing = {
        "source_ranking_reconstruction_seconds": time.perf_counter() - started,
        "model_inference_rerun": False,
        "cache_files": {
            "clap_whole": "tmp/phase3a_clap/whole_audio_embeddings.npy",
            "clap_window": "tmp/phase3a_clap/window_audio_embeddings.npy",
            "bm25": "tmp/phase3b_audio_text/audio_text_cache.jsonl",
            "dense": "tmp/phase3b_audio_text/description_embeddings.npy",
        },
        "top10_consistency_checked": True,
    }
    json_dump(timing, output_root / "source_cache_audit.json")
    return rankings, timing


def rrf_scores(source_rankings: dict[str, dict[str, list[str]]], query_id: str, views: tuple[str, ...], depth: int, rrf_k: int) -> dict[str, float]:
    scores: defaultdict[str, float] = defaultdict(float)
    for view in views:
        ranked = source_rankings[view][query_id]
        for rank, audio_id in enumerate(ranked[:depth], start=1):
            scores[audio_id] += 1.0 / (rrf_k + rank)
    return dict(scores)


def fused_score_matrix(
    source_rankings: dict[str, dict[str, list[str]]],
    queries: list[dict[str, Any]],
    candidate_ids: list[str],
    views: tuple[str, ...],
    depth: int,
    rrf_k: int,
) -> np.ndarray:
    candidate_columns = {audio_id: index for index, audio_id in enumerate(candidate_ids)}
    matrix = np.full((len(queries), len(candidate_ids)), -np.inf, dtype=np.float32)
    for row, query in enumerate(queries):
        for audio_id, score in rrf_scores(source_rankings, query["query_id"], views, depth, rrf_k).items():
            matrix[row, candidate_columns[audio_id]] = score
    return matrix


def combination_name(views: tuple[str, ...]) -> str:
    return "+".join(views)


def run_fusion(
    source_rankings: dict[str, dict[str, list[str]]],
    queries: list[dict[str, Any]],
    qrels: dict[str, set[str]],
    candidate_ids: list[str],
    output_root: Path,
    views: tuple[str, ...],
    depth: int,
    rrf_k: int,
    write_rankings: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    started = time.perf_counter()
    scores = fused_score_matrix(source_rankings, queries, candidate_ids, views, depth, rrf_k)
    fusion_seconds = time.perf_counter() - started
    metrics, results, failures = evaluate_rankings(queries, qrels, candidate_ids, scores, f"rrf_{combination_name(views)}_b{depth}_k{rrf_k}")
    metrics["fusion_runtime_seconds"] = fusion_seconds
    metrics["fusion_mean_query_latency_ms"] = fusion_seconds / len(queries) * 1000.0
    metrics["candidate_budget_per_view"] = depth
    metrics["rrf_k"] = rrf_k
    metrics["views"] = list(views)
    if write_rankings:
        stem = f"rankings_{combination_name(views)}_b{depth}_k{rrf_k}".replace("+", "_")
        jsonl_dump(results, output_root / f"{stem}.jsonl")
        jsonl_dump(failures, output_root / f"failure_examples_{stem}.jsonl")
    return metrics, results, failures


def source_metric_table() -> dict[str, Any]:
    phase3a = json.loads((PHASE3A_ROOT / "phase3a_summary.json").read_text(encoding="utf-8"))
    phase3b = json.loads((PHASE3B_ROOT / "phase3b_summary.json").read_text(encoding="utf-8"))
    return {
        "clap_whole": phase3a["baselines"]["whole_clip"],
        "clap_window": phase3a["baselines"]["window_max"],
        "bm25": phase3b["systems"]["bm25"]["metrics"],
        "dense": phase3b["systems"]["dense_sentence_embeddings"]["metrics"],
    }


def pairwise_agreement(
    source_rankings: dict[str, dict[str, list[str]]],
    queries: list[dict[str, Any]],
    qrels: dict[str, set[str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for left, right in itertools.combinations(VIEW_ORDER, 2):
        jaccards: list[float] = []
        correlations: list[float] = []
        union_recalls: list[float] = []
        left_recalls: list[float] = []
        right_recalls: list[float] = []
        for query in queries:
            query_id = query["query_id"]
            left_top = source_rankings[left][query_id][:10]
            right_top = source_rankings[right][query_id][:10]
            left_set, right_set = set(left_top), set(right_top)
            jaccards.append(len(left_set & right_set) / len(left_set | right_set))
            left_ranks = {audio_id: rank for rank, audio_id in enumerate(source_rankings[left][query_id], start=1)}
            right_ranks = {audio_id: rank for rank, audio_id in enumerate(source_rankings[right][query_id], start=1)}
            correlations.append(float(np.corrcoef([left_ranks[audio_id] for audio_id in sorted(left_ranks)], [right_ranks[audio_id] for audio_id in sorted(right_ranks)])[0, 1]))
            relevant = qrels[query_id]
            left_recalls.append(float(bool(left_set & relevant)))
            right_recalls.append(float(bool(right_set & relevant)))
            union_recalls.append(float(bool((left_set | right_set) & relevant)))
        rows.append(
            {
                "left": left,
                "right": right,
                "mean_top10_jaccard": float(np.mean(jaccards)),
                "mean_full_rank_spearman": float(np.mean(correlations)),
                "left_recall@10": float(np.mean(left_recalls)),
                "right_recall@10": float(np.mean(right_recalls)),
                "union_recall@10": float(np.mean(union_recalls)),
                "complement_gain_vs_better": float(np.mean(union_recalls) - max(np.mean(left_recalls), np.mean(right_recalls))),
            }
        )
    return rows


def run_baseline(output_root: Path = DEFAULT_OUTPUT_ROOT, budgets: tuple[int, ...] = DEFAULT_BUDGETS) -> dict[str, Any]:
    if any(budget <= 0 or budget > 100 for budget in budgets):
        raise ValueError("candidate budgets must be between 1 and 100")
    clips, queries, qrels = load_development_inputs()
    candidate_ids = [clip["audio_id"] for clip in clips]
    if any(record["split"] != TARGET_SPLIT for record in clips + queries):
        raise ValueError("Phase 3C accepts development records only")
    output_root.mkdir(parents=True, exist_ok=True)
    source_rankings, cache_audit = load_source_rankings(clips, queries, candidate_ids, output_root)
    source_metrics = source_metric_table()
    combinations = [tuple(items) for size in range(1, len(VIEW_ORDER) + 1) for items in itertools.combinations(VIEW_ORDER, size)]
    rows: list[dict[str, Any]] = []
    primary_failures: list[dict[str, Any]] = []
    for views in combinations:
        for budget in budgets:
            metrics, _, failures = run_fusion(
                source_rankings, queries, qrels, candidate_ids, output_root, views, budget, BASELINE_RRF_K,
                write_rankings=(views == VIEW_ORDER and budget == 50),
            )
            rows.append(metrics)
            if views == VIEW_ORDER and budget == 50:
                primary_failures = failures
    sensitivity: list[dict[str, Any]] = []
    # These are registered diagnostics only; no setting is selected from them.
    for budget in budgets:
        metrics, _, _ = run_fusion(source_rankings, queries, qrels, candidate_ids, output_root, VIEW_ORDER, budget, BASELINE_RRF_K)
        sensitivity.append({"experiment": "four_way_budget_sensitivity", **metrics})
    for rrf_k in SENSITIVITY_RRF_K:
        metrics, _, _ = run_fusion(source_rankings, queries, qrels, candidate_ids, output_root, VIEW_ORDER, 50, rrf_k)
        sensitivity.append({"experiment": "four_way_rrf_k_sensitivity", **metrics})
    json_dump(sensitivity, output_root / "parameter_sensitivity.json")
    jsonl_dump(primary_failures, output_root / "failure_examples_four_way_b50_k60.jsonl")
    agreement = pairwise_agreement(source_rankings, queries, qrels)
    json_dump(agreement, output_root / "ranking_agreement.json")
    json_dump(rows, output_root / "fusion_results.json")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "created_at": now(),
        "status": "DEVELOPMENT_ONLY_HYBRID_RRF_COMPLETE_PENDING_HUMAN_REVIEW",
        "normative_reference": "docs/RRD.pdf",
        "development_only_policy": {
            "split": TARGET_SPLIT,
            "clip_count": len(clips),
            "query_count": len(queries),
            "qrel_query_candidate_pairs": len(clips) * len(queries),
            "calibration_accessed_as_model_input": False,
            "validation_accessed_as_model_input": False,
            "test_accessed_as_model_input": False,
            "event_annotations_used_in_scoring": False,
            "logical_forms_used_in_scoring": False,
            "model_inference_rerun": False,
            "benchmark_frozen": False,
        },
        "rrf_policy": {
            "baseline_rrf_k": BASELINE_RRF_K,
            "candidate_budgets_per_view": list(budgets),
            "primary_budget": 50,
            "missing_result_handling": "missing list entries contribute zero; fused candidates are the union of returned entries",
            "source_tie_break": "descending source score, then audio_id ascending; inherited from Phase 3A/3B ranking code",
            "fusion_tie_break": "descending RRF score, then audio_id ascending",
            "rank_origin": 1,
            "final_hyperparameter_selection": "none; k=60 and the registered budgets are reported as predefined diagnostics",
        },
        "views": {view: VIEW_LABELS[view] for view in VIEW_ORDER},
        "source_cache_audit": cache_audit,
        "source_metrics": source_metrics,
        "primary_results": [row for row in rows if row["candidate_budget_per_view"] == 50],
        "parameter_sensitivity": sensitivity,
        "ranking_agreement": agreement,
        "artifacts": {
            "fusion_results": str((output_root / "fusion_results.json").as_posix()),
            "ranking_agreement": str((output_root / "ranking_agreement.json").as_posix()),
            "parameter_sensitivity": str((output_root / "parameter_sensitivity.json").as_posix()),
            "primary_rankings": str((output_root / "rankings_clap_whole_clap_window_bm25_dense_b50_k60.jsonl").as_posix()),
            "failure_examples": str((output_root / "failure_examples_four_way_b50_k60.jsonl").as_posix()),
        },
        "limitations": [
            "RRF combines retrieval rankings and does not enforce RRD temporal, negation, duration, or shared-event binding semantics.",
            "Results use provisional development qrels and are not final research results.",
            "No development-only parameter setting is promoted to a final hyperparameter; calibration remains the intended selection gate.",
            "Human verification is pending and the benchmark is not frozen.",
        ],
    }
    json_dump(summary, output_root / "phase3c_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run development-only cached hybrid RRF retrieval")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS))
    args = parser.parse_args()
    print(json.dumps(run_baseline(output_root=args.output_root, budgets=tuple(args.budgets)), indent=2))


if __name__ == "__main__":
    main()
