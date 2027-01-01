"""Development-only CLAP retrieval baseline for AudioQuest Phase 3A.

This module deliberately consumes only development audio, development query text
and development provisional qrels. It never reads event annotations, recipes,
calibration, validation or test records into model inputs, and it does not
implement TCSP, SC-P-TSAG or SES.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    from scripts.phase2_common import jsonl_read, read_audio, sha256_file
except ModuleNotFoundError:
    from phase2_common import jsonl_read, read_audio, sha256_file


PROJECT = Path(__file__).resolve().parents[1]
COMP_ROOT = PROJECT / "datasets" / "processed" / "audioquest_comp_pilot"
DEFAULT_OUTPUT_ROOT = PROJECT / "tmp" / "phase3a_clap"
DEFAULT_HF_CACHE = PROJECT / "tmp" / "hf_cache"
MODEL_ID = "laion/clap-htsat-unfused"
MODEL_LICENSE = "Apache-2.0"
MODEL_CARD_URL = "https://huggingface.co/laion/clap-htsat-unfused"
MODEL_REPO_URL = "https://github.com/LAION-AI/CLAP"
PAPER_URL = "https://arxiv.org/abs/2211.06687"
SCHEMA_VERSION = "audioquest.phase3a.clap.v1"
TARGET_SPLIT = "development"
DEFAULT_WINDOW_SECONDS = 5.0
DEFAULT_HOP_SECONDS = 2.5
DEFAULT_BATCH_SIZE = 2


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


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def cache_key(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def load_development_inputs() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, set[str]]]:
    """Return stripped development-only clip/query records and binary qrels.

    Event lists, composition recipes and logical forms are intentionally not
    copied into the returned records. Non-development qrel rows are discarded
    before they can reach ranking or metric code.
    """
    all_audio = jsonl_read(COMP_ROOT / "audio_annotations.jsonl")
    audio = [
        {
            "audio_id": record["audio_id"],
            "audio_path": record["audio_path"],
            "split": record["split"],
            "reasoning_category": record["reasoning_category"],
        }
        for record in all_audio
        if record.get("split") == TARGET_SPLIT
    ]
    if len(audio) != 100 or any(record["split"] != TARGET_SPLIT for record in audio):
        raise ValueError("Phase 3A requires exactly 100 development clips")
    audio_ids = {record["audio_id"] for record in audio}
    queries = [
        {
            "query_id": record["query_id"],
            "query_family_id": record["query_family_id"],
            "audio_id": record["audio_id"],
            "split": record["split"],
            "reasoning_category": record["reasoning_category"],
            "variant": record["variant"],
            "query_text": record["query_text"],
        }
        for record in jsonl_read(COMP_ROOT / "query_families.jsonl")
        if record.get("split") == TARGET_SPLIT
    ]
    if len(queries) != 300 or any(record["split"] != TARGET_SPLIT for record in queries):
        raise ValueError("Phase 3A requires exactly 300 development queries")
    query_ids = {record["query_id"] for record in queries}
    qrels: dict[str, set[str]] = defaultdict(set)
    seen_qrel_queries: set[str] = set()
    with (COMP_ROOT / "relevance_judgments.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record["query_id"] not in query_ids or record["audio_id"] not in audio_ids:
                continue
            if record.get("split") != TARGET_SPLIT:
                raise ValueError("A development retrieval candidate has a non-development qrel split")
            seen_qrel_queries.add(record["query_id"])
            qrels.setdefault(record["query_id"], set())
            if int(record["relevance"]) == 1:
                qrels[record["query_id"]].add(record["audio_id"])
    if seen_qrel_queries - query_ids or seen_qrel_queries != query_ids:
        missing = sorted(query_ids - seen_qrel_queries)
        raise ValueError(f"Missing development qrels for {len(missing)} queries")
    return sorted(audio, key=lambda record: record["audio_id"]), sorted(queries, key=lambda record: record["query_id"]), dict(qrels)


def load_runtime_libraries() -> tuple[Any, Any, Any, Any]:
    try:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor, ClapModel
    except ImportError as exc:
        raise RuntimeError("Phase 3A requires torch, transformers and huggingface-hub") from exc
    return torch, snapshot_download, AutoProcessor, ClapModel


def resolve_model(model_id: str, revision: str, hf_cache: Path) -> tuple[Path, dict[str, Any], Any, Any, Any]:
    torch, snapshot_download, AutoProcessor, ClapModel = load_runtime_libraries()
    hf_cache.mkdir(parents=True, exist_ok=True)
    snapshot_path = Path(
        snapshot_download(
            repo_id=model_id,
            revision=revision,
            cache_dir=str(hf_cache),
        )
    )
    processor = AutoProcessor.from_pretrained(snapshot_path, local_files_only=True)
    model = ClapModel.from_pretrained(snapshot_path, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    torch.set_grad_enabled(False)
    binary_files = sorted(
        path for path in snapshot_path.rglob("*") if path.is_file() and path.suffix.lower() in {".safetensors", ".bin", ".pt", ".pth"}
    )
    digest = hashlib.sha256()
    for path in binary_files:
        digest.update(path.name.encode("utf-8"))
        digest.update(sha256_file(path).encode("ascii"))
    sample_rate = int(getattr(getattr(processor, "feature_extractor", None), "sampling_rate", 48000))
    model_info = {
        "model_id": model_id,
        "revision_requested": revision,
        "snapshot_revision": snapshot_path.name,
        "license": MODEL_LICENSE,
        "model_card_url": MODEL_CARD_URL,
        "model_repository_url": MODEL_REPO_URL,
        "paper_url": PAPER_URL,
        "snapshot_path_local_only": True,
        "checkpoint_files": [path.name for path in binary_files],
        "checkpoint_sha256_manifest": digest.hexdigest(),
        "checkpoint_size_bytes": sum(path.stat().st_size for path in binary_files),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "embedding_dimension": int(getattr(model.config, "projection_dim", 512)),
        "model_sampling_rate": sample_rate,
        "device": str(device),
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    return snapshot_path, model_info, processor, model, torch


def as_model_inputs(processor: Any, values: list[np.ndarray], sample_rate: int) -> Any:
    try:
        return processor(audio=values, sampling_rate=sample_rate, return_tensors="pt", padding=True)
    except TypeError:
        return processor(audios=values, sampling_rate=sample_rate, return_tensors="pt", padding=True)


def move_inputs(inputs: Any, device: Any) -> Any:
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}


def normalized_numpy(tensor: Any) -> np.ndarray:
    import torch.nn.functional as functional

    return functional.normalize(tensor, dim=-1).detach().cpu().numpy().astype(np.float32)


def extract_text_embeddings(queries: list[dict[str, Any]], processor: Any, model: Any, torch: Any, batch_size: int) -> np.ndarray:
    device = next(model.parameters()).device
    batches: list[np.ndarray] = []
    for start in range(0, len(queries), batch_size):
        texts = [query["query_text"] for query in queries[start : start + batch_size]]
        inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        inputs = move_inputs(inputs, device)
        with torch.inference_mode():
            pooled = model.text_model(**inputs).pooler_output
            projected = model.text_projection(pooled)
        batches.append(normalized_numpy(projected))
    return np.concatenate(batches, axis=0)


def make_windows(audio: np.ndarray, sample_rate: int, window_seconds: float, hop_seconds: float) -> tuple[list[np.ndarray], list[tuple[float, float]]]:
    window_size = int(round(window_seconds * sample_rate))
    hop_size = int(round(hop_seconds * sample_rate))
    if window_size <= 0 or hop_size <= 0 or len(audio) < window_size:
        raise ValueError("Window and hop sizes must be positive and fit the 10-second clips")
    windows: list[np.ndarray] = []
    spans: list[tuple[float, float]] = []
    for start in range(0, len(audio) - window_size + 1, hop_size):
        windows.append(audio[start : start + window_size].copy())
        spans.append((start / sample_rate, (start + window_size) / sample_rate))
    return windows, spans


def extract_audio_embeddings(
    clips: list[dict[str, Any]],
    processor: Any,
    model: Any,
    torch: Any,
    sample_rate: int,
    window_seconds: float,
    hop_seconds: float,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    device = next(model.parameters()).device
    whole_audio: list[np.ndarray] = []
    window_audio: list[np.ndarray] = []
    window_index: list[dict[str, Any]] = []
    for clip in clips:
        audio, actual_sr = read_audio(PROJECT / clip["audio_path"], target_sr=sample_rate)
        if actual_sr != sample_rate:
            raise RuntimeError("Audio resampling failed to reach the CLAP sampling rate")
        whole_audio.append(audio)
        windows, spans = make_windows(audio, sample_rate, window_seconds, hop_seconds)
        for index, (window, span) in enumerate(zip(windows, spans)):
            window_audio.append(window)
            window_index.append({"audio_id": clip["audio_id"], "window_index": index, "start_seconds": span[0], "end_seconds": span[1]})

    def encode(values: list[np.ndarray]) -> np.ndarray:
        batches: list[np.ndarray] = []
        for start in range(0, len(values), batch_size):
            inputs = move_inputs(as_model_inputs(processor, values[start : start + batch_size], sample_rate), device)
            with torch.inference_mode():
                pooled = model.audio_model(**inputs).pooler_output
                projected = model.audio_projection(pooled)
            batches.append(normalized_numpy(projected))
        return np.concatenate(batches, axis=0)

    whole_embeddings = encode(whole_audio)
    window_embeddings = encode(window_audio)
    return whole_embeddings, window_embeddings, window_index


def rank_indices(scores: np.ndarray, candidate_ids: list[str]) -> list[int]:
    return sorted(range(len(candidate_ids)), key=lambda index: (-float(scores[index]), candidate_ids[index]))


def ndcg_at_k(ranked_ids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    dcg = sum((1.0 / np.log2(rank + 2)) for rank, audio_id in enumerate(ranked_ids[:k]) if audio_id in relevant)
    ideal_count = min(k, len(relevant))
    ideal = sum(1.0 / np.log2(rank + 2) for rank in range(ideal_count))
    return float(dcg / ideal) if ideal else 0.0


def evaluate_rankings(
    queries: list[dict[str, Any]],
    qrels: dict[str, set[str]],
    candidate_ids: list[str],
    score_matrix: np.ndarray,
    mode: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    ks = (1, 5, 10, 20, 50, 100)
    query_results: list[dict[str, Any]] = []
    latency_ms: list[float] = []
    ranked_ids_by_query: list[list[str]] = []
    for query_index, query in enumerate(queries):
        started = time.perf_counter()
        ranking = rank_indices(score_matrix[query_index], candidate_ids)
        elapsed = (time.perf_counter() - started) * 1000.0
        latency_ms.append(elapsed)
        ranked_ids = [candidate_ids[index] for index in ranking]
        ranked_ids_by_query.append(ranked_ids)
        relevant = qrels[query["query_id"]]
        first_rank = next((index + 1 for index, audio_id in enumerate(ranked_ids) if audio_id in relevant), None)
        query_results.append(
            {
                "query_id": query["query_id"],
                "query_family_id": query["query_family_id"],
                "reasoning_category": query["reasoning_category"],
                "variant": query["variant"],
                "query_text": query["query_text"],
                "first_relevant_rank": first_rank,
                "relevant_count": len(relevant),
                "top_results": [{"audio_id": candidate_ids[index], "score": float(score_matrix[query_index, index])} for index in ranking[:10]],
            }
        )
    metrics: dict[str, Any] = {
        "mode": mode,
        "query_count": len(queries),
        "candidate_count": len(candidate_ids),
        "metrics": {},
        "latency_ms": {
            "mean": float(np.mean(latency_ms)),
            "median": float(np.median(latency_ms)),
            "p95": float(np.percentile(latency_ms, 95)),
            "total": float(np.sum(latency_ms)),
        },
    }
    for k in ks:
        metrics["metrics"][f"recall@{k}"] = float(
            np.mean([any(audio_id in qrels[query["query_id"]] for audio_id in ranked_ids_by_query[index][:k]) for index, query in enumerate(queries)])
        )
        metrics["metrics"][f"nDCG@{k}"] = float(
            np.mean([ndcg_at_k(ranked_ids_by_query[index], qrels[query["query_id"]], k) for index, query in enumerate(queries)])
        )
    reciprocal = [1.0 / result["first_relevant_rank"] if result["first_relevant_rank"] else 0.0 for result in query_results]
    metrics["metrics"]["MRR"] = float(np.mean(reciprocal))
    category_metrics: dict[str, Any] = {}
    for category in sorted({query["reasoning_category"] for query in queries}):
        indices = [index for index, query in enumerate(queries) if query["reasoning_category"] == category]
        category_metrics[category] = {
            "query_count": len(indices),
            "MRR": float(np.mean([reciprocal[index] for index in indices])),
            **{
                f"recall@{k}": float(np.mean([any(audio_id in qrels[queries[index]["query_id"]] for audio_id in ranked_ids_by_query[index][:k]) for index in indices]))
                for k in (1, 5, 10)
            },
            **{
                f"nDCG@{k}": float(np.mean([ndcg_at_k(ranked_ids_by_query[index], qrels[queries[index]["query_id"]], k) for index in indices]))
                for k in (10, 50)
            },
        }
    metrics["by_reasoning_category"] = category_metrics
    failures = [
        {
            **result,
            "failure_type": "no_relevant_in_top_10" if not result["first_relevant_rank"] or result["first_relevant_rank"] > 10 else "first_relevant_below_rank_1",
            "relevant_audio_ids": sorted(qrels[result["query_id"]]),
        }
        for result in query_results
        if not result["first_relevant_rank"] or result["first_relevant_rank"] > 10
    ]
    failures = sorted(failures, key=lambda item: (item["first_relevant_rank"] or 10_000, item["query_id"],))[:20]
    return metrics, query_results, failures


def rank_ids_for_row(scores: np.ndarray, candidate_ids: list[str]) -> list[str]:
    return [candidate_ids[index] for index in rank_indices(scores, candidate_ids)]


def aggregate_window_scores(window_embeddings: np.ndarray, window_index: list[dict[str, Any]], text_embeddings: np.ndarray, candidate_ids: list[str]) -> np.ndarray:
    candidate_to_columns = {audio_id: index for index, audio_id in enumerate(candidate_ids)}
    audio_scores = np.full((len(text_embeddings), len(candidate_ids)), -np.inf, dtype=np.float32)
    window_scores = text_embeddings @ window_embeddings.T
    for window_column, record in enumerate(window_index):
        candidate_column = candidate_to_columns[record["audio_id"]]
        audio_scores[:, candidate_column] = np.maximum(audio_scores[:, candidate_column], window_scores[:, window_column])
    return audio_scores


def run_baseline(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    model_id: str = MODEL_ID,
    revision: str = "main",
    hf_cache: Path = DEFAULT_HF_CACHE,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    hop_seconds: float = DEFAULT_HOP_SECONDS,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, Any]:
    if window_seconds <= 0 or hop_seconds <= 0 or hop_seconds > window_seconds:
        raise ValueError("Window and hop must be positive, with hop <= window")
    clips, queries, qrels = load_development_inputs()
    candidate_ids = [clip["audio_id"] for clip in clips]
    input_manifest = [
        {"audio_id": clip["audio_id"], "audio_path": clip["audio_path"], "audio_sha256": sha256_file(PROJECT / clip["audio_path"]), "split": clip["split"]}
        for clip in clips
    ]
    input_hash = cache_key({"clips": input_manifest, "queries": queries, "qrel_query_ids": sorted(qrels)})
    snapshot_path, model_info, processor, model, torch = resolve_model(model_id, revision, hf_cache)
    cache_metadata = {
        "schema_version": SCHEMA_VERSION,
        "model_id": model_id,
        "snapshot_revision": model_info["snapshot_revision"],
        "input_hash": input_hash,
        "model_sampling_rate": model_info["model_sampling_rate"],
        "window_seconds": window_seconds,
        "hop_seconds": hop_seconds,
        "candidate_count": len(clips),
        "query_count": len(queries),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    cache_file = output_root / "embedding_cache_meta.json"
    cache_hit = False
    if cache_file.exists():
        old_meta = json.loads(cache_file.read_text(encoding="utf-8"))
        cache_hit = old_meta == cache_metadata and all(
            (output_root / filename).exists()
            for filename in ("whole_audio_embeddings.npy", "window_audio_embeddings.npy", "text_embeddings.npy", "window_index.jsonl")
        )
    started = time.perf_counter()
    if cache_hit:
        whole_embeddings = np.load(output_root / "whole_audio_embeddings.npy")
        window_embeddings = np.load(output_root / "window_audio_embeddings.npy")
        text_embeddings = np.load(output_root / "text_embeddings.npy")
        window_index = jsonl_read(output_root / "window_index.jsonl")
        extraction_seconds = 0.0
    else:
        text_embeddings = extract_text_embeddings(queries, processor, model, torch, batch_size)
        whole_embeddings, window_embeddings, window_index = extract_audio_embeddings(
            clips, processor, model, torch, model_info["model_sampling_rate"], window_seconds, hop_seconds, batch_size
        )
        np.save(output_root / "text_embeddings.npy", text_embeddings)
        np.save(output_root / "whole_audio_embeddings.npy", whole_embeddings)
        np.save(output_root / "window_audio_embeddings.npy", window_embeddings)
        jsonl_dump(window_index, output_root / "window_index.jsonl")
        json_dump(cache_metadata, cache_file)
        extraction_seconds = time.perf_counter() - started
    whole_scores = text_embeddings @ whole_embeddings.T
    window_scores = aggregate_window_scores(window_embeddings, window_index, text_embeddings, candidate_ids)
    whole_metrics, whole_results, whole_failures = evaluate_rankings(queries, qrels, candidate_ids, whole_scores, "whole_clip")
    window_metrics, window_results, window_failures = evaluate_rankings(queries, qrels, candidate_ids, window_scores, "window_max_5s_hop_2_5s")
    jsonl_dump(whole_results, output_root / "rankings_whole_clip.jsonl")
    jsonl_dump(window_results, output_root / "rankings_window_max.jsonl")
    jsonl_dump(whole_failures, output_root / "failure_examples_whole_clip.jsonl")
    jsonl_dump(window_failures, output_root / "failure_examples_window_max.jsonl")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "created_at": now(),
        "status": "DEVELOPMENT_ONLY_BASELINE_COMPLETE",
        "normative_reference": "docs/RRD.pdf",
        "development_only_policy": {
            "split": TARGET_SPLIT,
            "clip_count": len(clips),
            "query_count": len(queries),
            "qrel_query_candidate_pairs": len(queries) * len(clips),
            "calibration_accessed_as_model_input": False,
            "validation_accessed_as_model_input": False,
            "test_accessed_as_model_input": False,
            "gold_event_annotations_used_as_model_input": False,
            "generation_recipes_used_as_model_input": False,
            "benchmark_frozen": False,
        },
        "model": model_info,
        "input": {
            "input_manifest_sha256": input_hash,
            "whole_clip_embedding_shape": list(whole_embeddings.shape),
            "window_embedding_shape": list(window_embeddings.shape),
            "text_embedding_shape": list(text_embeddings.shape),
            "window_count": len(window_index),
            "window_seconds": window_seconds,
            "hop_seconds": hop_seconds,
            "embedding_cache_hit": cache_hit,
            "embedding_extraction_seconds": extraction_seconds,
        },
        "baselines": {
            "whole_clip": whole_metrics,
            "window_max": window_metrics,
        },
        "failure_examples": {
            "whole_clip": "tmp/phase3a_clap/failure_examples_whole_clip.jsonl",
            "window_max": "tmp/phase3a_clap/failure_examples_window_max.jsonl",
        },
        "limitations": [
            "This is a frozen-encoder development-only baseline using provisional qrels; metrics are not final research results.",
            "The environment has an RTX 4070 Laptop GPU and CUDA-capable driver, but installed PyTorch is CPU-only, so inference ran on CPU.",
            "Whole-clip and max-window scores are retrieval baselines only; no TCSP, SC-P-TSAG, SES, calibration or learned ranking was implemented.",
            "Window pooling uses the maximum cosine score over registered 5-second windows with 2.5-second hop; it is an explicit baseline policy, not an RRD amendment.",
        ],
        "artifacts": {
            "cache_root": str(output_root.as_posix()),
            "summary": str((output_root / "phase3a_summary.json").as_posix()),
            "whole_rankings": str((output_root / "rankings_whole_clip.jsonl").as_posix()),
            "window_rankings": str((output_root / "rankings_window_max.jsonl").as_posix()),
        },
    }
    json_dump(summary, output_root / "phase3a_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the AudioQuest development-only CLAP retrieval baseline")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--hf-cache", type=Path, default=DEFAULT_HF_CACHE)
    parser.add_argument("--window-seconds", type=float, default=DEFAULT_WINDOW_SECONDS)
    parser.add_argument("--hop-seconds", type=float, default=DEFAULT_HOP_SECONDS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()
    print(json.dumps(run_baseline(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
