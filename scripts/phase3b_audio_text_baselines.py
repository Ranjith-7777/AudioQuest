"""Development-only audio-derived text retrieval baselines for AudioQuest.

Phase 3B intentionally uses raw development audio to produce a text-like
representation.  A pretrained Audio Spectrogram Transformer (AST) emits the
top AudioSet class labels; those labels are treated as a lossy audio-derived
tag description, not as human captions or gold annotations.  BM25 indexes the
tags lexically and all-MiniLM-L6-v2 embeds the tags and query text for dense
retrieval.

This module never uses event annotations, logical forms, composition recipes,
or non-development audio as model input.  Qrels are loaded only for evaluation.
It does not implement TCSP, SC-P-TSAG, SES, training, calibration, fusion, or
benchmark freezing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    from scripts.phase2_common import jsonl_read, read_audio, sha256_file
    from scripts.phase3a_clap_baseline import (
        DEFAULT_HF_CACHE,
        PROJECT,
        evaluate_rankings,
        load_development_inputs,
        rank_indices,
    )
except ModuleNotFoundError:
    from phase2_common import jsonl_read, read_audio, sha256_file
    from phase3a_clap_baseline import DEFAULT_HF_CACHE, PROJECT, evaluate_rankings, load_development_inputs, rank_indices


DEFAULT_OUTPUT_ROOT = PROJECT / "tmp" / "phase3b_audio_text"
MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
MODEL_LICENSE = "BSD-3-Clause"
MODEL_CARD_URL = "https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593"
SENTENCE_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
SENTENCE_MODEL_LICENSE = "Apache-2.0"
SENTENCE_MODEL_CARD_URL = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"
TARGET_SPLIT = "development"
SCHEMA_VERSION = "audioquest.phase3b.audio_text.v1"
DEFAULT_TOP_TAGS = 10
DEFAULT_BATCH_SIZE = 2
SENTENCE_MAX_LENGTH = 128
BM25_K1 = 1.5
BM25_B = 0.75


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


def tokenize(text: str) -> list[str]:
    """Tokenize generated tags and queries with a deterministic ASCII policy."""

    return re.findall(r"[a-z0-9]+", str(text).lower())


class BM25Index:
    """Small, dependency-free BM25 index for the 100-clip development corpus."""

    def __init__(self, documents: list[str], k1: float = BM25_K1, b: float = BM25_B) -> None:
        if not documents:
            raise ValueError("BM25 requires at least one document")
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 parameters are invalid")
        self.k1 = float(k1)
        self.b = float(b)
        self.documents = documents
        self.tokens = [tokenize(document) for document in documents]
        self.lengths = np.asarray([len(tokens) for tokens in self.tokens], dtype=np.float32)
        self.average_length = float(np.mean(self.lengths)) or 1.0
        document_frequency: Counter[str] = Counter()
        for tokens in self.tokens:
            document_frequency.update(set(tokens))
        count = len(documents)
        self.idf = {
            term: math.log(1.0 + (count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def score(self, query: str) -> np.ndarray:
        query_terms = set(tokenize(query))
        scores = np.zeros(len(self.documents), dtype=np.float32)
        for term in query_terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for index, tokens in enumerate(self.tokens):
                term_frequency = tokens.count(term)
                if term_frequency == 0:
                    continue
                normalization = self.k1 * (1.0 - self.b + self.b * self.lengths[index] / self.average_length)
                scores[index] += idf * term_frequency * (self.k1 + 1.0) / (term_frequency + normalization)
        return scores


def rank_bm25(index: BM25Index, queries: list[dict[str, Any]], candidate_ids: list[str]) -> tuple[np.ndarray, float, list[float]]:
    started = time.perf_counter()
    query_latencies: list[float] = []
    matrix = np.empty((len(queries), len(candidate_ids)), dtype=np.float32)
    for row, query in enumerate(queries):
        query_started = time.perf_counter()
        matrix[row] = index.score(query["query_text"])
        query_latencies.append((time.perf_counter() - query_started) * 1000.0)
    return matrix, time.perf_counter() - started, query_latencies


def checkpoint_manifest(snapshot_path: Path) -> tuple[list[str], int, str]:
    binary_files = sorted(
        path
        for path in snapshot_path.rglob("*")
        if path.is_file() and path.suffix.lower() in {".safetensors", ".bin", ".pt", ".pth"}
    )
    digest = hashlib.sha256()
    for path in binary_files:
        digest.update(path.name.encode("utf-8"))
        digest.update(sha256_file(path).encode("ascii"))
    return [path.name for path in binary_files], sum(path.stat().st_size for path in binary_files), digest.hexdigest()


def load_runtime_libraries() -> tuple[Any, ...]:
    try:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoModelForAudioClassification, AutoProcessor, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Phase 3B requires torch, transformers and huggingface-hub") from exc
    return torch, snapshot_download, AutoProcessor, AutoModelForAudioClassification, AutoTokenizer, AutoModel


def resolve_ast_model(model_id: str, revision: str, hf_cache: Path) -> tuple[Path, dict[str, Any], Any, Any, Any]:
    torch, snapshot_download, AutoProcessor, AutoModelForAudioClassification, _, _ = load_runtime_libraries()
    hf_cache.mkdir(parents=True, exist_ok=True)
    snapshot_path = Path(snapshot_download(repo_id=model_id, revision=revision, cache_dir=str(hf_cache)))
    processor = AutoProcessor.from_pretrained(snapshot_path, local_files_only=True)
    model = AutoModelForAudioClassification.from_pretrained(snapshot_path, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    files, size, manifest_hash = checkpoint_manifest(snapshot_path)
    sample_rate = int(getattr(getattr(processor, "feature_extractor", None), "sampling_rate", 16000))
    labels = getattr(model.config, "id2label", {})
    model_info = {
        "model_id": model_id,
        "revision_requested": revision,
        "snapshot_revision": snapshot_path.name,
        "license": MODEL_LICENSE,
        "model_card_url": MODEL_CARD_URL,
        "checkpoint_files": files,
        "checkpoint_sha256_manifest": manifest_hash,
        "checkpoint_size_bytes": size,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "label_count": len(labels),
        "model_sampling_rate": sample_rate,
        "device": str(device),
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    return snapshot_path, model_info, processor, model, torch


def label_for(labels: Any, index: int) -> str:
    value = labels.get(index, labels.get(str(index), f"AudioSet class {index}")) if hasattr(labels, "get") else f"AudioSet class {index}"
    return str(value).replace("_", " ").strip()


def generate_audio_text_records(
    clips: list[dict[str, Any]],
    processor: Any,
    model: Any,
    torch: Any,
    sample_rate: int,
    top_tags: int,
    batch_size: int,
) -> list[dict[str, Any]]:
    device = next(model.parameters()).device
    labels = getattr(model.config, "id2label", {})
    records: list[dict[str, Any]] = []
    for start in range(0, len(clips), batch_size):
        batch = clips[start : start + batch_size]
        values: list[np.ndarray] = []
        for clip in batch:
            audio, actual_sr = read_audio(PROJECT / clip["audio_path"], target_sr=sample_rate)
            if actual_sr != sample_rate:
                raise RuntimeError(f"Audio resampling failed for {clip['audio_id']}")
            values.append(audio)
        try:
            inputs = processor(audio=values, sampling_rate=sample_rate, return_tensors="pt", padding=True)
        except TypeError:
            try:
                inputs = processor(audios=values, sampling_rate=sample_rate, return_tensors="pt", padding=True)
            except TypeError:
                # ASTFeatureExtractor in the installed Transformers release
                # exposes the canonical raw_speech argument.
                inputs = processor(raw_speech=values, sampling_rate=sample_rate, return_tensors="pt", padding=True)
        inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits
            probabilities = torch.sigmoid(logits)
            values_top, indices_top = torch.topk(probabilities, k=min(top_tags, probabilities.shape[-1]), dim=-1)
        for clip, scores, indices in zip(batch, values_top.detach().cpu().numpy(), indices_top.detach().cpu().numpy()):
            tags = [label_for(labels, int(index)) for index in indices]
            tag_scores = [float(score) for score in scores]
            records.append(
                {
                    "audio_id": clip["audio_id"],
                    "split": clip["split"],
                    "reasoning_category": clip["reasoning_category"],
                    "representation_type": "top_audioset_tags",
                    "tags": tags,
                    "tag_scores": tag_scores,
                    "description": "audio tags: " + ", ".join(tags),
                    "source": "raw_development_audio_only",
                }
            )
    return sorted(records, key=lambda record: record["audio_id"])


def resolve_sentence_model(model_id: str, revision: str, hf_cache: Path) -> tuple[Path, dict[str, Any], Any, Any, Any, Any]:
    torch, snapshot_download, _, _, AutoTokenizer, AutoModel = load_runtime_libraries()
    # The public Sentence-Transformers repository also contains ONNX/OpenVINO
    # and alternate quantized exports.  They are not needed by this direct
    # Transformers implementation, so restrict the snapshot to the tokenizer,
    # config and one core PyTorch weight file.
    snapshot_path = Path(
        snapshot_download(
            repo_id=model_id,
            revision=revision,
            cache_dir=str(hf_cache),
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "pytorch_model.bin",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "vocab.txt",
                "sentence_bert_config.json",
                "modules.json",
                "1_Pooling/config.json",
            ],
        )
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot_path, local_files_only=True)
    model = AutoModel.from_pretrained(snapshot_path, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    files, size, manifest_hash = checkpoint_manifest(snapshot_path)
    model_info = {
        "model_id": model_id,
        "revision_requested": revision,
        "snapshot_revision": snapshot_path.name,
        "license": SENTENCE_MODEL_LICENSE,
        "model_card_url": SENTENCE_MODEL_CARD_URL,
        "checkpoint_files": files,
        "checkpoint_sha256_manifest": manifest_hash,
        "checkpoint_size_bytes": size,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "embedding_dimension": int(getattr(model.config, "hidden_size", 384)),
        "max_sequence_length": SENTENCE_MAX_LENGTH,
        "device": str(device),
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    return snapshot_path, model_info, tokenizer, model, torch, device


def mean_pool_normalize(hidden: Any, attention_mask: Any, torch: Any) -> Any:
    mask = attention_mask.unsqueeze(-1).expand(hidden.size()).float()
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    return torch.nn.functional.normalize(pooled, p=2, dim=1)


def encode_texts(texts: list[str], tokenizer: Any, model: Any, torch: Any, device: Any, batch_size: int) -> np.ndarray:
    vectors: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=SENTENCE_MAX_LENGTH, return_tensors="pt")
        inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        with torch.inference_mode():
            outputs = model(**inputs)
            hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
            embeddings = mean_pool_normalize(hidden, inputs["attention_mask"], torch)
        vectors.append(embeddings.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(vectors, axis=0) if vectors else np.empty((0, 0), dtype=np.float32)


def class_words(label: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(label).lower().replace("_", " ")))


def audit_flagged_paraphrases(queries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Audit only development paraphrases; preserve text and logical forms."""

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for query in queries:
        by_family[query["query_family_id"]].append(query)
    proposals: list[dict[str, Any]] = []
    # Read only development records for this diagnostic; never pass them to a model.
    query_records = [
        record
        for record in jsonl_read(PROJECT / "datasets" / "processed" / "audioquest_comp_pilot" / "query_families.jsonl")
        if record.get("split") == TARGET_SPLIT
    ]
    by_family = defaultdict(list)
    for query in query_records:
        by_family[query["query_family_id"]].append(query)
    for family_id, family in sorted(by_family.items()):
        paraphrase = next((item for item in family if item.get("variant") == "paraphrase"), None)
        original = next((item for item in family if item.get("variant") == "original"), None)
        if not paraphrase or not original:
            continue
        variables = paraphrase.get("logical_form", {}).get("variables", [])
        missing = [
            item["class"]
            for item in variables
            if class_words(item.get("class", "")) and class_words(item["class"]) not in paraphrase.get("query_text", "").lower()
        ]
        if not missing:
            continue
        proposals.append(
            {
                "query_id": paraphrase["query_id"],
                "query_family_id": family_id,
                "audio_id": paraphrase["audio_id"],
                "split": TARGET_SPLIT,
                "original_query_text": paraphrase["query_text"],
                "original_logical_form_sha256": hashlib.sha256(canonical_json(paraphrase["logical_form"]).encode("utf-8")).hexdigest(),
                "missing_class_mentions": sorted(set(missing)),
                "assessment": "needs_human_semantic_review",
                "valid_implicit_reference": False,
                "proposed_correction": paraphrase["query_text"] + "; explicitly include: " + ", ".join(sorted(set(missing))),
                "ground_truth_modified": False,
                "model_input_used": False,
            }
        )
    return proposals


def evaluate_subset(
    queries: list[dict[str, Any]],
    qrels: dict[str, set[str]],
    candidate_ids: list[str],
    scores: np.ndarray,
    mode: str,
    query_ids: set[str],
) -> dict[str, Any]:
    subset = [index for index, query in enumerate(queries) if query["query_id"] in query_ids]
    if not subset:
        return {"query_count": 0, "metrics": {}, "mode": mode}
    subset_queries = [queries[index] for index in subset]
    subset_scores = scores[subset]
    metrics, _, _ = evaluate_rankings(subset_queries, qrels, candidate_ids, subset_scores, mode)
    return metrics


def load_clap_comparison() -> dict[str, Any] | None:
    path = PROJECT / "tmp" / "phase3a_clap" / "phase3a_summary.json"
    if not path.exists():
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))
    return {
        "whole_clip": summary.get("baselines", {}).get("whole_clip"),
        "window_max": summary.get("baselines", {}).get("window_max"),
        "source": "tmp/phase3a_clap/phase3a_summary.json",
    }


def run_baseline(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    model_id: str = MODEL_ID,
    sentence_model_id: str = SENTENCE_MODEL_ID,
    revision: str = "main",
    sentence_revision: str = "main",
    hf_cache: Path = DEFAULT_HF_CACHE,
    top_tags: int = DEFAULT_TOP_TAGS,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, Any]:
    if top_tags <= 0 or batch_size <= 0:
        raise ValueError("top_tags and batch_size must be positive")
    clips, queries, qrels = load_development_inputs()
    candidate_ids = [clip["audio_id"] for clip in clips]
    input_manifest = [
        {
            "audio_id": clip["audio_id"],
            "audio_path": clip["audio_path"],
            "audio_sha256": sha256_file(PROJECT / clip["audio_path"]),
            "split": clip["split"],
        }
        for clip in clips
    ]
    input_hash = cache_key({"clips": input_manifest, "queries": queries, "qrel_query_ids": sorted(qrels)})
    output_root.mkdir(parents=True, exist_ok=True)

    ast_snapshot, ast_info, ast_processor, ast_model, ast_torch = resolve_ast_model(model_id, revision, hf_cache)
    ast_cache_meta = {
        "schema_version": SCHEMA_VERSION,
        "model_id": model_id,
        "snapshot_revision": ast_info["snapshot_revision"],
        "input_hash": input_hash,
        "model_sampling_rate": ast_info["model_sampling_rate"],
        "top_tags": top_tags,
        "clip_count": len(clips),
    }
    audio_text_cache = output_root / "audio_text_cache.jsonl"
    audio_text_meta_path = output_root / "audio_text_cache_meta.json"
    ast_cache_hit = False
    if audio_text_meta_path.exists() and audio_text_cache.exists():
        ast_cache_hit = json.loads(audio_text_meta_path.read_text(encoding="utf-8")) == ast_cache_meta
    if ast_cache_hit:
        audio_text_records = jsonl_read(audio_text_cache)
    else:
        started = time.perf_counter()
        audio_text_records = generate_audio_text_records(
            clips, ast_processor, ast_model, ast_torch, ast_info["model_sampling_rate"], top_tags, batch_size
        )
        audio_text_seconds = time.perf_counter() - started
        jsonl_dump(audio_text_records, audio_text_cache)
        json_dump(ast_cache_meta, audio_text_meta_path)
    if ast_cache_hit:
        audio_text_seconds = 0.0
    documents = [next(item["description"] for item in audio_text_records if item["audio_id"] == audio_id) for audio_id in candidate_ids]

    bm25_index_started = time.perf_counter()
    bm25 = BM25Index(documents)
    bm25_index_seconds = time.perf_counter() - bm25_index_started
    bm25_scores, bm25_retrieval_seconds, bm25_query_latencies = rank_bm25(bm25, queries, candidate_ids)
    bm25_metrics, bm25_results, bm25_failures = evaluate_rankings(queries, qrels, candidate_ids, bm25_scores, "bm25_audio_tags")
    jsonl_dump(bm25_results, output_root / "rankings_bm25.jsonl")
    jsonl_dump(bm25_failures, output_root / "failure_examples_bm25.jsonl")

    # The AST weights are no longer needed while the sentence encoder loads.
    del ast_model
    sentence_snapshot, sentence_info, tokenizer, sentence_model, sentence_torch, sentence_device = resolve_sentence_model(
        sentence_model_id, sentence_revision, hf_cache
    )
    dense_cache_meta = {
        "schema_version": SCHEMA_VERSION,
        "model_id": sentence_model_id,
        "snapshot_revision": sentence_info["snapshot_revision"],
        "input_hash": input_hash,
        "description_hash": cache_key(documents),
        "query_hash": cache_key([query["query_text"] for query in queries]),
        "clip_count": len(clips),
        "query_count": len(queries),
        "max_sequence_length": SENTENCE_MAX_LENGTH,
        "timing_schema": "document_and_query_encoding_v1",
    }
    dense_meta_path = output_root / "dense_text_cache_meta.json"
    dense_cache_hit = dense_meta_path.exists() and (output_root / "description_embeddings.npy").exists() and (output_root / "query_embeddings.npy").exists()
    if dense_cache_hit:
        dense_cache_hit = json.loads(dense_meta_path.read_text(encoding="utf-8")) == dense_cache_meta
    dense_started = time.perf_counter()
    if dense_cache_hit:
        description_embeddings = np.load(output_root / "description_embeddings.npy")
        query_embeddings = np.load(output_root / "query_embeddings.npy")
        dense_encoding_seconds = 0.0
        dense_indexing_seconds = 0.0
        dense_query_encoding_seconds = 0.0
    else:
        dense_index_started = time.perf_counter()
        description_embeddings = encode_texts(documents, tokenizer, sentence_model, sentence_torch, sentence_device, batch_size)
        dense_indexing_seconds = time.perf_counter() - dense_index_started
        dense_query_started = time.perf_counter()
        query_embeddings = encode_texts([query["query_text"] for query in queries], tokenizer, sentence_model, sentence_torch, sentence_device, batch_size)
        dense_query_encoding_seconds = time.perf_counter() - dense_query_started
        dense_encoding_seconds = time.perf_counter() - dense_started
        np.save(output_root / "description_embeddings.npy", description_embeddings)
        np.save(output_root / "query_embeddings.npy", query_embeddings)
        json_dump(dense_cache_meta, dense_meta_path)
    dense_scores = query_embeddings @ description_embeddings.T
    dense_query_started = time.perf_counter()
    dense_metrics, dense_results, dense_failures = evaluate_rankings(queries, qrels, candidate_ids, dense_scores, "dense_sentence_audio_tags")
    dense_ranking_seconds = time.perf_counter() - dense_query_started
    jsonl_dump(dense_results, output_root / "rankings_dense.jsonl")
    jsonl_dump(dense_failures, output_root / "failure_examples_dense.jsonl")

    flagged = audit_flagged_paraphrases(queries)
    flagged_ids = {item["query_id"] for item in flagged}
    all_query_ids = {query["query_id"] for query in queries}
    sensitivity = {
        "flagged_dev_paraphrase_count": len(flagged),
        "flagged_query_ids": sorted(flagged_ids),
        "ground_truth_modified": False,
        "systems": {
            "bm25": {
                "all_development": bm25_metrics,
                "excluding_flagged": evaluate_subset(queries, qrels, candidate_ids, bm25_scores, "bm25_excluding_flagged", all_query_ids - flagged_ids),
                "flagged_only": evaluate_subset(queries, qrels, candidate_ids, bm25_scores, "bm25_flagged_only", flagged_ids),
            },
            "dense": {
                "all_development": dense_metrics,
                "excluding_flagged": evaluate_subset(queries, qrels, candidate_ids, dense_scores, "dense_excluding_flagged", all_query_ids - flagged_ids),
                "flagged_only": evaluate_subset(queries, qrels, candidate_ids, dense_scores, "dense_flagged_only", flagged_ids),
            },
        },
    }
    jsonl_dump(flagged, output_root / "flagged_paraphrase_audit_dev.jsonl")

    summary = {
        "schema_version": SCHEMA_VERSION,
        "created_at": now(),
        "status": "DEVELOPMENT_ONLY_BASELINES_COMPLETE_PENDING_HUMAN_REVIEW",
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
            "logical_forms_used_as_model_input": False,
            "generation_recipes_used_as_model_input": False,
            "benchmark_frozen": False,
        },
        "representation": {
            "description_type": "top_10_AudioSet_class_tags_from_raw_audio",
            "audio_model": ast_info,
            "audio_model_snapshot_local": str(ast_snapshot),
            "audio_text_cache_hit": ast_cache_hit,
            "audio_text_generation_seconds": audio_text_seconds,
            "top_tags": top_tags,
        },
        "systems": {
            "bm25": {
                "parameters": {"k1": BM25_K1, "b": BM25_B, "tokenization": "lowercase ASCII alphanumeric"},
                "indexing_seconds": bm25_index_seconds,
                "retrieval_seconds": bm25_retrieval_seconds,
                "mean_query_latency_ms": float(np.mean(bm25_query_latencies)),
                "median_query_latency_ms": float(np.median(bm25_query_latencies)),
                "p95_query_latency_ms": float(np.percentile(bm25_query_latencies, 95)),
                "metrics": bm25_metrics,
            },
            "dense_sentence_embeddings": {
                "model": sentence_info,
                "model_snapshot_local": str(sentence_snapshot),
                "cache_hit": dense_cache_hit,
                "encoding_seconds": dense_encoding_seconds,
                "indexing_seconds": dense_indexing_seconds,
                "query_encoding_seconds": dense_query_encoding_seconds,
                "retrieval_seconds": dense_ranking_seconds,
                "mean_query_latency_ms": float(dense_metrics["latency_ms"]["mean"]),
                "metrics": dense_metrics,
            },
        },
        "clap_phase3a_comparison": load_clap_comparison(),
        "flagged_paraphrase_audit": sensitivity,
        "artifacts": {
            "audio_text_cache": str(audio_text_cache.as_posix()),
            "bm25_rankings": str((output_root / "rankings_bm25.jsonl").as_posix()),
            "dense_rankings": str((output_root / "rankings_dense.jsonl").as_posix()),
            "description_embeddings": str((output_root / "description_embeddings.npy").as_posix()),
            "query_embeddings": str((output_root / "query_embeddings.npy").as_posix()),
            "flagged_paraphrase_audit": str((output_root / "flagged_paraphrase_audit_dev.jsonl").as_posix()),
        },
        "limitations": [
            "AST class tags are a lossy audio-derived representation, not free-form captions and not independently verified event annotations.",
            "The fixed top-10 tag policy is a baseline choice; no model-specific threshold or calibration was introduced.",
            "All metrics use provisional development qrels and are not final research results.",
            "Human verification is pending; machine outputs do not mark any sample as human-verified and do not freeze the benchmark.",
            "No TCSP, SC-P-TSAG, SES, training, hybrid fusion, calibration, validation or test evaluation was performed.",
        ],
    }
    json_dump(summary, output_root / "phase3b_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run development-only Phase 3B audio-derived text retrieval baselines")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--sentence-model-id", default=SENTENCE_MODEL_ID)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--sentence-revision", default="main")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--hf-cache", type=Path, default=DEFAULT_HF_CACHE)
    parser.add_argument("--top-tags", type=int, default=DEFAULT_TOP_TAGS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()
    print(json.dumps(run_baseline(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
