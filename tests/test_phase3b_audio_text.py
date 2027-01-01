"""Unit tests for the dependency-light Phase 3B retrieval code."""

from __future__ import annotations

import numpy as np

from scripts.phase3a_clap_baseline import load_development_inputs
from scripts.phase3b_audio_text_baselines import BM25Index, rank_bm25, tokenize


def test_tokenization_is_deterministic_and_normalized() -> None:
    assert tokenize("Audio tags: Dog, alarm_bell! 10s") == ["audio", "tags", "dog", "alarm", "bell", "10s"]


def test_bm25_ranks_matching_audio_tag_first() -> None:
    index = BM25Index(["audio tags: dog bark", "audio tags: blender", "audio tags: cat meow"])
    scores = index.score("dog")
    assert int(np.argmax(scores)) == 0
    assert scores[0] > scores[1]


def test_bm25_batch_ranking_shape_and_latency() -> None:
    index = BM25Index(["dog bark", "cat meow"])
    queries = [{"query_text": "dog"}, {"query_text": "cat"}]
    matrix, elapsed, latencies = rank_bm25(index, queries, ["a", "b"])
    assert matrix.shape == (2, 2)
    assert elapsed >= 0
    assert len(latencies) == 2
    assert int(np.argmax(matrix[0])) == 0
    assert int(np.argmax(matrix[1])) == 1


def test_phase3b_input_loader_is_development_only_and_strips_gold_fields() -> None:
    clips, queries, qrels = load_development_inputs()
    assert len(clips) == 100
    assert len(queries) == 300
    assert all(item["split"] == "development" for item in clips + queries)
    assert all(set(item) == {"audio_id", "audio_path", "split", "reasoning_category"} for item in clips)
    assert all("logical_form" not in item and "events" not in item and "composition" not in item for item in queries)
    assert len(qrels) == 300
