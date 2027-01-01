import sys
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from scripts.phase3a_clap_baseline import (  # noqa: E402
    aggregate_window_scores,
    cache_key,
    evaluate_rankings,
    load_development_inputs,
    make_windows,
    ndcg_at_k,
)


def test_phase3a_inputs_are_development_only_and_strip_gold_fields():
    clips, queries, qrels = load_development_inputs()
    assert len(clips) == 100
    assert len(queries) == 300
    assert all(item["split"] == "development" for item in clips + queries)
    assert all("events" not in item and "composition" not in item for item in clips)
    assert all("logical_form" not in item for item in queries)
    assert len(qrels) == 300
    assert all(set(relevant).issubset({item["audio_id"] for item in clips}) for relevant in qrels.values())


def test_window_geometry_is_deterministic():
    audio = np.arange(10 * 10, dtype=np.float32)
    windows, spans = make_windows(audio, 10, window_seconds=5.0, hop_seconds=2.5)
    assert len(windows) == 3
    assert spans == [(0.0, 5.0), (2.5, 7.5), (5.0, 10.0)]
    assert windows[0].tolist() == list(audio[:50])
    assert windows[-1].tolist() == list(audio[50:])


def test_window_max_pool_and_ranking_metrics():
    text = np.asarray([[1.0, 0.0]], dtype=np.float32)
    windows = np.asarray([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]], dtype=np.float32)
    index = [
        {"audio_id": "a", "window_index": 0, "start_seconds": 0.0, "end_seconds": 5.0},
        {"audio_id": "a", "window_index": 1, "start_seconds": 2.5, "end_seconds": 7.5},
        {"audio_id": "b", "window_index": 0, "start_seconds": 0.0, "end_seconds": 5.0},
    ]
    pooled = aggregate_window_scores(windows, index, text, ["a", "b"])
    assert pooled.shape == (1, 2)
    assert pooled[0, 0] == 1.0
    assert pooled[0, 1] == 0.5
    assert ndcg_at_k(["a", "b"], {"a"}, 1) == 1.0


def test_evaluation_is_deterministic_with_audio_id_tie_breaking():
    queries = [{"query_id": "q", "query_family_id": "f", "reasoning_category": "order", "variant": "original", "query_text": "q"}]
    scores = np.asarray([[0.5, 0.5]], dtype=np.float32)
    metrics_a, results_a, _ = evaluate_rankings(queries, {"q": {"a"}}, ["b", "a"], scores, "whole_clip")
    metrics_b, results_b, _ = evaluate_rankings(queries, {"q": {"a"}}, ["b", "a"], scores, "whole_clip")
    assert results_a == results_b
    assert {key: value for key, value in metrics_a.items() if key != "latency_ms"} == {key: value for key, value in metrics_b.items() if key != "latency_ms"}
    assert results_a[0]["top_results"][0]["audio_id"] == "a"


def test_cache_key_is_order_stable():
    assert cache_key({"b": 2, "a": [1, 2]}) == cache_key({"a": [1, 2], "b": 2})
