"""Numerical regression tests for Phase 3C RRF and deterministic ranking."""

from __future__ import annotations

from scripts.phase3c_hybrid_rrf import rrf_scores


def test_rrf_uses_one_based_rank_and_k60() -> None:
    source = {
        "left": {"q": ["a", "b"]},
        "right": {"q": ["b", "c"]},
    }
    scores = rrf_scores(source, "q", ("left", "right"), depth=2, rrf_k=60)
    assert scores["a"] == 1 / 61
    assert scores["b"] == 1 / 62 + 1 / 61
    assert scores["c"] == 1 / 62


def test_rrf_missing_result_contributes_zero() -> None:
    source = {"left": {"q": ["a"]}, "right": {"q": ["b"]}}
    scores = rrf_scores(source, "q", ("left", "right"), depth=1, rrf_k=60)
    assert set(scores) == {"a", "b"}
    assert scores["a"] == scores["b"] == 1 / 61


def test_rrf_is_deterministic_for_same_inputs() -> None:
    source = {"left": {"q": ["b", "a"]}, "right": {"q": ["a", "b"]}}
    assert rrf_scores(source, "q", ("left", "right"), 2, 60) == rrf_scores(source, "q", ("left", "right"), 2, 60)
