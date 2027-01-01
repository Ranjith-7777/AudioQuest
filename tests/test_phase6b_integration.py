"""Phase 6B integration and abstention-safety tests."""

from __future__ import annotations

import json

import pytest

from scripts.phase6b_integration import rank_candidates, validate_search


def _fallback_candidates() -> list[dict[str, object]]:
    return [
        {"audio_id": "a", "baseline_rank": 1, "retrieval_score": 0.7, "normalized_similarity": None, "ses": {"status": "ABSTAINED", "J": {"probability": None}}},
        {"audio_id": "b", "baseline_rank": 2, "retrieval_score": 0.6, "normalized_similarity": None, "ses": {"status": "ABSTAINED", "J": {"probability": None}}},
    ]


def test_abstaining_candidates_preserve_baseline_and_null_combined_scores() -> None:
    ranked, policy = rank_candidates(_fallback_candidates(), alpha=0.4)
    assert [row["audio_id"] for row in ranked] == ["a", "b"]
    assert all(row["combined_score"] is None for row in ranked)
    assert policy["mode"] == "similarity_only_fallback"
    assert policy["baseline_preserved"] is True


def test_mixed_calibrated_and_abstaining_candidates_do_not_compare_incompatible_scores() -> None:
    candidates = _fallback_candidates()
    candidates[0] = {"audio_id": "a", "baseline_rank": 1, "retrieval_score": 0.7, "normalized_similarity": 0.7, "ses": {"status": "EXECUTED", "J": {"probability": 0.99}}}
    ranked, policy = rank_candidates(candidates, alpha=0.4)
    assert [row["audio_id"] for row in ranked] == ["a", "b"]
    assert all(row["combined_score"] is None for row in ranked)
    assert policy["calibrated_candidate_count"] == 0


def test_synthetic_calibrated_evidence_changes_rankings() -> None:
    candidates = [
        {"audio_id": "a", "baseline_rank": 1, "retrieval_score": 0.9, "normalized_similarity": 0.9, "ses": {"status": "EXECUTED", "J": {"probability": 0.1}}},
        {"audio_id": "b", "baseline_rank": 2, "retrieval_score": 0.8, "normalized_similarity": 0.8, "ses": {"status": "EXECUTED", "J": {"probability": 0.95}}},
    ]
    ranked, policy = rank_candidates(candidates, alpha=0.4)
    assert [row["audio_id"] for row in ranked] == ["b", "a"]
    assert policy["mode"] == "ses_combined"
    assert all(row["combined_score"] is not None for row in ranked)


def test_alpha_is_not_selected_by_default() -> None:
    candidates = [
        {"audio_id": "a", "baseline_rank": 1, "retrieval_score": 0.9, "normalized_similarity": 0.9, "ses": {"status": "EXECUTED", "J": {"probability": 0.1}}},
        {"audio_id": "b", "baseline_rank": 2, "retrieval_score": 0.8, "normalized_similarity": 0.8, "ses": {"status": "EXECUTED", "J": {"probability": 0.95}}},
    ]
    ranked, policy = rank_candidates(candidates)
    assert [row["audio_id"] for row in ranked] == ["a", "b"]
    assert all(row["combined_score"] is None for row in ranked)
    assert policy["alpha_status"] == "development_only_not_selected"


def test_search_schema_accepts_minimal_fallback_record() -> None:
    record = {
        "schema_version": "audioquest.search.v1",
        "status": "OK",
        "query": {"query_id": "q", "query_text": "x", "parser_status": "SUPPORTED", "logical_form": None, "ambiguities": [], "unsupported_concepts": []},
        "retrieval": {"schema_version": "audioquest.phase3c.rrf.v1", "views": ["clap_whole"], "candidate_budget_per_view": 50, "rrf_k": 60, "candidate_count": 0, "cache_only": True},
        "ranking": {"mode": "similarity_only_fallback", "combined_score": None, "alpha": None, "alpha_status": "development_only_not_selected", "fallback_reason": "test", "baseline_preserved": True, "calibrated_candidate_count": 0},
        "results": [],
        "provenance": {"created_at": "2026-01-01T00:00:00+00:00", "split": "development", "tcsp_reference_logical_form_used_as_input": False, "acoustic_reference_annotations_used_as_input": False, "detector_source": "frame_mn10", "calibration_status": "unavailable_abstention", "latency_ms": 0.0},
    }
    validate_search(record)


def test_search_schema_rejects_reference_input() -> None:
    record = {
        "schema_version": "audioquest.search.v1",
        "status": "OK",
        "query": {"query_id": "q", "query_text": "x", "parser_status": "SUPPORTED", "logical_form": None, "ambiguities": [], "unsupported_concepts": []},
        "retrieval": {"schema_version": "audioquest.phase3c.rrf.v1", "views": ["clap_whole"], "candidate_budget_per_view": 50, "rrf_k": 60, "candidate_count": 0, "cache_only": True},
        "ranking": {"mode": "similarity_only_fallback", "combined_score": None, "alpha": None, "alpha_status": "development_only_not_selected", "fallback_reason": "test", "baseline_preserved": True, "calibrated_candidate_count": 0},
        "results": [],
        "provenance": {"created_at": "2026-01-01T00:00:00+00:00", "split": "development", "tcsp_reference_logical_form_used_as_input": True, "acoustic_reference_annotations_used_as_input": False, "detector_source": "frame_mn10", "calibration_status": "unavailable_abstention", "latency_ms": 0.0},
    }
    with pytest.raises(ValueError):
        validate_search(record)
