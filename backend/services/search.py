"""Product search orchestration over local index artifacts and research interfaces."""

from __future__ import annotations

import math
import re
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import Settings
from backend.models import AcousticGraph, AudioIndexEntry, AudioRecording, EvidenceSignature, SearchHistory
from backend.schemas import SearchResponse
from backend.services.indexing import _normalize
from backend.services.model_registry import ModelRegistry


TOKEN_RE = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)?")
RRF_K = 60


def _tokens(value: str) -> list[str]:
    return TOKEN_RE.findall(value.lower())


def _bm25(query: str, documents: list[str]) -> np.ndarray:
    q = _tokens(query)
    if not documents:
        return np.zeros(0, dtype=np.float32)
    tokenized = [_tokens(doc) for doc in documents]
    avgdl = max(1.0, sum(len(doc) for doc in tokenized) / len(tokenized))
    df: dict[str, int] = {}
    for doc in tokenized:
        for token in set(doc):
            df[token] = df.get(token, 0) + 1
    result = np.zeros(len(documents), dtype=np.float32)
    for index, doc in enumerate(tokenized):
        counts: dict[str, int] = {}
        for token in doc:
            counts[token] = counts.get(token, 0) + 1
        for token in q:
            if token not in counts:
                continue
            idf = math.log(1.0 + (len(documents) - df.get(token, 0) + 0.5) / (df.get(token, 0) + 0.5))
            tf = counts[token]
            result[index] += idf * (tf * 2.0 / (tf + 1.5 * (0.25 + 0.75 * len(doc) / avgdl)))
    return result


def _rank(scores: np.ndarray, ids: list[str]) -> list[str]:
    return [ids[index] for index in sorted(range(len(ids)), key=lambda index: (-float(scores[index]), ids[index]))]


def _rrf(rankings: dict[str, list[str]], ids: list[str]) -> list[tuple[str, float]]:
    scores = {audio_id: 0.0 for audio_id in ids}
    for ranking in rankings.values():
        for rank, audio_id in enumerate(ranking, start=1):
            scores[audio_id] += 1.0 / (RRF_K + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _cosine(query: np.ndarray, candidate: Path) -> float | None:
    try:
        value = np.asarray(np.load(candidate), dtype=np.float32).reshape(-1)
        denom = float(np.linalg.norm(query) * np.linalg.norm(value))
        return float(np.dot(query, value) / denom) if denom else None
    except Exception:
        return None


def _query_embedding(registry: ModelRegistry, query: str, model_name: str) -> np.ndarray | None:
    loaded = registry.maybe(model_name)
    if not loaded:
        return None
    if model_name == "clap":
        processor, model, torch, device = loaded["processor"], loaded["model"], loaded["torch"], loaded["device"]
        inputs = processor(text=[query], return_tensors="pt", padding=True, truncation=True)
        inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        with torch.inference_mode():
            value = model.text_projection(model.text_model(**inputs).pooler_output)
        return _normalize(value, torch)[0]
    tokenizer, model, torch, device = loaded["tokenizer"], loaded["model"], loaded["torch"], loaded["device"]
    inputs = tokenizer([query], padding=True, truncation=True, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).expand(output.size()).float()
        pooled = (output * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
    return _normalize(pooled, torch)[0]


def _research_interfaces() -> tuple[Any, Any, Any, Any, Any]:
    from scripts.phase4c_tcsp import parse_query
    from scripts.phase5b_scp_tsag import hard_world_from_events
    from scripts.phase5c_scp_tsag_solver import solve_query_world
    from scripts.phase6a_ses import fallback_ses
    return parse_query, hard_world_from_events, solve_query_world, fallback_ses, None


def _reasoning(query_id: str, query_text: str, audio_id: str, graph: dict[str, Any] | None, parsed: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    _, hard_world_from_events, solve_query_world, fallback_ses, _ = _research_interfaces()
    form = parsed.get("logical_form")
    parser_status = parsed.get("status", "UNSUPPORTED")
    reason = "calibrated existence, identity and boundary distributions are unavailable; point-graph reasoning is diagnostic only"
    ses = fallback_ses(form or {}, query_id=query_id, audio_id=audio_id, detector_source="frame_mn10", reason=reason)
    events = []
    for node in (graph or {}).get("nodes", []):
        events.append({"event_id": node.get("event_id"), "event_class": node.get("event_class"), "start_seconds": node.get("start_seconds"), "end_seconds": node.get("end_seconds")})
    solver = None
    if parser_status == "SUPPORTED" and form is not None and graph is not None:
        world = hard_world_from_events(events, known_complete=False)
        solver = solve_query_world(form, world, algorithm="structured_pruning", calibration_status="uncalibrated_point_diagnostic")
    explanation = {
        "parser_status": parser_status,
        "logical_form": form,
        "event_evidence": [{"event_id": node.get("event_id"), "event_class": node.get("event_class"), "start_seconds": node.get("start_seconds"), "end_seconds": node.get("end_seconds"), "raw_score": node.get("raw_score"), "uncertainty": node.get("uncertainty"), "evidence_status": "predicted_point_event_uncalibrated"} for node in (graph or {}).get("nodes", [])],
        "constraint_evidence": [{"predicate_index": index, "operator": predicate.get("op"), "arguments": {key: value for key, value in predicate.items() if key in {"x", "y", "class"}}, "solver_truth": solver.get("truth") if solver else None, "calibrated_probability": None, "evidence_status": "uncalibrated_point_graph_diagnostic"} for index, predicate in enumerate((form or {}).get("predicates", []))],
        "witness_assignments": solver.get("witness_assignments", []) if solver else [],
        "counterfactual_evidence": {"status": "not_scored_calibration_unavailable"},
        "uncertainty": {"status": "uncalibrated_abstention", "detector_failure_is_not_absence": True, "presence_state": (graph or {}).get("presence_state", {}).get("status", "missing_graph")},
        "solver_status": solver.get("status") if solver else "not_executed",
    }
    return ses, explanation


class SearchService:
    def __init__(self, settings: Settings, registry: ModelRegistry) -> None:
        self.settings = settings
        self.registry = registry

    def search(self, session: Session, query_text: str, page: int = 1, page_size: int = 25) -> dict[str, Any]:
        started = time.perf_counter()
        query_id = str(uuid.uuid4())
        try:
            from scripts.phase4c_tcsp import parse_query
            parsed = parse_query(query_text)
        except Exception as exc:
            parsed = {"status": "UNSUPPORTED", "logical_form": None, "ambiguities": [f"parser_error:{type(exc).__name__}"], "unsupported_concepts": []}
        entries = list(session.scalars(select(AudioIndexEntry).join(AudioRecording).where(AudioRecording.status == "active").order_by(AudioRecording.created_at.desc())))
        ids = [entry.audio_id for entry in entries]
        descriptions = [entry.description + " " + " ".join(entry.tags_json or []) for entry in entries]
        rankings: dict[str, list[str]] = {}
        scores_by_view: dict[str, dict[str, float]] = {}
        bm_scores = _bm25(query_text, descriptions)
        rankings["bm25"] = _rank(bm_scores, ids)
        scores_by_view["bm25"] = {audio_id: float(score) for audio_id, score in zip(ids, bm_scores)}
        clap_query = _query_embedding(self.registry, query_text, "clap")
        if clap_query is not None:
            whole_scores: dict[str, float] = {}
            window_scores: dict[str, float] = {}
            for entry in entries:
                if entry.clap_embedding_path:
                    score = _cosine(clap_query, Path(entry.clap_embedding_path))
                    if score is not None:
                        whole_scores[entry.audio_id] = score
                if entry.clap_window_path:
                    try:
                        matrix = np.asarray(np.load(entry.clap_window_path), dtype=np.float32)
                        values = matrix @ clap_query / np.maximum(np.linalg.norm(matrix, axis=1) * np.linalg.norm(clap_query), 1e-9)
                        window_scores[entry.audio_id] = float(np.max(values, initial=-1.0))
                    except Exception:
                        pass
            if whole_scores:
                rankings["clap_whole"] = sorted(whole_scores, key=lambda audio_id: (-whole_scores[audio_id], audio_id))
                scores_by_view["clap_whole"] = whole_scores
            if window_scores:
                rankings["clap_window"] = sorted(window_scores, key=lambda audio_id: (-window_scores[audio_id], audio_id))
                scores_by_view["clap_window"] = window_scores
        mini_query = _query_embedding(self.registry, query_text, "minilm")
        if mini_query is not None:
            dense_scores: dict[str, float] = {}
            for entry in entries:
                if entry.minilm_embedding_path:
                    score = _cosine(mini_query, Path(entry.minilm_embedding_path))
                    if score is not None:
                        dense_scores[entry.audio_id] = score
            if dense_scores:
                rankings["minilm_dense"] = sorted(dense_scores, key=lambda audio_id: (-dense_scores[audio_id], audio_id))
                scores_by_view["minilm_dense"] = dense_scores
        fused = _rrf(rankings, ids)
        max_rrf = fused[0][1] if fused else 0.0
        graph_rows = {row.audio_id: row for row in session.scalars(select(AcousticGraph).where(AcousticGraph.audio_id.in_(ids), AcousticGraph.graph_kind == "predicted_acoustic_graph"))}
        results = []
        for baseline_rank, (audio_id, rrf_score) in enumerate(fused[(page - 1) * page_size : page * page_size], start=(page - 1) * page_size + 1):
            entry = next(item for item in entries if item.audio_id == audio_id)
            parsed_ses, explanation = _reasoning(query_id, query_text, audio_id, graph_rows.get(audio_id).graph_json if graph_rows.get(audio_id) else None, parsed)
            normalized = (rrf_score / max_rrf) if max_rrf else 0.0
            results.append({"rank": baseline_rank, "audio_id": audio_id, "retrieval_score": round(float(normalized), 8), "baseline_rank": baseline_rank, "combined_score": None, "reasoning_status": parsed.get("status", "UNSUPPORTED"), "ses_status": parsed_ses.get("status", "ABSTAINED"), "ses": parsed_ses, "explanation": explanation, "description": entry.description, "tags": entry.tags_json, "available_views": sorted(rankings)})
            session.add(EvidenceSignature(audio_id=audio_id, query_text=query_text, status=parsed_ses.get("status", "ABSTAINED"), calibration_status="uncalibrated_abstention", signature_json={"ses": parsed_ses, "explanation": explanation, "ranking": "similarity_only_fallback"}))
        status = parsed.get("status", "UNSUPPORTED") if parsed.get("status") in {"AMBIGUOUS", "UNSUPPORTED"} else ("OK" if fused else "MISSING_RANKINGS")
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        response = {"schema_version": "audioquest.search.v1", "status": status, "query": {"query_id": query_id, "query_text": query_text, "parser_status": parsed.get("status", "UNSUPPORTED"), "logical_form": parsed.get("logical_form"), "ambiguities": parsed.get("ambiguities", []), "unsupported_concepts": parsed.get("unsupported_concepts", [])}, "retrieval": {"schema_version": "audioquest.product_index.v1", "views": sorted(rankings), "candidate_budget_per_view": 50, "rrf_k": RRF_K, "candidate_count": len(ids), "cache_only": False}, "ranking": {"mode": "similarity_only_fallback", "combined_score": None, "alpha": None, "alpha_status": "not_selected_calibration_pending", "fallback_reason": "calibrated SES is unavailable for product acoustic graphs", "baseline_preserved": True, "calibrated_candidate_count": 0}, "results": results, "provenance": {"created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "split": "product", "tcsp_reference_logical_form_used_as_input": False, "acoustic_reference_annotations_used_as_input": False, "detector_source": "frame_mn10_if_local_ready", "calibration_status": "uncalibrated_abstention", "latency_ms": round(elapsed_ms, 3)}}
        session.add(SearchHistory(query_text=query_text, status=status, result_count=len(results), result_summary_json={"query_id": query_id, "latency_ms": round(elapsed_ms, 3), "views": sorted(rankings), "fallback": True}))
        session.commit()
        return response
