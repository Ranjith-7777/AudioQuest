import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import review.phase2b_backend as backend


def sample_records():
    annotations, queries = backend.load_artifacts()
    audio = annotations[0]
    clip_queries = [query for query in queries if query["audio_id"] == audio["audio_id"]]
    return audio, clip_queries


def review_payload(audio, queries, changed_event=False):
    events = []
    for index, event in enumerate(audio["events"]):
        events.append(
            {
                "event_id": event["event_id"],
                "action": "correct" if changed_event and index == 0 else "accept",
                "observed_class": event["event_class"],
                "observed_start": event["start_seconds"] + (0.02 if changed_event and index == 0 else 0.0),
                "observed_end": event["end_seconds"],
                "audible": "audible",
                "timestamp_status": "corrected" if changed_event and index == 0 else "verified",
                "confidence": "high",
                "notes": "reviewed in test",
            }
        )
    query_payloads = []
    for query in queries:
        result = backend.evaluate_logical_form(query["logical_form"], audio["events"])
        query_payloads.append(
            {
                "query_id": query["query_id"],
                "action": "accept",
                "ambiguity": "supported",
                "counterfactual_correct": "correct" if query["variant"] == "counterfactual" else "not_applicable",
                "relevance_judgment": result["relevance"],
                "notes": "reviewed in test",
            }
        )
    return {"heard": True, "masking_status": "none", "background_notes": "", "notes": ""}, events, [], query_payloads


def test_review_persistence_and_reviewer_isolation(tmp_path):
    db = tmp_path / "review.sqlite3"
    backend.initialize_database(db)
    audio, queries = sample_records()
    clip_fields, events, incidentals, query_payloads = review_payload(audio, queries)
    backend.register_user(db, "reviewer-a", "reviewer")
    backend.save_review(db, "reviewer-a", audio["audio_id"], clip_fields, events, incidentals, query_payloads, submit=False)
    own = backend.get_current_review(db, audio["audio_id"], "reviewer-a")
    other = backend.get_current_review(db, audio["audio_id"], "reviewer-b")
    assert own["clip"]["status"] == "draft"
    assert len(own["events"]) == len(audio["events"])
    assert other == {"clip": None, "events": [], "incidentals": [], "queries": []}
    assert backend.list_clips_for_reviewer(db, "reviewer-b")[0]["status"] == "unreviewed"


def test_adjudication_resolves_disagreement_and_preserves_audit(tmp_path):
    db = tmp_path / "review.sqlite3"
    backend.initialize_database(db)
    audio, queries = sample_records()
    payload_a = review_payload(audio, queries)
    payload_b = review_payload(audio, queries, changed_event=True)
    backend.save_review(db, "reviewer-a", audio["audio_id"], *payload_a, submit=True)
    backend.save_review(db, "reviewer-b", audio["audio_id"], *payload_b, submit=True)
    cases = backend.get_adjudication_cases(db)
    event_cases = [case for case in cases if case["scope"] == "event"]
    assert event_cases
    case = event_cases[0]
    payload = backend.get_adjudication_payload(db, case)
    backend.save_adjudication(db, "adjudicator", case["audio_id"], case["scope"], case["target_id"], "accept_a", payload["reviewer_a"], "A is supported")
    remaining = [item for item in backend.get_adjudication_cases(db) if item["scope"] == "event" and item["target_id"] == case["target_id"]]
    assert remaining == []
    assert backend.validate_review_schema(db) == []
    with backend.connect(db) as connection:
        audit_count = connection.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
    assert audit_count >= 3


def test_regenerate_qrels_requires_adjudicated_reviews_and_uses_rrd_semantics(tmp_path, monkeypatch):
    db = tmp_path / "review.sqlite3"
    backend.initialize_database(db)
    audio, queries = sample_records()
    payload = review_payload(audio, queries)
    backend.save_review(db, "reviewer-a", audio["audio_id"], *payload, submit=True)
    backend.save_review(db, "reviewer-b", audio["audio_id"], *payload, submit=True)
    monkeypatch.setattr(backend, "load_artifacts", lambda: ([audio], queries))
    result = backend.regenerate_adjudicated_qrels(db, require_all=True)
    assert result["status"] == "COMPLETE"
    assert len(result["qrels"]) == len(queries)
    assert all(item["evaluation_semantics"] == "RRD_R07_adjudicated_event_intervals" for item in result["qrels"])
    partial_db = tmp_path / "partial.sqlite3"
    backend.initialize_database(partial_db)
    partial = backend.regenerate_adjudicated_qrels(partial_db, require_all=True)
    assert partial["status"] == "PENDING"
    assert partial["qrels"] == []


def test_split_audit_and_iaa_are_safe_before_reviews(tmp_path):
    db = tmp_path / "review.sqlite3"
    backend.initialize_database(db)
    split_audit = backend.audit_split_boundaries()
    assert split_audit["status"] == "PASS"
    iaa = backend.compute_iaa(db)
    assert iaa["paired_submitted_clips"] == 0
    assert iaa["event_action_cohen_kappa"] is None


def test_export_bundle_is_auditable_when_review_is_incomplete(tmp_path):
    db = tmp_path / "review.sqlite3"
    backend.initialize_database(db)
    bundle = backend.export_bundle(db, tmp_path / "exports", require_complete=False)
    assert bundle["manifest"]["finalized"] is False
    assert bundle["zip_path"].exists()
    names = set()
    import zipfile

    with zipfile.ZipFile(bundle["zip_path"]) as archive:
        names = set(archive.namelist())
    assert {"review_records.json", "adjudications.json", "audit_log.jsonl", "benchmark_manifest.json", "split_audit.json"}.issubset(names)
