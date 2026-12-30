"""Persistence, adjudication, agreement and export logic for Phase 2B.

The module is intentionally independent of Streamlit so the critical review
state transitions can be tested with temporary SQLite databases. Original
Phase 2 artifacts are read-only inputs. All reviewer edits are persisted in a
separate database and mirrored to an append-only audit log.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import sqlite3
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from jsonschema import Draft7Validator

from scripts.phase2_common import evaluate_logical_form, jsonl_read, sha256_file


PROJECT = Path(__file__).resolve().parents[1]
COMP_ROOT = PROJECT / "datasets" / "processed" / "audioquest_comp_pilot"
AUDIO_ANNOTATIONS = COMP_ROOT / "audio_annotations.jsonl"
QUERY_FAMILIES = COMP_ROOT / "query_families.jsonl"
SCHEMA_PATH = PROJECT / "schemas" / "audioquest_phase2_v1.schema.json"
DEFAULT_DB_PATH = PROJECT / "datasets" / "metadata" / "phase2_review.sqlite3"
EXPORT_ROOT = PROJECT / "datasets" / "metadata" / "phase2_review_exports"
SPLITS = ("development", "calibration", "validation", "test")
TARGET_CLASSES = [
    "Alarm_bell_ringing",
    "Blender",
    "Cat",
    "Dishes",
    "Dog",
    "Electric_shaver_toothbrush",
    "Frying",
    "Running_water",
    "Speech",
    "Vacuum_cleaner",
]
REVIEW_ACTIONS = ("unreviewed", "accept", "reject", "uncertain", "correct")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    return connection


def initialize_database(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    with connect(db_path) as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS reviewer_sessions (
                reviewer_id TEXT PRIMARY KEY,
                role TEXT NOT NULL CHECK(role IN ('reviewer','adjudicator','audit')),
                created_at TEXT NOT NULL,
                last_seen TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS clip_reviews (
                audio_id TEXT NOT NULL,
                reviewer_id TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('draft','submitted')),
                heard INTEGER NOT NULL DEFAULT 0,
                background_notes TEXT NOT NULL DEFAULT '',
                masking_status TEXT NOT NULL DEFAULT 'unreviewed',
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                submitted_at TEXT,
                PRIMARY KEY(audio_id, reviewer_id)
            );
            CREATE TABLE IF NOT EXISTS event_reviews (
                audio_id TEXT NOT NULL,
                reviewer_id TEXT NOT NULL,
                event_id TEXT NOT NULL,
                action TEXT NOT NULL CHECK(action IN ('unreviewed','accept','reject','uncertain','correct')),
                observed_class TEXT,
                observed_start REAL,
                observed_end REAL,
                audible TEXT NOT NULL DEFAULT 'unreviewed',
                timestamp_status TEXT NOT NULL DEFAULT 'unreviewed',
                confidence TEXT NOT NULL DEFAULT 'unreviewed',
                notes TEXT NOT NULL DEFAULT '',
                is_incidental INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(audio_id, reviewer_id, event_id)
            );
            CREATE TABLE IF NOT EXISTS incidental_reviews (
                audio_id TEXT NOT NULL,
                reviewer_id TEXT NOT NULL,
                incidental_id TEXT NOT NULL,
                event_class TEXT NOT NULL,
                observed_start REAL NOT NULL,
                observed_end REAL NOT NULL,
                action TEXT NOT NULL CHECK(action IN ('unreviewed','accept','reject','uncertain','correct')),
                confidence TEXT NOT NULL DEFAULT 'unreviewed',
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(audio_id, reviewer_id, incidental_id)
            );
            CREATE TABLE IF NOT EXISTS query_reviews (
                audio_id TEXT NOT NULL,
                reviewer_id TEXT NOT NULL,
                query_id TEXT NOT NULL,
                action TEXT NOT NULL CHECK(action IN ('unreviewed','accept','reject','uncertain','correct')),
                ambiguity TEXT NOT NULL DEFAULT 'unreviewed',
                counterfactual_correct TEXT NOT NULL DEFAULT 'unreviewed',
                relevance_judgment INTEGER,
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(audio_id, reviewer_id, query_id)
            );
            CREATE TABLE IF NOT EXISTS adjudications (
                adjudication_id INTEGER PRIMARY KEY AUTOINCREMENT,
                audio_id TEXT NOT NULL,
                scope TEXT NOT NULL CHECK(scope IN ('event','incidental','query','clip')),
                target_id TEXT NOT NULL,
                adjudicator_id TEXT NOT NULL,
                decision TEXT NOT NULL CHECK(decision IN ('accept_a','accept_b','corrected','uncertain')),
                resolution_json TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                version INTEGER NOT NULL,
                is_current INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_adjudications_current
                ON adjudications(audio_id, scope, target_id, is_current);
            CREATE TABLE IF NOT EXISTS audit_log (
                audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor_id TEXT NOT NULL,
                action TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_audit_entity ON audit_log(entity_type, entity_id);
            """
        )
        db.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
            ("schema_version", "audioquest.phase2b.review.v1"),
        )
        db.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
            ("original_artifacts_read_only", "true"),
        )


def _row_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def register_user(db_path: Path | str, user_id: str, role: str) -> None:
    user_id = user_id.strip()
    if not user_id:
        raise ValueError("A non-empty reviewer/adjudicator ID is required")
    if role not in {"reviewer", "adjudicator", "audit"}:
        raise ValueError(f"Unsupported role: {role}")
    now = utc_now()
    with connect(db_path) as db:
        db.execute(
            """
            INSERT INTO reviewer_sessions(reviewer_id, role, created_at, last_seen)
            VALUES(?, ?, ?, ?)
            ON CONFLICT(reviewer_id) DO UPDATE SET role=excluded.role, last_seen=excluded.last_seen
            """,
            (user_id, role, now, now),
        )


def load_artifacts() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    annotations = jsonl_read(AUDIO_ANNOTATIONS)
    queries = jsonl_read(QUERY_FAMILIES)
    return annotations, queries


def artifact_maps() -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    annotations, queries = load_artifacts()
    by_audio = {record["audio_id"]: record for record in annotations}
    by_audio_queries: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for query in queries:
        by_audio_queries[query["audio_id"]].append(query)
    return by_audio, dict(by_audio_queries)


def list_clips_for_reviewer(db_path: Path | str, reviewer_id: str) -> list[dict[str, Any]]:
    annotations, _ = load_artifacts()
    with connect(db_path) as db:
        rows = db.execute(
            "SELECT audio_id, status, heard, updated_at FROM clip_reviews WHERE reviewer_id = ?",
            (reviewer_id,),
        ).fetchall()
    own = {row["audio_id"]: dict(row) for row in rows}
    output = []
    for record in annotations:
        review = own.get(record["audio_id"], {})
        output.append(
            {
                "audio_id": record["audio_id"],
                "split": record["split"],
                "reasoning_category": record["reasoning_category"],
                "status": review.get("status", "unreviewed"),
                "heard": bool(review.get("heard", 0)),
                "updated_at": review.get("updated_at", ""),
            }
        )
    return output


def get_reviewer_progress(db_path: Path | str, reviewer_id: str) -> dict[str, int]:
    with connect(db_path) as db:
        row = db.execute(
            """
            SELECT COUNT(*) AS total,
                   SUM(CASE WHEN status='submitted' THEN 1 ELSE 0 END) AS submitted,
                   SUM(CASE WHEN status='draft' THEN 1 ELSE 0 END) AS drafts
            FROM clip_reviews WHERE reviewer_id = ?
            """,
            (reviewer_id,),
        ).fetchone()
    return {key: int(row[key] or 0) for key in ("total", "submitted", "drafts")}


def get_current_review(db_path: Path | str, audio_id: str, reviewer_id: str) -> dict[str, Any]:
    with connect(db_path) as db:
        clip = _row_dict(
            db.execute(
                "SELECT * FROM clip_reviews WHERE audio_id=? AND reviewer_id=?",
                (audio_id, reviewer_id),
            ).fetchone()
        )
        events = [
            dict(row)
            for row in db.execute(
                "SELECT * FROM event_reviews WHERE audio_id=? AND reviewer_id=? ORDER BY event_id",
                (audio_id, reviewer_id),
            ).fetchall()
        ]
        incidentals = [
            dict(row)
            for row in db.execute(
                "SELECT * FROM incidental_reviews WHERE audio_id=? AND reviewer_id=? ORDER BY incidental_id",
                (audio_id, reviewer_id),
            ).fetchall()
        ]
        queries = [
            dict(row)
            for row in db.execute(
                "SELECT * FROM query_reviews WHERE audio_id=? AND reviewer_id=? ORDER BY query_id",
                (audio_id, reviewer_id),
            ).fetchall()
        ]
    return {"clip": clip, "events": events, "incidentals": incidentals, "queries": queries}


def _audit(
    db: sqlite3.Connection,
    actor_id: str,
    action: str,
    entity_type: str,
    entity_id: str,
    payload: Any,
) -> None:
    db.execute(
        "INSERT INTO audit_log(actor_id, action, entity_type, entity_id, payload_json, created_at) VALUES(?,?,?,?,?,?)",
        (actor_id, action, entity_type, entity_id, json.dumps(payload, ensure_ascii=False, sort_keys=True), utc_now()),
    )


def save_review(
    db_path: Path | str,
    reviewer_id: str,
    audio_id: str,
    clip_fields: dict[str, Any],
    events: Iterable[dict[str, Any]],
    incidentals: Iterable[dict[str, Any]],
    queries: Iterable[dict[str, Any]],
    submit: bool,
) -> None:
    now = utc_now()
    status = "submitted" if submit else "draft"
    event_list = [dict(item) for item in events]
    incidental_list = [dict(item) for item in incidentals]
    query_list = [dict(item) for item in queries]
    if submit:
        if not bool(clip_fields.get("heard")):
            raise ValueError("Submit requires an explicit listened/heard confirmation")
        if any(item.get("action", "unreviewed") == "unreviewed" for item in event_list):
            raise ValueError("Submit requires an action for every generated event")
        if any(item.get("action", "unreviewed") == "unreviewed" for item in query_list):
            raise ValueError("Submit requires an action for every displayed query")
        if any(item.get("relevance_judgment") is None for item in query_list):
            raise ValueError("Submit requires a relevant/not relevant judgment for every displayed query")
        if any(item.get("ambiguity", "unreviewed") == "unreviewed" for item in query_list):
            raise ValueError("Submit requires a supported/ambiguous/unsupported query-scope judgment")
        if any(item.get("counterfactual_correct", "unreviewed") == "unreviewed" for item in query_list):
            raise ValueError("Submit requires a transformation judgment for every displayed query")
    with connect(db_path) as db:
        db.execute(
            """
            INSERT INTO clip_reviews(audio_id, reviewer_id, status, heard, background_notes, masking_status, notes, created_at, updated_at, submitted_at)
            VALUES(?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(audio_id, reviewer_id) DO UPDATE SET
              status=excluded.status, heard=excluded.heard, background_notes=excluded.background_notes,
              masking_status=excluded.masking_status, notes=excluded.notes, updated_at=excluded.updated_at,
              submitted_at=excluded.submitted_at
            """,
            (
                audio_id,
                reviewer_id,
                status,
                int(bool(clip_fields.get("heard"))),
                str(clip_fields.get("background_notes", "")),
                str(clip_fields.get("masking_status", "unreviewed")),
                str(clip_fields.get("notes", "")),
                now,
                now,
                now if submit else None,
            ),
        )
        for event in event_list:
            db.execute(
                """
                INSERT INTO event_reviews(audio_id, reviewer_id, event_id, action, observed_class, observed_start, observed_end,
                    audible, timestamp_status, confidence, notes, is_incidental, created_at, updated_at)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(audio_id, reviewer_id, event_id) DO UPDATE SET
                    action=excluded.action, observed_class=excluded.observed_class, observed_start=excluded.observed_start,
                    observed_end=excluded.observed_end, audible=excluded.audible, timestamp_status=excluded.timestamp_status,
                    confidence=excluded.confidence, notes=excluded.notes, updated_at=excluded.updated_at
                """,
                (
                    audio_id, reviewer_id, event["event_id"], event.get("action", "unreviewed"),
                    event.get("observed_class"), event.get("observed_start"), event.get("observed_end"),
                    event.get("audible", "unreviewed"), event.get("timestamp_status", "unreviewed"),
                    event.get("confidence", "unreviewed"), event.get("notes", ""), int(bool(event.get("is_incidental", False))), now, now,
                ),
            )
        for incidental in incidental_list:
            db.execute(
                """
                INSERT INTO incidental_reviews(audio_id, reviewer_id, incidental_id, event_class, observed_start, observed_end,
                    action, confidence, notes, created_at, updated_at)
                VALUES(?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(audio_id, reviewer_id, incidental_id) DO UPDATE SET
                    event_class=excluded.event_class, observed_start=excluded.observed_start, observed_end=excluded.observed_end,
                    action=excluded.action, confidence=excluded.confidence, notes=excluded.notes, updated_at=excluded.updated_at
                """,
                (
                    audio_id, reviewer_id, incidental["incidental_id"], incidental["event_class"], incidental["observed_start"],
                    incidental["observed_end"], incidental.get("action", "unreviewed"), incidental.get("confidence", "unreviewed"),
                    incidental.get("notes", ""), now, now,
                ),
            )
        for query in query_list:
            db.execute(
                """
                INSERT INTO query_reviews(audio_id, reviewer_id, query_id, action, ambiguity, counterfactual_correct,
                    relevance_judgment, notes, created_at, updated_at)
                VALUES(?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(audio_id, reviewer_id, query_id) DO UPDATE SET
                    action=excluded.action, ambiguity=excluded.ambiguity, counterfactual_correct=excluded.counterfactual_correct,
                    relevance_judgment=excluded.relevance_judgment, notes=excluded.notes, updated_at=excluded.updated_at
                """,
                (
                    audio_id, reviewer_id, query["query_id"], query.get("action", "unreviewed"), query.get("ambiguity", "unreviewed"),
                    query.get("counterfactual_correct", "unreviewed"), query.get("relevance_judgment"), query.get("notes", ""), now, now,
                ),
            )
        _audit(
            db,
            reviewer_id,
            "submit_review" if submit else "save_draft",
            "clip_review",
            f"{audio_id}:{reviewer_id}",
            {"clip": clip_fields, "events": event_list, "incidentals": incidental_list, "queries": query_list, "status": status},
        )


def _submitted_reviewers(db: sqlite3.Connection, audio_id: str) -> list[str]:
    return [
        row["reviewer_id"]
        for row in db.execute(
            "SELECT reviewer_id FROM clip_reviews WHERE audio_id=? AND status='submitted' ORDER BY reviewer_id",
            (audio_id,),
        ).fetchall()
    ]


def _latest_adjudication(db: sqlite3.Connection, audio_id: str, scope: str, target_id: str) -> dict[str, Any] | None:
    row = db.execute(
        "SELECT * FROM adjudications WHERE audio_id=? AND scope=? AND target_id=? AND is_current=1 ORDER BY version DESC LIMIT 1",
        (audio_id, scope, target_id),
    ).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["resolution"] = json.loads(result.pop("resolution_json"))
    return result


def _review_signature(row: dict[str, Any] | None, scope: str) -> tuple[Any, ...]:
    if row is None:
        return ("missing",)
    if scope == "event":
        return tuple(row.get(key) for key in ("action", "observed_class", "observed_start", "observed_end", "audible", "timestamp_status", "confidence"))
    if scope == "query":
        return tuple(row.get(key) for key in ("action", "ambiguity", "counterfactual_correct", "relevance_judgment"))
    return tuple(row.get(key) for key in ("event_class", "observed_start", "observed_end", "action", "confidence"))


def get_adjudication_cases(db_path: Path | str) -> list[dict[str, Any]]:
    by_audio, queries_by_audio = artifact_maps()
    cases: list[dict[str, Any]] = []
    with connect(db_path) as db:
        submitted = db.execute(
            "SELECT audio_id, reviewer_id FROM clip_reviews WHERE status='submitted' ORDER BY audio_id, reviewer_id"
        ).fetchall()
        grouped: dict[str, list[str]] = defaultdict(list)
        for row in submitted:
            grouped[row["audio_id"]].append(row["reviewer_id"])
        for audio_id, reviewers in grouped.items():
            if len(reviewers) < 2:
                continue
            a_id, b_id = reviewers[:2]
            event_rows: dict[tuple[str, str], dict[str, Any]] = {}
            for reviewer in (a_id, b_id):
                for row in db.execute(
                    "SELECT * FROM event_reviews WHERE audio_id=? AND reviewer_id=? AND is_incidental=0",
                    (audio_id, reviewer),
                ).fetchall():
                    event_rows[(reviewer, row["event_id"])] = dict(row)
            base_event_ids = [event["event_id"] for event in by_audio[audio_id]["events"]]
            for event_id in base_event_ids:
                a = event_rows.get((a_id, event_id))
                b = event_rows.get((b_id, event_id))
                if _review_signature(a, "event") != _review_signature(b, "event") and _latest_adjudication(db, audio_id, "event", event_id) is None:
                    cases.append({"audio_id": audio_id, "scope": "event", "target_id": event_id, "reviewer_a": a_id, "reviewer_b": b_id})
            query_ids = [query["query_id"] for query in queries_by_audio.get(audio_id, [])]
            query_rows: dict[tuple[str, str], dict[str, Any]] = {}
            for reviewer in (a_id, b_id):
                for row in db.execute(
                    "SELECT * FROM query_reviews WHERE audio_id=? AND reviewer_id=?",
                    (audio_id, reviewer),
                ).fetchall():
                    query_rows[(reviewer, row["query_id"])] = dict(row)
            for query_id in query_ids:
                a = query_rows.get((a_id, query_id))
                b = query_rows.get((b_id, query_id))
                if _review_signature(a, "query") != _review_signature(b, "query") and _latest_adjudication(db, audio_id, "query", query_id) is None:
                    cases.append({"audio_id": audio_id, "scope": "query", "target_id": query_id, "reviewer_a": a_id, "reviewer_b": b_id})
            incidental_ids = {
                row["incidental_id"]
                for reviewer in (a_id, b_id)
                for row in db.execute(
                    "SELECT incidental_id FROM incidental_reviews WHERE audio_id=? AND reviewer_id=?",
                    (audio_id, reviewer),
                ).fetchall()
            }
            for incidental_id in sorted(incidental_ids):
                rows = {}
                for reviewer in (a_id, b_id):
                    row = db.execute(
                        "SELECT * FROM incidental_reviews WHERE audio_id=? AND reviewer_id=? AND incidental_id=?",
                        (audio_id, reviewer, incidental_id),
                    ).fetchone()
                    rows[reviewer] = dict(row) if row else None
                if _review_signature(rows[a_id], "incidental") != _review_signature(rows[b_id], "incidental") and _latest_adjudication(db, audio_id, "incidental", incidental_id) is None:
                    cases.append({"audio_id": audio_id, "scope": "incidental", "target_id": incidental_id, "reviewer_a": a_id, "reviewer_b": b_id})
    return cases


def get_adjudication_payload(db_path: Path | str, case: dict[str, Any]) -> dict[str, Any]:
    audio_id = case["audio_id"]
    a_id, b_id = case["reviewer_a"], case["reviewer_b"]
    with connect(db_path) as db:
        if case["scope"] == "event":
            query = "SELECT * FROM event_reviews WHERE audio_id=? AND reviewer_id=? AND event_id=?"
        elif case["scope"] == "query":
            query = "SELECT * FROM query_reviews WHERE audio_id=? AND reviewer_id=? AND query_id=?"
        else:
            query = "SELECT * FROM incidental_reviews WHERE audio_id=? AND reviewer_id=? AND incidental_id=?"
        a = _row_dict(db.execute(query, (audio_id, a_id, case["target_id"])).fetchone())
        b = _row_dict(db.execute(query, (audio_id, b_id, case["target_id"])).fetchone())
        adjudication = _latest_adjudication(db, audio_id, case["scope"], case["target_id"])
    return {"case": case, "reviewer_a": a, "reviewer_b": b, "adjudication": adjudication}


def save_adjudication(
    db_path: Path | str,
    adjudicator_id: str,
    audio_id: str,
    scope: str,
    target_id: str,
    decision: str,
    resolution: dict[str, Any],
    notes: str = "",
) -> None:
    if decision not in {"accept_a", "accept_b", "corrected", "uncertain"}:
        raise ValueError("Invalid adjudication decision")
    if scope not in {"event", "incidental", "query", "clip"}:
        raise ValueError("Invalid adjudication scope")
    with connect(db_path) as db:
        previous = db.execute(
            "SELECT COALESCE(MAX(version),0) AS version FROM adjudications WHERE audio_id=? AND scope=? AND target_id=?",
            (audio_id, scope, target_id),
        ).fetchone()["version"]
        db.execute(
            "UPDATE adjudications SET is_current=0 WHERE audio_id=? AND scope=? AND target_id=?",
            (audio_id, scope, target_id),
        )
        db.execute(
            """
            INSERT INTO adjudications(audio_id, scope, target_id, adjudicator_id, decision, resolution_json, notes, version, is_current, created_at)
            VALUES(?,?,?,?,?,?,?,?,?,?)
            """,
            (audio_id, scope, target_id, adjudicator_id, decision, json.dumps(resolution, ensure_ascii=False, sort_keys=True), notes, int(previous) + 1, 1, utc_now()),
        )
        _audit(db, adjudicator_id, "adjudicate", scope, f"{audio_id}:{target_id}", {"decision": decision, "resolution": resolution, "notes": notes})


def _consensus_or_adjudication(
    db: sqlite3.Connection,
    audio_id: str,
    scope: str,
    target_id: str,
    table: str,
    key: str,
) -> tuple[dict[str, Any] | None, str]:
    adjudication = _latest_adjudication(db, audio_id, scope, target_id)
    if adjudication is not None:
        return adjudication["resolution"], "adjudication"
    reviewers = _submitted_reviewers(db, audio_id)
    if len(reviewers) < 2:
        return None, "missing_reviewers"
    rows = []
    for reviewer in reviewers[:2]:
        row = db.execute(
            f"SELECT * FROM {table} WHERE audio_id=? AND reviewer_id=? AND {key}=?",
            (audio_id, reviewer, target_id),
        ).fetchone()
        rows.append(dict(row) if row else None)
    if rows[0] is None or rows[1] is None or _review_signature(rows[0], scope) != _review_signature(rows[1], scope):
        return None, "unresolved_disagreement"
    return rows[0], "consensus"


def _resolved_events(db: sqlite3.Connection, audio: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, str]:
    output: list[dict[str, Any]] = []
    for base_event in audio["events"]:
        resolution, source = _consensus_or_adjudication(db, audio["audio_id"], "event", base_event["event_id"], "event_reviews", "event_id")
        if resolution is None or resolution.get("action") not in {"accept", "reject", "correct"}:
            return None, f"event {base_event['event_id']} unresolved"
        if resolution.get("action") == "reject":
            continue
        event = dict(base_event)
        event["event_class"] = resolution.get("observed_class") or event["event_class"]
        event["start_seconds"] = float(resolution.get("observed_start", event["start_seconds"]))
        event["end_seconds"] = float(resolution.get("observed_end", event["end_seconds"]))
        event["human_review_source"] = source
        output.append(event)
    return output, "complete"


def _resolved_incidentals(db: sqlite3.Connection, audio_id: str) -> tuple[list[dict[str, Any]] | None, str]:
    ids = {
        row["incidental_id"]
        for row in db.execute("SELECT incidental_id FROM incidental_reviews WHERE audio_id=?", (audio_id,)).fetchall()
    }
    output = []
    for incidental_id in sorted(ids):
        resolution, source = _consensus_or_adjudication(db, audio_id, "incidental", incidental_id, "incidental_reviews", "incidental_id")
        if resolution is None or resolution.get("action") not in {"accept", "reject", "correct"}:
            return None, f"incidental {incidental_id} unresolved"
        if resolution.get("action") == "reject":
            continue
        output.append(
            {
                "event_id": incidental_id,
                "event_class": resolution["event_class"],
                "start_seconds": float(resolution["observed_start"]),
                "end_seconds": float(resolution["observed_end"]),
                "is_incidental": True,
                "human_review_source": source,
            }
        )
    return output, "complete"


def get_final_clip(db_path: Path | str, audio: dict[str, Any], queries: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, str]:
    with connect(db_path) as db:
        reviewers = _submitted_reviewers(db, audio["audio_id"])
        if len(reviewers) < 2:
            return None, "requires_two_submitted_reviewers"
        clip_rows = [
            db.execute("SELECT * FROM clip_reviews WHERE audio_id=? AND reviewer_id=?", (audio["audio_id"], reviewer)).fetchone()
            for reviewer in reviewers[:2]
        ]
        if not all(row and row["heard"] for row in clip_rows):
            return None, "both_reviewers_must_confirm_listening"
        events, event_status = _resolved_events(db, audio)
        if events is None:
            return None, event_status
        incidentals, incidental_status = _resolved_incidentals(db, audio["audio_id"])
        if incidentals is None:
            return None, incidental_status
        final_queries = []
        for query in queries:
            resolution, source = _consensus_or_adjudication(db, audio["audio_id"], "query", query["query_id"], "query_reviews", "query_id")
            if resolution is None or resolution.get("action") not in {"accept", "reject", "correct"}:
                return None, f"query {query['query_id']} unresolved"
            if resolution.get("ambiguity") != "supported":
                return None, f"query {query['query_id']} not supported as unambiguous"
            if resolution.get("counterfactual_correct") not in {"correct", "incorrect", "not_applicable"}:
                return None, f"query {query['query_id']} counterfactual status unresolved"
            if resolution.get("relevance_judgment") not in {0, 1}:
                return None, f"query {query['query_id']} relevance status unresolved"
            final_queries.append({**query, "human_review_source": source, "review": resolution})
    return {"audio": audio, "events": events + (incidentals or []), "queries": final_queries}, "complete"


def regenerate_adjudicated_qrels(
    db_path: Path | str,
    require_all: bool = True,
) -> dict[str, Any]:
    annotations, queries = load_artifacts()
    by_audio_queries: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for query in queries:
        by_audio_queries[query["audio_id"]].append(query)
    final_by_audio: dict[str, dict[str, Any]] = {}
    pending: dict[str, str] = {}
    for audio in annotations:
        final, status = get_final_clip(db_path, audio, by_audio_queries.get(audio["audio_id"], []))
        if final is None:
            pending[audio["audio_id"]] = status
        else:
            final_by_audio[audio["audio_id"]] = final
    if require_all and pending:
        return {"status": "PENDING", "finalized_clips": len(final_by_audio), "pending": pending, "qrels": []}
    qrels = []
    for query in queries:
        for audio_id, final in final_by_audio.items():
            result = evaluate_logical_form(query["logical_form"], final["events"])
            qrels.append(
                {
                    "schema_version": "audioquest.phase2.schema.v1",
                    "qrel_id": f"{query['query_id']}::{audio_id}",
                    "query_id": query["query_id"],
                    "query_family_id": query["query_family_id"],
                    "audio_id": audio_id,
                    "corpus_id": query["corpus_id"],
                    "split": final["audio"]["split"],
                    "relevance": result["relevance"],
                    "witness_assignments": result["witness_assignments"],
                    "assignment_count": result["assignment_count"],
                    "evaluation_semantics": "RRD_R07_adjudicated_event_intervals",
                    "relevance_status": "adjudicated",
                    "human_review_status": "complete",
                    "counterfactual_not_assumed_negative": query["variant"] == "counterfactual",
                }
            )
    return {"status": "COMPLETE" if not pending else "PARTIAL", "finalized_clips": len(final_by_audio), "pending": pending, "qrels": qrels, "final_annotations": list(final_by_audio.values())}


def _cohen_kappa(values_a: list[Any], values_b: list[Any]) -> float | None:
    pairs = [(a, b) for a, b in zip(values_a, values_b) if a is not None and b is not None]
    if not pairs:
        return None
    observed = sum(a == b for a, b in pairs) / len(pairs)
    labels = sorted({value for pair in pairs for value in pair}, key=str)
    expected = sum(
        (sum(a == label for a, _ in pairs) / len(pairs)) * (sum(b == label for _, b in pairs) / len(pairs))
        for label in labels
    )
    if math.isclose(expected, 1.0):
        return 1.0 if math.isclose(observed, 1.0) else 0.0
    return (observed - expected) / (1.0 - expected)


def compute_iaa(db_path: Path | str) -> dict[str, Any]:
    with connect(db_path) as db:
        submitted = db.execute("SELECT audio_id, reviewer_id FROM clip_reviews WHERE status='submitted' ORDER BY audio_id, reviewer_id").fetchall()
        grouped: dict[str, list[str]] = defaultdict(list)
        for row in submitted:
            grouped[row["audio_id"]].append(row["reviewer_id"])
        pairs = {audio_id: reviewers[:2] for audio_id, reviewers in grouped.items() if len(reviewers) >= 2}
        event_actions_a, event_actions_b = [], []
        class_a, class_b = [], []
        onsets, offsets, ious = [], [], []
        query_rel_a, query_rel_b = [], []
        query_amb_a, query_amb_b = [], []
        for audio_id, reviewers in pairs.items():
            a_id, b_id = reviewers
            events = {
                row["event_id"]: {a_id: dict(row)}
                for row in db.execute("SELECT * FROM event_reviews WHERE audio_id=? AND reviewer_id=? AND is_incidental=0", (audio_id, a_id)).fetchall()
            }
            for row in db.execute("SELECT * FROM event_reviews WHERE audio_id=? AND reviewer_id=? AND is_incidental=0", (audio_id, b_id)).fetchall():
                events.setdefault(row["event_id"], {})[b_id] = dict(row)
            for rows in events.values():
                if a_id in rows and b_id in rows:
                    event_actions_a.append(rows[a_id]["action"])
                    event_actions_b.append(rows[b_id]["action"])
                    class_a.append(rows[a_id].get("observed_class"))
                    class_b.append(rows[b_id].get("observed_class"))
                    if rows[a_id].get("observed_start") is not None and rows[b_id].get("observed_start") is not None:
                        onsets.append(abs(rows[a_id]["observed_start"] - rows[b_id]["observed_start"]))
                    if rows[a_id].get("observed_end") is not None and rows[b_id].get("observed_end") is not None:
                        offsets.append(abs(rows[a_id]["observed_end"] - rows[b_id]["observed_end"]))
                        start = max(rows[a_id].get("observed_start", 0), rows[b_id].get("observed_start", 0))
                        end = min(rows[a_id].get("observed_end", 0), rows[b_id].get("observed_end", 0))
                        union_start = min(rows[a_id].get("observed_start", 0), rows[b_id].get("observed_start", 0))
                        union_end = max(rows[a_id].get("observed_end", 0), rows[b_id].get("observed_end", 0))
                        ious.append(max(0.0, end - start) / max(1e-12, union_end - union_start))
            query_rows: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
            for reviewer in (a_id, b_id):
                for row in db.execute("SELECT * FROM query_reviews WHERE audio_id=? AND reviewer_id=?", (audio_id, reviewer)).fetchall():
                    query_rows[row["query_id"]][reviewer] = dict(row)
            for rows in query_rows.values():
                if a_id in rows and b_id in rows:
                    query_rel_a.append(rows[a_id].get("relevance_judgment"))
                    query_rel_b.append(rows[b_id].get("relevance_judgment"))
                    query_amb_a.append(rows[a_id].get("ambiguity"))
                    query_amb_b.append(rows[b_id].get("ambiguity"))
    return {
        "paired_submitted_clips": len(pairs),
        "event_action_cohen_kappa": _cohen_kappa(event_actions_a, event_actions_b),
        "event_class_cohen_kappa": _cohen_kappa(class_a, class_b),
        "query_relevance_cohen_kappa": _cohen_kappa(query_rel_a, query_rel_b),
        "query_ambiguity_cohen_kappa": _cohen_kappa(query_amb_a, query_amb_b),
        "mean_onset_abs_error_seconds": sum(onsets) / len(onsets) if onsets else None,
        "mean_offset_abs_error_seconds": sum(offsets) / len(offsets) if offsets else None,
        "mean_interval_iou": sum(ious) / len(ious) if ious else None,
        "paired_event_items": len(event_actions_a),
        "paired_query_items": len(query_rel_a),
        "metrics_note": "Cohen's kappa is computed only for paired submitted judgments; no metric is reported for missing pairs.",
    }


def audit_split_boundaries() -> dict[str, Any]:
    annotations, queries = load_artifacts()
    errors: list[str] = []
    group_splits: dict[str, str] = {}
    for audio in annotations:
        for event in audio["events"]:
            group = event["source_group_id"]
            if group in group_splits and group_splits[group] != audio["split"]:
                errors.append(f"source group {group} crosses splits")
            group_splits[group] = audio["split"]
        path = PROJECT / audio["audio_path"]
        if not path.exists():
            errors.append(f"missing audio {audio['audio_id']}")
    family_splits: dict[str, str] = {}
    for query in queries:
        previous = family_splits.setdefault(query["query_family_id"], query["split"])
        if previous != query["split"]:
            errors.append(f"query family {query['query_family_id']} crosses splits")
    return {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "source_group_count": len(group_splits),
        "query_family_count": len(family_splits),
        "clip_count": len(annotations),
        "split_counts": {split: sum(item["split"] == split for item in annotations) for split in SPLITS},
    }


def _jsonl_text(records: Iterable[dict[str, Any]]) -> str:
    return "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records)


def export_bundle(db_path: Path | str, output_root: Path | str = EXPORT_ROOT, require_complete: bool = False) -> dict[str, Any]:
    initialize_database(db_path)
    output_root = Path(output_root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    bundle_dir = output_root / stamp
    bundle_dir.mkdir(parents=True, exist_ok=False)
    with connect(db_path) as db:
        audit_rows = [dict(row) for row in db.execute("SELECT * FROM audit_log ORDER BY audit_id").fetchall()]
        adjudication_rows = [dict(row) for row in db.execute("SELECT * FROM adjudications ORDER BY adjudication_id").fetchall()]
        review_rows = {
            "clip_reviews": [dict(row) for row in db.execute("SELECT * FROM clip_reviews ORDER BY audio_id, reviewer_id").fetchall()],
            "event_reviews": [dict(row) for row in db.execute("SELECT * FROM event_reviews ORDER BY audio_id, reviewer_id, event_id").fetchall()],
            "incidental_reviews": [dict(row) for row in db.execute("SELECT * FROM incidental_reviews ORDER BY audio_id, reviewer_id, incidental_id").fetchall()],
            "query_reviews": [dict(row) for row in db.execute("SELECT * FROM query_reviews ORDER BY audio_id, reviewer_id, query_id").fetchall()],
        }
    result = regenerate_adjudicated_qrels(db_path, require_all=require_complete)
    review_path = bundle_dir / "review_records.json"
    review_path.write_text(json.dumps(review_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (bundle_dir / "adjudications.json").write_text(json.dumps(adjudication_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (bundle_dir / "audit_log.jsonl").write_text(_jsonl_text(audit_rows), encoding="utf-8")
    (bundle_dir / "split_audit.json").write_text(json.dumps(audit_split_boundaries(), indent=2) + "\n", encoding="utf-8")
    if result.get("final_annotations"):
        (bundle_dir / "final_audio_annotations.jsonl").write_text(_jsonl_text(item["audio"] | {"events": item["events"]} for item in result["final_annotations"]), encoding="utf-8")
    if result.get("qrels"):
        (bundle_dir / "adjudicated_qrels.jsonl").write_text(_jsonl_text(result["qrels"]), encoding="utf-8")
    manifest = {
        "schema_version": "audioquest.phase2.schema.v1",
        "review_schema_version": "audioquest.phase2b.review.v1",
        "created_at": utc_now(),
        "status": "FINALIZED" if result.get("status") == "COMPLETE" else "PENDING_HUMAN_REVIEW_OR_ADJUDICATION",
        "finalized": result.get("status") == "COMPLETE",
        "finalized_clips": result.get("finalized_clips", 0),
        "pending_clip_count": len(result.get("pending", {})),
        "pending": result.get("pending", {}),
        "qrel_count": len(result.get("qrels", [])),
        "original_artifacts_preserved": True,
        "review_database": str(Path(db_path).resolve()),
        "split_audit": audit_split_boundaries(),
    }
    (bundle_dir / "benchmark_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in bundle_dir.iterdir():
            archive.write(path, path.name)
    zip_path = bundle_dir.with_suffix(".zip")
    zip_path.write_bytes(zip_buffer.getvalue())
    return {"directory": bundle_dir, "zip_path": zip_path, "manifest": manifest, "zip_bytes": zip_buffer.getvalue(), "result": result}


def validate_review_schema(db_path: Path | str) -> list[str]:
    """Check current review rows for the database-level required fields."""
    errors: list[str] = []
    with connect(db_path) as db:
        for table, required in {
            "clip_reviews": ("audio_id", "reviewer_id", "status"),
            "event_reviews": ("audio_id", "reviewer_id", "event_id", "action"),
            "incidental_reviews": ("audio_id", "reviewer_id", "incidental_id", "action"),
            "query_reviews": ("audio_id", "reviewer_id", "query_id", "action"),
            "adjudications": ("audio_id", "scope", "target_id", "resolution_json"),
        }.items():
            rows = db.execute(f"SELECT * FROM {table}").fetchall()
            for row in rows:
                for field in required:
                    if row[field] is None or row[field] == "":
                        errors.append(f"{table}: missing {field}")
    return errors

