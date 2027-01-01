"""Calibration-only review persistence for Phase 6B.

This backend intentionally uses a separate SQLite database from the Phase 2B
benchmark review database.  Reviewer reads are blinded to provisional targets
and detector proposals; adjudicators can inspect those machine/provisional
records only after two independent reviewer submissions exist for a clip.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from scripts.phase2_common import jsonl_read


PROJECT = Path(__file__).resolve().parents[1]
CALIBRATION_ROOT = PROJECT / "datasets" / "metadata" / "phase6b_calibration"
CALIBRATION_QUEUE_PATH = CALIBRATION_ROOT / "calibration_queue.jsonl"
CALIBRATION_DB_PATH = PROJECT / "datasets" / "metadata" / "phase6b_calibration_review.sqlite3"
CALIBRATION_SCHEMA_VERSION = "audioquest.phase6b.calibration.review.v1"
QUEUE_SCHEMA_VERSION = "audioquest.calibration.queue.v1"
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


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect(db_path: Path | str = CALIBRATION_DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path), timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("PRAGMA journal_mode = WAL")
    return db


def initialize_calibration_database(db_path: Path | str = CALIBRATION_DB_PATH) -> None:
    with connect(db_path) as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS reviewer_sessions (
                reviewer_id TEXT PRIMARY KEY,
                role TEXT NOT NULL CHECK(role IN ('calibration_reviewer','calibration_adjudicator','calibration_audit')),
                created_at TEXT NOT NULL,
                last_seen TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS calibration_clip_reviews (
                audio_id TEXT NOT NULL,
                reviewer_id TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('draft','submitted')),
                heard INTEGER NOT NULL DEFAULT 0,
                event_review_complete INTEGER NOT NULL DEFAULT 0,
                presence_json TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                submitted_at TEXT,
                PRIMARY KEY(audio_id, reviewer_id)
            );
            CREATE TABLE IF NOT EXISTS calibration_observations (
                audio_id TEXT NOT NULL,
                reviewer_id TEXT NOT NULL,
                observation_id TEXT NOT NULL,
                event_type TEXT NOT NULL CHECK(event_type IN ('target_candidate','incidental','unknown')),
                observed_class TEXT NOT NULL,
                identity_status TEXT NOT NULL CHECK(identity_status IN ('clear','uncertain','unknown')),
                observed_start REAL NOT NULL,
                observed_end REAL NOT NULL,
                confidence TEXT NOT NULL CHECK(confidence IN ('high','medium','low','uncertain')),
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(audio_id, reviewer_id, observation_id)
            );
            CREATE TABLE IF NOT EXISTS calibration_adjudications (
                adjudication_id INTEGER PRIMARY KEY AUTOINCREMENT,
                audio_id TEXT NOT NULL,
                adjudicator_id TEXT NOT NULL,
                decision TEXT NOT NULL CHECK(decision IN ('accept_a','accept_b','corrected','uncertain')),
                resolution_json TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                version INTEGER NOT NULL,
                is_current INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_cal_adjudications_current
                ON calibration_adjudications(audio_id, is_current);
            CREATE TABLE IF NOT EXISTS calibration_audit_log (
                audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor_id TEXT NOT NULL,
                action TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", ("schema_version", CALIBRATION_SCHEMA_VERSION))
        db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", ("machine_recommendations_hidden_until", "two_independent_submissions"))
        db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", ("validation_test_access", "forbidden"))


def register_calibration_user(db_path: Path | str, user_id: str, role: str) -> None:
    user_id = user_id.strip()
    if not user_id:
        raise ValueError("A non-empty calibration reviewer/adjudicator ID is required")
    allowed = {"calibration_reviewer", "calibration_adjudicator", "calibration_audit"}
    if role not in allowed:
        raise ValueError(f"Unsupported calibration role: {role}")
    now = utc_now()
    with connect(db_path) as db:
        db.execute(
            """
            INSERT INTO reviewer_sessions(reviewer_id, role, created_at, last_seen)
            VALUES(?,?,?,?)
            ON CONFLICT(reviewer_id) DO UPDATE SET role=excluded.role, last_seen=excluded.last_seen
            """,
            (user_id, role, now, now),
        )


def load_calibration_queue(path: Path | str = CALIBRATION_QUEUE_PATH) -> list[dict[str, Any]]:
    queue_path = Path(path)
    if not queue_path.exists():
        raise FileNotFoundError(f"Calibration queue is missing; run phase6b_calibration.py prepare: {queue_path}")
    queue = jsonl_read(queue_path)
    if len(queue) != 40:
        raise ValueError(f"Calibration queue must contain exactly 40 clips, found {len(queue)}")
    for item in queue:
        if item.get("schema_version") != QUEUE_SCHEMA_VERSION or item.get("split") != "calibration":
            raise ValueError("Calibration queue contains an invalid schema or non-calibration split")
        if item.get("initial_judgments_blinded") is not True:
            raise ValueError("Calibration queue must keep initial judgments blinded")
    return sorted(queue, key=lambda item: item["audio_id"])


def _audit(db: sqlite3.Connection, actor_id: str, action: str, entity_id: str, payload: Any) -> None:
    db.execute(
        "INSERT INTO calibration_audit_log(actor_id, action, entity_id, payload_json, created_at) VALUES(?,?,?,?,?)",
        (actor_id, action, entity_id, json.dumps(payload, ensure_ascii=False, sort_keys=True), utc_now()),
    )


def list_calibration_clips_for_reviewer(db_path: Path | str, reviewer_id: str, queue: list[dict[str, Any]]) -> list[dict[str, Any]]:
    with connect(db_path) as db:
        rows = db.execute(
            "SELECT audio_id, status, heard, updated_at FROM calibration_clip_reviews WHERE reviewer_id=?",
            (reviewer_id,),
        ).fetchall()
    own = {row["audio_id"]: dict(row) for row in rows}
    return [
        {
            "audio_id": item["audio_id"],
            "split": item["split"],
            "reasoning_category": item["reasoning_category"],
            "status": own.get(item["audio_id"], {}).get("status", "unreviewed"),
            "heard": bool(own.get(item["audio_id"], {}).get("heard", 0)),
            "updated_at": own.get(item["audio_id"], {}).get("updated_at", ""),
        }
        for item in queue
    ]


def calibration_progress(db_path: Path | str, reviewer_id: str, queue: list[dict[str, Any]]) -> dict[str, int]:
    rows = list_calibration_clips_for_reviewer(db_path, reviewer_id, queue)
    return {
        "total": len(rows),
        "submitted": sum(row["status"] == "submitted" for row in rows),
        "drafts": sum(row["status"] == "draft" for row in rows),
    }


def get_current_calibration_review(db_path: Path | str, audio_id: str, reviewer_id: str) -> dict[str, Any]:
    with connect(db_path) as db:
        clip = db.execute("SELECT * FROM calibration_clip_reviews WHERE audio_id=? AND reviewer_id=?", (audio_id, reviewer_id)).fetchone()
        observations = db.execute(
            "SELECT * FROM calibration_observations WHERE audio_id=? AND reviewer_id=? ORDER BY observation_id",
            (audio_id, reviewer_id),
        ).fetchall()
    result = dict(clip) if clip else None
    if result:
        result["presence"] = json.loads(result.pop("presence_json"))
    return {"clip": result, "observations": [dict(row) for row in observations]}


def _submitted_reviewers(db: sqlite3.Connection, audio_id: str) -> list[str]:
    return [
        row["reviewer_id"]
        for row in db.execute(
            "SELECT reviewer_id FROM calibration_clip_reviews WHERE audio_id=? AND status='submitted' ORDER BY reviewer_id",
            (audio_id,),
        ).fetchall()
    ]


def _signature(review: dict[str, Any] | None) -> tuple[Any, ...]:
    if review is None:
        return ("missing",)
    presence = review.get("presence", {})
    observations = review.get("observations", [])
    observation_signature = tuple(
        (
            row.get("observation_id"),
            row.get("event_type"),
            row.get("observed_class"),
            row.get("identity_status"),
            row.get("observed_start"),
            row.get("observed_end"),
            row.get("confidence"),
        )
        for row in observations
    )
    return (
        tuple(sorted(presence.items())),
        bool(review.get("event_review_complete")),
        observation_signature,
        review.get("notes", ""),
    )


def save_calibration_review(
    db_path: Path | str,
    reviewer_id: str,
    audio_id: str,
    clip_fields: dict[str, Any],
    observations: Iterable[dict[str, Any]],
    *,
    submit: bool,
) -> None:
    presence = dict(clip_fields.get("presence", {}))
    missing_classes = [class_name for class_name in TARGET_CLASSES if presence.get(class_name) not in {"present", "absent", "uncertain"}]
    if submit:
        if not bool(clip_fields.get("heard")):
            raise ValueError("Submit requires an explicit complete-listening confirmation")
        if missing_classes:
            raise ValueError(f"Submit requires a presence/absence/uncertain judgment for every ontology class: {missing_classes}")
        if not bool(clip_fields.get("event_review_complete")):
            raise ValueError("Submit requires explicit confirmation that event observations were reviewed")
    observation_list = [dict(item) for item in observations if item.get("observed_class") not in {None, "", "-- none --"}]
    for item in observation_list:
        if item.get("event_type") not in {"target_candidate", "incidental", "unknown"}:
            raise ValueError("Invalid calibration observation event_type")
        if item.get("identity_status") not in {"clear", "uncertain", "unknown"}:
            raise ValueError("Invalid calibration observation identity_status")
        start, end = float(item.get("observed_start", -1)), float(item.get("observed_end", -1))
        if not 0.0 <= start < end <= 10.0:
            raise ValueError(f"Invalid calibration event interval: {start}, {end}")
    now = utc_now()
    status = "submitted" if submit else "draft"
    with connect(db_path) as db:
        db.execute(
            """
            INSERT INTO calibration_clip_reviews(audio_id, reviewer_id, status, heard, event_review_complete, presence_json, notes, created_at, updated_at, submitted_at)
            VALUES(?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(audio_id, reviewer_id) DO UPDATE SET
                status=excluded.status, heard=excluded.heard, event_review_complete=excluded.event_review_complete,
                presence_json=excluded.presence_json, notes=excluded.notes, updated_at=excluded.updated_at,
                submitted_at=excluded.submitted_at
            """,
            (
                audio_id,
                reviewer_id,
                status,
                int(bool(clip_fields.get("heard"))),
                int(bool(clip_fields.get("event_review_complete"))),
                json.dumps(presence, ensure_ascii=False, sort_keys=True),
                str(clip_fields.get("notes", "")),
                now,
                now,
                now if submit else None,
            ),
        )
        db.execute("DELETE FROM calibration_observations WHERE audio_id=? AND reviewer_id=?", (audio_id, reviewer_id))
        for item in observation_list:
            db.execute(
                """
                INSERT INTO calibration_observations(audio_id, reviewer_id, observation_id, event_type, observed_class, identity_status, observed_start, observed_end, confidence, notes, created_at, updated_at)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    audio_id,
                    reviewer_id,
                    str(item["observation_id"]),
                    item["event_type"],
                    str(item["observed_class"]),
                    item["identity_status"],
                    float(item["observed_start"]),
                    float(item["observed_end"]),
                    item.get("confidence", "uncertain"),
                    str(item.get("notes", "")),
                    now,
                    now,
                ),
            )
        _audit(db, reviewer_id, "submit_calibration_review" if submit else "save_calibration_draft", audio_id, {"status": status, "presence": presence, "observation_count": len(observation_list)})


def get_calibration_adjudication_cases(db_path: Path | str, queue: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cases = []
    with connect(db_path) as db:
        for item in queue:
            reviewers = _submitted_reviewers(db, item["audio_id"])
            if len(reviewers) < 2:
                continue
            reviews = []
            for reviewer in reviewers[:2]:
                row = db.execute("SELECT * FROM calibration_clip_reviews WHERE audio_id=? AND reviewer_id=?", (item["audio_id"], reviewer)).fetchone()
                data = dict(row)
                data["presence"] = json.loads(data.pop("presence_json"))
                data["reviewer_id"] = reviewer
                data["observations"] = [
                    dict(obs)
                    for obs in db.execute("SELECT * FROM calibration_observations WHERE audio_id=? AND reviewer_id=? ORDER BY observation_id", (item["audio_id"], reviewer)).fetchall()
                ]
                reviews.append(data)
            current = db.execute("SELECT 1 FROM calibration_adjudications WHERE audio_id=? AND is_current=1", (item["audio_id"],)).fetchone()
            if current is None and _signature(reviews[0]) != _signature(reviews[1]):
                cases.append({"audio_id": item["audio_id"], "reviewer_a": reviewers[0], "reviewer_b": reviewers[1], "scope": "clip"})
    return cases


def get_calibration_adjudication_payload(db_path: Path | str, case: dict[str, Any], queue: list[dict[str, Any]]) -> dict[str, Any]:
    item = next(item for item in queue if item["audio_id"] == case["audio_id"])
    with connect(db_path) as db:
        reviews = []
        for reviewer in (case["reviewer_a"], case["reviewer_b"]):
            row = db.execute("SELECT * FROM calibration_clip_reviews WHERE audio_id=? AND reviewer_id=?", (case["audio_id"], reviewer)).fetchone()
            data = dict(row) if row else None
            if data:
                data["presence"] = json.loads(data.pop("presence_json"))
                data["observations"] = [
                    dict(obs)
                    for obs in db.execute("SELECT * FROM calibration_observations WHERE audio_id=? AND reviewer_id=? ORDER BY observation_id", (case["audio_id"], reviewer)).fetchall()
                ]
            reviews.append(data)
    return {
        "case": case,
        "reviewer_a": reviews[0],
        "reviewer_b": reviews[1],
        "machine_recommendations": {
            "exposure_status": "allowed_after_two_independent_submissions",
            "provisional_target_events": item.get("target_event_slots", []),
            "detector_proposals": item.get("detector_proposals", []),
            "detector_proposal_status": item.get("detector_proposal_status", "unknown"),
        },
    }


def save_calibration_adjudication(
    db_path: Path | str,
    adjudicator_id: str,
    audio_id: str,
    decision: str,
    resolution: dict[str, Any],
    notes: str = "",
) -> None:
    if decision not in {"accept_a", "accept_b", "corrected", "uncertain"}:
        raise ValueError("Invalid calibration adjudication decision")
    with connect(db_path) as db:
        previous = db.execute("SELECT COALESCE(MAX(version),0) AS version FROM calibration_adjudications WHERE audio_id=?", (audio_id,)).fetchone()["version"]
        db.execute("UPDATE calibration_adjudications SET is_current=0 WHERE audio_id=?", (audio_id,))
        db.execute(
            "INSERT INTO calibration_adjudications(audio_id, adjudicator_id, decision, resolution_json, notes, version, is_current, created_at) VALUES(?,?,?,?,?,?,?,?)",
            (audio_id, adjudicator_id, decision, json.dumps(resolution, ensure_ascii=False, sort_keys=True), notes, int(previous) + 1, 1, utc_now()),
        )
        _audit(db, adjudicator_id, "adjudicate_calibration_clip", audio_id, {"decision": decision, "resolution": resolution, "notes": notes})


def calibration_metrics_status(db_path: Path | str, queue: list[dict[str, Any]]) -> dict[str, Any]:
    with connect(db_path) as db:
        submitted = db.execute("SELECT COUNT(*) FROM calibration_clip_reviews WHERE status='submitted'").fetchone()[0]
        adjudicated = db.execute("SELECT COUNT(DISTINCT audio_id) FROM calibration_adjudications WHERE is_current=1").fetchone()[0]
    return {
        "schema_version": "audioquest.calibration.metrics.v1",
        "status": "READY_FOR_COMPUTATION" if adjudicated else "NOT_COMPUTED_NO_ADJUDICATED_HUMAN_RECORDS",
        "clip_count": len(queue),
        "submitted_review_rows": int(submitted),
        "adjudicated_clips": int(adjudicated),
        "event_existence": {"brier_score": None, "reliability_diagram": None},
        "class_identity": {"accuracy": None, "macro_f1": None, "confusion_matrix": None},
        "boundary_residuals": {"onset_mae_seconds": None, "offset_mae_seconds": None, "coverage": None},
        "presence_state": {"brier_score": None, "ece": None, "coherence_violations": None},
        "uncertainty_coverage": {"interval_coverage": None, "abstention_coverage": None},
        "policy": {
            "fit_allowed": False,
            "requires_two_independent_reviews_and_adjudication": True,
            "unverified_records_are_excluded": True,
            "detector_miss_is_not_absence": True,
            "D01_presence_states_must_be_complementary": True,
            "D05_identity_and_thresholds_require_calibration_gate": True,
        },
    }
