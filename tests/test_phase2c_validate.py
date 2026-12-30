import json
import sqlite3
import sys
from pathlib import Path

import pytest


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import scripts.phase2c_validate as phase2c  # noqa: E402


def test_poc_selection_is_exactly_twenty_development_clips():
    annotations, _ = phase2c.load_inputs()
    selected = phase2c.select_poc_clips(annotations, 20)
    assert len(selected) == 20
    assert {item["split"] for item in selected} == {"development"}
    assert selected == sorted(selected, key=lambda item: item["audio_id"])
    with pytest.raises(ValueError, match="exactly 20"):
        phase2c.select_poc_clips(annotations, 19)


def test_poc_records_are_schema_valid_and_do_not_touch_human_db(tmp_path):
    human_db = PROJECT / "datasets" / "metadata" / "phase2_review.sqlite3"
    before = None
    if human_db.exists():
        with sqlite3.connect(human_db) as db:
            before = (
                db.execute("SELECT COUNT(*) FROM clip_reviews").fetchone()[0],
                db.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0],
            )
    summary = phase2c.run_poc(tmp_path / "phase2c", 20)
    assert summary["status"] == "POC_COMPLETE_PENDING_HUMAN_REVIEW"
    assert summary["scope"]["clip_count"] == 20
    assert summary["scope"]["query_count"] == 600
    assert summary["scope"]["qrel_pairs"] == 12_000
    assert summary["schema_validation"]["error_count"] == 0
    assert summary["results"]["query_logical_form_failures"] == 0
    assert summary["results"]["qrel_mismatches"] == 0
    assert summary["results"]["counterfactual_qrels_evaluated"] == 4_000
    assert summary["model_evaluation"]["substantial_download_performed"] is False
    assert summary["split_safety"]["qrel_split_mismatches"] == 0
    assert summary["split_safety"]["test_audio_used_for_model_development"] is False
    assert summary["split_safety"]["model_training_performed"] is False
    assert summary["human_review_policy"]["human_judgments_created"] is False
    assert summary["human_review_policy"]["benchmark_frozen"] is False
    if before is not None:
        with sqlite3.connect(human_db) as db:
            after = (
                db.execute("SELECT COUNT(*) FROM clip_reviews").fetchone()[0],
                db.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0],
            )
        assert after == before

    output = tmp_path / "phase2c"
    assert sum(1 for _ in (output / "ai_clip_validation.jsonl").open(encoding="utf-8")) == 20
    assert sum(1 for _ in (output / "ai_query_validation.jsonl").open(encoding="utf-8")) == 600
    assert sum(1 for _ in (output / "ai_qrel_validation.jsonl").open(encoding="utf-8")) == 12_000
    assert sum(1 for _ in (output / "query_correction_proposals.jsonl").open(encoding="utf-8")) == 40
    queue = [json.loads(line) for line in (output / "final_human_review_queue.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(queue) == 60
    assert queue[0]["priority"] == "priority_1"
    assert queue[0]["scope"] == "query_text_and_logical_form"
    assert all(item["initial_judgments_blinded"] for item in queue)
    manifest = json.loads((output / "selected_clip_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["selected_audio_ids"]) == 20

