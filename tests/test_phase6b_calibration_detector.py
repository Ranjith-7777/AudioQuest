"""Tests for fixed calibration-only detector proposal infrastructure."""

from __future__ import annotations

import copy

import pytest

from scripts.phase6b_calibration_detector import load_calibration_clips, validate_proposal_record


def proposal_record() -> dict:
    return {
        "schema_version": "audioquest.calibration.detector_proposals.v1",
        "audio_id": "aqc-calibration-0000",
        "split": "calibration",
        "duration_seconds": 10.0,
        "sample_rate": 16000,
        "proposals": [{
            "proposal_id": "aqc-calibration-0000:proposal-0000",
            "event_class": "Dog",
            "source_label": "Bark",
            "start_seconds": 1.0,
            "end_seconds": 1.5,
            "raw_score": 0.4,
            "confidence": {"value": 0.4, "status": "uncalibrated_detector_score", "probability_claim": False},
            "frame_start": 25,
            "frame_end": 38,
        }],
        "provenance": {
            "config_id": "phase5a-r2-frame-mn10-fixed-v1",
            "model": {},
            "runtime_backend": ["CPUExecutionProvider"],
            "input": {},
            "output": {},
            "configuration": {},
            "reference_annotations_used_as_model_input": False,
            "composition_recipes_used_as_model_input": False,
            "human_review_records_used_as_model_input": False,
            "calibration_parameter_fit": False,
            "detector_failure_is_not_absence": True,
            "training_data_overlap_risk": "unknown and not claimed absent",
        },
    }


def test_only_40_calibration_clips_are_selected() -> None:
    clips = load_calibration_clips()
    assert len(clips) == 40
    assert {clip["split"] for clip in clips} == {"calibration"}


def test_raw_proposal_schema_is_valid_and_uncalibrated() -> None:
    record = proposal_record()
    validate_proposal_record(record)
    assert record["proposals"][0]["confidence"]["probability_claim"] is False


def test_non_calibration_or_probability_claims_are_rejected() -> None:
    record = proposal_record()
    record["split"] = "test"
    with pytest.raises(ValueError):
        validate_proposal_record(record)
    record = proposal_record()
    record["proposals"][0]["confidence"]["probability_claim"] = True
    with pytest.raises(ValueError):
        validate_proposal_record(record)
    record = proposal_record()
    record["provenance"]["reference_annotations_used_as_model_input"] = True
    with pytest.raises(ValueError):
        validate_proposal_record(record)
