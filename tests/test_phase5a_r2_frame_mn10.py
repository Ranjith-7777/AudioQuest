"""Tests for the Phase 5A-R2 frame_mn10 evaluation contract."""

from __future__ import annotations

import numpy as np

from scripts.phase5a_r2_frame_mn10 import (
    FRAME_SECONDS,
    SCORE_THRESHOLDS,
    decode_segments,
    map_audioset_label,
    prf,
)


def test_strict_mapping_rejects_substring_false_positive() -> None:
    assert map_audioset_label("Bellow", strict=True)[0] is None
    assert map_audioset_label("Bell", strict=True)[0] == "Alarm_bell_ringing"


def test_frame_decoder_preserves_separate_instances() -> None:
    scores = np.zeros(8, dtype=np.float32)
    scores[[1, 2, 5]] = [0.8, 0.7, 0.9]
    indices = np.zeros(8, dtype=np.int32)
    segments = decode_segments(
        {"Dog": scores, **{name: np.zeros(8, dtype=np.float32) for name in ["Alarm_bell_ringing", "Blender", "Cat", "Dishes", "Electric_shaver_toothbrush", "Frying", "Running_water", "Speech", "Vacuum_cleaner"]}},
        {"Dog": indices, **{name: np.zeros(8, dtype=np.int32) for name in ["Alarm_bell_ringing", "Blender", "Cat", "Dishes", "Electric_shaver_toothbrush", "Frying", "Running_water", "Speech", "Vacuum_cleaner"]}},
        ["Dog"],
        0.5,
        8 * FRAME_SECONDS,
    )
    assert len([item for item in segments if item["event_class"] == "Dog"]) == 2
    assert segments[0]["start_seconds"] == 1 * FRAME_SECONDS
    assert segments[0]["end_seconds"] == 3 * FRAME_SECONDS


def test_predefined_thresholds_are_not_empty_or_implicit() -> None:
    assert SCORE_THRESHOLDS == (0.10, 0.20, 0.30, 0.50)
    assert all(0.0 < threshold <= 1.0 for threshold in SCORE_THRESHOLDS)


def test_prf_is_deterministic() -> None:
    assert prf(3, 1, 2) == {"precision": 0.75, "recall": 0.6, "f1": 2 * 0.75 * 0.6 / 1.35}
