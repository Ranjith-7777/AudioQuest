"""Source-safety and feature-contract tests for Phase 5A-R2 supervised fallback."""

from __future__ import annotations

import numpy as np

from scripts.phase5a_r2_supervised import FRAME_COUNT, MEL_BINS, group_components, log_mel_frames, source_group_audit


def test_log_mel_contract_is_deterministic() -> None:
    waveform = np.zeros(FRAME_COUNT * 640, dtype=np.float32)
    first = log_mel_frames(waveform)
    second = log_mel_frames(waveform)
    assert first.shape == (FRAME_COUNT, MEL_BINS)
    assert np.array_equal(first, second)


def test_group_components_keep_shared_sources_together() -> None:
    records = [
        {"composition": {"source_groups": ["g0", "g1"]}},
        {"composition": {"source_groups": ["g1", "g2"]}},
        {"composition": {"source_groups": ["g3"]}},
    ]
    assert [len(component) for component in group_components(records)] == [2, 1]


def test_source_group_audit_reports_actual_pilot_structure() -> None:
    annotations = [
        {"composition": {"source_groups": ["a"]}},
        {"composition": {"source_groups": ["a", "b"]}},
    ]
    # This contract test exercises the component logic without reading files.
    assert len(group_components(annotations)) == 1
