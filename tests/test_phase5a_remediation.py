"""Deterministic Phase 5A-R audit and comparison tests."""

from __future__ import annotations

import numpy as np

from scripts.phase5a_remediation import (
    _class_presence_metrics,
    audit_audio_preprocessing,
    audit_matching,
)
from scripts.phase5a_acoustic_graph import build_audio_graph


def test_class_presence_metrics_are_separate_from_temporal_matching() -> None:
    annotations = [
        {
            "audio_id": "dev-000",
            "events": [{"event_id": "e0", "event_class": "Dog", "start_seconds": 4.0, "end_seconds": 5.0}],
        }
    ]
    predictions = {
        "dev-000": [
            {
                "window_index": 0,
                "start_seconds": 0.0,
                "end_seconds": 10.0,
                "all_target_class_scores": {"Dog": 0.9},
            }
        ]
    }
    metrics = _class_presence_metrics(predictions, annotations, 0.1)
    assert metrics["overall"]["f1"] > 0
    assert metrics["by_class"]["Dog"]["tp"] == 1


def test_matching_audit_oracle_self_check_is_perfect() -> None:
    annotations = [
        {
            "audio_id": "dev-001",
            "split": "development",
            "duration_seconds": 10.0,
            "sample_rate": 16000,
            "reasoning_category": "order",
            "events": [{"event_id": "e0", "event_class": "Dog", "start_seconds": 1.0, "end_seconds": 2.0}],
        }
    ]
    graph = build_audio_graph(
        "dev-001",
        np.zeros(160000, dtype=np.float32),
        16000,
        window_predictions=[
            {"window_index": 0, "start_seconds": 1.0, "end_seconds": 2.0, "top_labels": [{"source_label": "Dog", "score": 0.9}]}
        ],
    )
    audit = audit_matching([graph], annotations)
    assert audit["oracle_self_check_f1"] == 1.0


def test_audio_preprocessing_audit_rejects_no_data() -> None:
    # The production audit requires the development manifest; this small
    # contract test verifies the empty input fails explicitly rather than
    # manufacturing summary statistics.
    try:
        audit_audio_preprocessing([])
    except ValueError:
        pass
    else:
        raise AssertionError("empty preprocessing audit should fail explicitly")
