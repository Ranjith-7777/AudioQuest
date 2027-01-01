"""Phase 5A graph schema and deterministic construction tests."""

from __future__ import annotations

import json

import numpy as np
from jsonschema import Draft7Validator

from scripts.phase5a_acoustic_graph import (
    GRAPH_SCHEMA_PATH,
    build_oracle_graph,
    build_audio_graph,
    evaluate_graphs,
    interval_iou,
    map_audioset_label,
    make_windows,
    validate_graphs,
)


def _window_predictions() -> list[dict]:
    return [
        {
            "window_index": 0,
            "start_seconds": 0.0,
            "end_seconds": 5.0,
            "top_labels": [
                {"source_label": "Dog", "score": 0.91},
                {"source_label": "Speech", "score": 0.20},
            ],
        },
        {
            "window_index": 1,
            "start_seconds": 2.5,
            "end_seconds": 7.5,
            "top_labels": [
                {"source_label": "Dog", "score": 0.88},
                {"source_label": "Speech", "score": 0.18},
            ],
        },
        {
            "window_index": 2,
            "start_seconds": 5.0,
            "end_seconds": 10.0,
            "top_labels": [
                {"source_label": "Cat", "score": 0.77},
            ],
        },
    ]


def test_graph_schema_round_trip_and_valid_intervals() -> None:
    waveform = np.zeros(160000, dtype=np.float32)
    graph = build_audio_graph(
        "dev-000",
        waveform,
        16000,
        window_predictions=_window_predictions(),
        model={"model_id": "test"},
        configuration={"score_threshold": 0.1},
    )
    schema = json.loads(GRAPH_SCHEMA_PATH.read_text(encoding="utf-8"))
    errors = list(Draft7Validator(schema).iter_errors(graph))
    assert errors == []
    assert json.loads(json.dumps(graph, sort_keys=True)) == graph
    validate_graphs([graph])


def test_same_class_predictions_keep_distinct_event_ids() -> None:
    waveform = np.zeros(160000, dtype=np.float32)
    predictions = [
        {"window_index": 0, "start_seconds": 0.0, "end_seconds": 2.0, "top_labels": [{"source_label": "Dog", "score": 0.90}]},
        {"window_index": 1, "start_seconds": 4.0, "end_seconds": 6.0, "top_labels": [{"source_label": "Dog", "score": 0.85}]},
    ]
    graph = build_audio_graph("dev-001", waveform, 16000, window_predictions=predictions)
    dogs = [node for node in graph["nodes"] if node["event_class"] == "Dog"]
    assert len(dogs) == 2
    assert dogs[0]["event_id"] != dogs[1]["event_id"]


def test_graph_construction_is_deterministic() -> None:
    waveform = np.zeros(160000, dtype=np.float32)
    first = build_audio_graph("dev-002", waveform, 16000, window_predictions=_window_predictions())
    second = build_audio_graph("dev-002", waveform, 16000, window_predictions=_window_predictions())
    assert first == second


def test_presence_is_deferred_and_detector_failure_is_not_absence() -> None:
    graph = build_audio_graph("dev-003", np.zeros(160000, dtype=np.float32), 16000, window_predictions=[])
    assert graph["nodes"] == []
    assert graph["presence_state"]["status"] == "deferred_D01"
    assert graph["presence_state"]["detector_failure_is_not_absence"] is True


def test_mapping_is_conservative_for_generic_audio_labels() -> None:
    assert map_audioset_label("Electric toothbrush") == ("Electric_shaver_toothbrush", "heuristic_supported")
    assert map_audioset_label("Water") == (None, "unmapped")
    assert map_audioset_label("Unknown machine") == (None, "unmapped")
    assert map_audioset_label("Bellow", strict=True) == (None, "unmapped")
    assert map_audioset_label("Cattle", strict=True) == (None, "unmapped")


def test_window_boundaries_and_interval_iou_are_deterministic() -> None:
    windows = make_windows(np.zeros(160000, dtype=np.float32), 16000, 5.0, 2.5)
    assert [(item[1], item[2]) for item in windows] == [(0.0, 5.0), (2.5, 7.5), (5.0, 10.0)]
    assert interval_iou(0.0, 2.0, 1.0, 3.0) == 1.0 / 3.0


def test_oracle_graph_is_separate_and_matching_metrics_are_deterministic() -> None:
    annotation = {
        "audio_id": "dev-004",
        "split": "development",
        "duration_seconds": 10.0,
        "sample_rate": 16000,
        "reasoning_category": "mixed_binding",
        "events": [
            {"event_id": "event-01", "event_class": "Dog", "start_seconds": 1.0, "end_seconds": 2.0},
            {"event_id": "event-02", "event_class": "Dog", "start_seconds": 6.0, "end_seconds": 7.0},
        ],
    }
    oracle = build_oracle_graph(annotation)
    assert oracle["graph_kind"] == "oracle_diagnostic_graph"
    assert all(node["source"] == "provisional_annotation_oracle" for node in oracle["nodes"])
    predicted = build_audio_graph(
        "dev-004",
        np.zeros(160000, dtype=np.float32),
        16000,
        window_predictions=[
            {"window_index": 0, "start_seconds": 1.0, "end_seconds": 2.0, "top_labels": [{"source_label": "Dog", "score": 0.9}]},
            {"window_index": 1, "start_seconds": 6.0, "end_seconds": 7.0, "top_labels": [{"source_label": "Dog", "score": 0.8}]},
        ],
    )
    metrics = evaluate_graphs([predicted], [annotation], 0.3)
    assert metrics["overall"]["event_detection"]["f1"] == 1.0
    assert metrics["by_event_class"]["Dog"]["matched_event_count"] == 2
