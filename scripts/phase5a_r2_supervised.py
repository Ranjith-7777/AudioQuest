"""Phase 5A-R2 source-safe lightweight supervised detector.

The pilot clips are used only as one source-isolated outer evaluation fold.
Because all 100 clips are connected by shared source groups, a conventional
five-way clip OOF split is invalid and is refused. Training mixtures are built
from eligible development source rows whose source groups are absent from the
evaluation clips. No calibration, validation or test source is read.

The implementation intentionally avoids torchaudio/librosa: deterministic
40-ms log-Mel frames are computed with NumPy/SciPy and a small PyTorch
CNN-GRU predicts the ten approved classes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("Phase 5A-R2 supervised detector requires torch") from exc

try:
    from scripts.phase2_common import read_audio
    from scripts.phase3a_clap_baseline import PROJECT, load_development_inputs
    from scripts.phase5a_acoustic_graph import PILOT_CLASSES, evaluate_graphs, load_development_annotations
    from scripts.phase5a_r2_frame_mn10 import graphs_from_segments
except ModuleNotFoundError:  # pragma: no cover
    from phase2_common import read_audio
    from phase3a_clap_baseline import PROJECT, load_development_inputs
    from phase5a_acoustic_graph import PILOT_CLASSES, evaluate_graphs, load_development_annotations
    from phase5a_r2_frame_mn10 import graphs_from_segments


OUTPUT_ROOT = PROJECT / "tmp" / "phase5a_r2_supervised"
SOURCE_MANIFEST = PROJECT / "datasets" / "metadata" / "phase2_source_manifest.json"
TARGET_SAMPLE_RATE = 16000
DURATION_SECONDS = 10.0
FRAME_SECONDS = 0.040
FRAME_SAMPLES = int(TARGET_SAMPLE_RATE * FRAME_SECONDS)
FRAME_COUNT = int(DURATION_SECONDS / FRAME_SECONDS)
MEL_BINS = 64
SEED = 20260211
INNER_FOLD_COUNT = 5
TRAIN_MIXTURES = 240
EPOCHS = 6
BATCH_SIZE = 16


def json_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def jsonl_dump(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def group_components(records: list[dict[str, Any]]) -> list[list[int]]:
    groups = [set(record.get("composition", {}).get("source_groups", [])) for record in records]
    adjacency = [set() for _ in records]
    for index in range(len(records)):
        for previous in range(index):
            if groups[index] & groups[previous]:
                adjacency[index].add(previous)
                adjacency[previous].add(index)
    seen: set[int] = set()
    components: list[list[int]] = []
    for index in range(len(records)):
        if index in seen:
            continue
        stack = [index]
        seen.add(index)
        component: list[int] = []
        while stack:
            current = stack.pop()
            component.append(current)
            for neighbor in adjacency[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        components.append(sorted(component))
    return sorted(components, key=lambda component: (component[0], len(component)))


def source_group_audit(annotations: list[dict[str, Any]]) -> dict[str, Any]:
    manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    records = [record for record in manifest["records"] if record.get("eligible") and record.get("split") == "development"]
    eval_groups = sorted({group for annotation in annotations for group in annotation.get("composition", {}).get("source_groups", [])})
    candidate_groups = sorted({record["source_group_id"] for record in records} - set(eval_groups))
    components = group_components(annotations)
    # Assign source-safe training groups to deterministic inner folds. These
    # folds are for training-data diagnostics; the pilot remains one outer OOF
    # fold because its clips cannot be separated without leakage.
    fold_groups: dict[str, list[str]] = {str(index): [] for index in range(INNER_FOLD_COUNT)}
    group_sizes = defaultdict(int)
    for record in records:
        if record["source_group_id"] in candidate_groups:
            group_sizes[record["source_group_id"]] += 1
    loads = [0] * INNER_FOLD_COUNT
    for group in sorted(candidate_groups, key=lambda item: (-group_sizes[item], item)):
        fold = min(range(INNER_FOLD_COUNT), key=lambda index: (loads[index], index))
        fold_groups[str(fold)].append(group)
        loads[fold] += group_sizes[group]
    return {
        "manifest_records_read": len(records),
        "manifest_split_restriction": "development",
        "evaluation_clip_count": len(annotations),
        "evaluation_source_group_count": len(eval_groups),
        "candidate_training_source_group_count": len(candidate_groups),
        "evaluation_source_groups_excluded_from_training": True,
        "pilot_source_components": len(components),
        "pilot_component_sizes": [len(component) for component in components],
        "valid_five_way_clip_oof_split": len(components) >= INNER_FOLD_COUNT and max(len(component) for component in components) < len(annotations),
        "inner_training_group_folds": fold_groups,
        "inner_fold_record_loads": loads,
        "decision": "source_isolated_single_outer_fold_required" if len(components) == 1 else "five_way_clip_oof_available",
        "reason": "All pilot clips share a transitive source-group component; assigning them to multiple clip folds would put related recordings in different folds.",
    }


def load_training_records(excluded_groups: set[str]) -> list[dict[str, Any]]:
    manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    records = [
        record for record in manifest["records"]
        if record.get("eligible") and record.get("split") == "development" and record.get("source_group_id") not in excluded_groups
    ]
    if not records:
        raise RuntimeError("No source-safe development records remain after exclusion")
    for record in records:
        path = PROJECT / record["relative_path"]
        if not path.exists():
            raise FileNotFoundError(f"Missing eligible development source audio: {path}")
    return records


def mel_filterbank(sample_rate: int = TARGET_SAMPLE_RATE, n_fft: int = FRAME_SAMPLES, n_mels: int = MEL_BINS) -> np.ndarray:
    def hz_to_mel(value: float) -> float:
        return 2595.0 * np.log10(1.0 + value / 700.0)
    def mel_to_hz(value: float) -> float:
        return 700.0 * (10 ** (value / 2595.0) - 1.0)
    mel_points = np.linspace(hz_to_mel(0.0), hz_to_mel(sample_rate / 2), n_mels + 2)
    bins = np.floor((n_fft + 1) * np.array([mel_to_hz(value) for value in mel_points]) / sample_rate).astype(int)
    filters = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for index in range(n_mels):
        left, center, right = bins[index : index + 3]
        if center <= left or right <= center:
            continue
        filters[index, left:center] = np.linspace(0.0, 1.0, center - left, endpoint=False)
        filters[index, center:right] = np.linspace(1.0, 0.0, right - center, endpoint=False)
    return filters


MEL_FILTERS = mel_filterbank()


def log_mel_frames(waveform: np.ndarray) -> np.ndarray:
    """Return [250, 64] deterministic 40-ms log-Mel frames."""
    values = np.asarray(waveform, dtype=np.float32)
    target = FRAME_COUNT * FRAME_SAMPLES
    padded = np.zeros(target, dtype=np.float32)
    padded[: min(len(values), target)] = values[:target]
    frames = padded.reshape(FRAME_COUNT, FRAME_SAMPLES)
    window = np.hanning(FRAME_SAMPLES).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(frames * window[None, :], axis=1)) ** 2
    mel = spectrum @ MEL_FILTERS.T
    return np.log(np.maximum(mel, 1e-8)).astype(np.float32)


def read_source(record: dict[str, Any]) -> np.ndarray:
    waveform, sample_rate = read_audio(PROJECT / record["relative_path"], target_sr=TARGET_SAMPLE_RATE)
    if sample_rate != TARGET_SAMPLE_RATE:
        raise ValueError("source resampling failed")
    return waveform.astype(np.float32, copy=False)


def make_strong_mixture(event_records: list[dict[str, Any]], background_records: list[dict[str, Any]], seed: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    audio = np.zeros(FRAME_COUNT * FRAME_SAMPLES, dtype=np.float32)
    labels = np.zeros((FRAME_COUNT, len(PILOT_CLASSES)), dtype=np.float32)
    selected_events = []
    if not event_records:
        raise ValueError("source-safe foreground pool is required")
    background = None
    if background_records:
        background = background_records[int(rng.integers(0, len(background_records)))]
        background_audio = read_source(background)
        if len(background_audio) > len(audio):
            start = int(rng.integers(0, len(background_audio) - len(audio) + 1))
            background_audio = background_audio[start : start + len(audio)]
        audio[: len(background_audio)] += background_audio[: len(audio)] * np.float32(0.15)
    else:
        # All eligible development background groups occur in the evaluation
        # pilot. Use deterministic synthetic noise rather than leaking any
        # recorded background into training.
        audio += rng.normal(0.0, 0.003, size=len(audio)).astype(np.float32)
    event_count = int(rng.integers(1, 4))
    for _ in range(event_count):
        event = event_records[int(rng.integers(0, len(event_records)))]
        class_name = event.get("event_class")
        if class_name not in PILOT_CLASSES:
            continue
        source_audio = read_source(event)
        max_samples = min(len(source_audio), int(rng.uniform(0.35, 2.5) * TARGET_SAMPLE_RATE))
        if max_samples <= 0:
            continue
        crop_start = int(rng.integers(0, max(1, len(source_audio) - max_samples + 1)))
        crop = source_audio[crop_start : crop_start + max_samples]
        insert = int(rng.uniform(0.25, 8.75) * TARGET_SAMPLE_RATE)
        insert = min(insert, len(audio) - len(crop))
        gain = np.float32(rng.uniform(0.15, 0.65))
        audio[insert : insert + len(crop)] += crop * gain
        start_frame = max(0, insert // FRAME_SAMPLES)
        end_frame = min(FRAME_COUNT, int(np.ceil((insert + len(crop)) / FRAME_SAMPLES)))
        labels[start_frame:end_frame, PILOT_CLASSES.index(class_name)] = 1.0
        selected_events.append({"source_group_id": event["source_group_id"], "event_class": class_name, "start_frame": start_frame, "end_frame": end_frame})
    peak = float(np.max(np.abs(audio), initial=0.0))
    if peak > 0.95:
        audio *= np.float32(0.95 / peak)
    return audio, labels, {"background_group_id": background["source_group_id"] if background else None, "background_type": "eligible_recorded_source" if background else "deterministic_gaussian_noise", "events": selected_events, "seed": seed}


class TinySED(nn.Module):
    def __init__(self, class_count: int = len(PILOT_CLASSES)) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d((1, 4)),
        )
        self.temporal = nn.GRU(32 * (MEL_BINS // 4), 32, batch_first=True)
        self.head = nn.Linear(32, class_count)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(features.unsqueeze(1)).transpose(1, 2).contiguous()
        batch, frames, channels, bins = hidden.shape
        hidden = hidden.reshape(batch, frames, channels * bins)
        sequence, _ = self.temporal(hidden)
        return self.head(sequence)


def make_training_set(records: list[dict[str, Any]], count: int, seed: int) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    foreground = [record for record in records if record.get("role") == "foreground" and record.get("event_class") in PILOT_CLASSES]
    backgrounds = [record for record in records if record.get("role") == "background"]
    if not foreground:
        raise RuntimeError("Need source-safe eligible foreground records")
    features = []
    labels = []
    provenance = []
    for index in range(count):
        waveform, target, recipe = make_strong_mixture(foreground, backgrounds, seed + index)
        features.append(log_mel_frames(waveform))
        labels.append(target)
        provenance.append(recipe)
    return np.stack(features), np.stack(labels), provenance


def train_model(features: np.ndarray, labels: np.ndarray, seed: int) -> tuple[TinySED, list[dict[str, float]], float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    model = TinySED()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    criterion = nn.BCEWithLogitsLoss()
    x = torch.from_numpy(features)
    y = torch.from_numpy(labels)
    generator = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    history: list[dict[str, float]] = []
    started = time.perf_counter()
    model.train()
    for epoch in range(EPOCHS):
        losses = []
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses))})
    return model.eval(), history, time.perf_counter() - started


def model_segments(model: TinySED, clips: list[dict[str, Any]], score_threshold: float) -> tuple[dict[str, list[dict[str, Any]]], float]:
    if not 0.0 < score_threshold <= 1.0:
        raise ValueError("score_threshold must be in (0, 1]")
    started = time.perf_counter()
    result: dict[str, list[dict[str, Any]]] = {}
    with torch.inference_mode():
        for clip in clips:
            waveform, sample_rate = read_audio(PROJECT / clip["audio_path"], target_sr=TARGET_SAMPLE_RATE)
            if sample_rate != TARGET_SAMPLE_RATE:
                raise ValueError("evaluation audio sample rate mismatch")
            logits = model(torch.from_numpy(log_mel_frames(waveform))[None, ...])[0].numpy()
            scores = 1.0 / (1.0 + np.exp(-logits))
            segments = []
            for class_index, class_name in enumerate(PILOT_CLASSES):
                positive = scores[:, class_index] >= score_threshold
                start = None
                for index in range(FRAME_COUNT + 1):
                    active = index < FRAME_COUNT and bool(positive[index])
                    if active and start is None: start = index
                    if start is not None and (not active or index == FRAME_COUNT):
                        end = index
                        if end > start:
                            peak = start + int(np.argmax(scores[start:end, class_index]))
                            segments.append({"event_class": class_name, "source_label": class_name, "start_seconds": start * FRAME_SECONDS, "end_seconds": end * FRAME_SECONDS, "score": float(scores[peak, class_index]), "frame_start": start, "frame_end": end})
                        start = None
            result[clip["audio_id"]] = sorted(segments, key=lambda item: (item["start_seconds"], item["event_class"]))
    return result, time.perf_counter() - started


def run(output_root: Path = OUTPUT_ROOT) -> dict[str, Any]:
    clips, _, _ = load_development_inputs()
    annotations = load_development_annotations({clip["audio_id"] for clip in clips})
    audit = source_group_audit(annotations)
    if audit["valid_five_way_clip_oof_split"]:
        raise RuntimeError("Unexpectedly found a five-way clip split; this script is intentionally scoped to the audited source-isolated fold")
    excluded_groups = {group for annotation in annotations for group in annotation.get("composition", {}).get("source_groups", [])}
    training_records = load_training_records(excluded_groups)
    features, labels, provenance = make_training_set(training_records, TRAIN_MIXTURES, SEED)
    model, learning_curve, train_seconds = train_model(features, labels, SEED)
    score_thresholds = (0.10, 0.20, 0.30, 0.50)
    metrics_by_score: dict[str, Any] = {}
    graphs_by_score: dict[str, list[dict[str, Any]]] = {}
    eval_seconds = 0.0
    for score_threshold in score_thresholds:
        segments, elapsed = model_segments(model, clips, score_threshold)
        eval_seconds += elapsed
        graphs = graphs_from_segments(clips, segments, 0.0)
        graphs_by_score[f"{score_threshold:.2f}"] = graphs
        metrics_by_score[f"{score_threshold:.2f}"] = {}
        for threshold in (0.10, 0.30, 0.50, 0.70):
            evaluated = evaluate_graphs(graphs, annotations, threshold)
            metrics_by_score[f"{score_threshold:.2f}"][f"temporal_iou_{threshold:.2f}"] = {
                "overall": evaluated["overall"],
                "by_reasoning_category": evaluated["by_reasoning_category"],
                "by_event_class": evaluated["by_event_class"],
            }
    selected_graphs = graphs_by_score["0.20"]
    summary = {
        "schema_version": "audioquest.phase5a_r2.supervised.v1",
        "status": "SOURCE_ISOLATED_DEVELOPMENT_EVALUATION",
        "scope": {"split": "development", "evaluation_clip_count": 100, "heldout_accessed": False, "reference_annotations_as_model_input": False, "recipes_as_model_input": False},
        "source_group_audit": audit,
        "training": {
            "architecture": "TinySED log-Mel CNN-GRU",
            "feature_contract": {"sample_rate": TARGET_SAMPLE_RATE, "frame_seconds": FRAME_SECONDS, "frame_count": FRAME_COUNT, "mel_bins": MEL_BINS},
            "training_source_policy": "eligible phase2 source-manifest rows with split=development, excluding every evaluation source group",
            "training_record_count": len(training_records),
            "training_mixture_count": TRAIN_MIXTURES,
            "seed": SEED,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_curve": learning_curve,
            "training_seconds": train_seconds,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "weights_saved": False,
            "training_recipe_provenance_only": provenance[:3],
        },
        "evaluation": {"score_thresholds_development_only": list(score_thresholds), "inference_seconds_all_thresholds": eval_seconds, "seconds_per_clip_all_thresholds": eval_seconds / len(clips), "event_metrics_by_score_and_temporal_iou": metrics_by_score},
        "leakage_checks": {"evaluation_groups_excluded": excluded_groups.isdisjoint({record["source_group_id"] for record in training_records}), "training_source_groups": len({record["source_group_id"] for record in training_records}), "evaluation_source_groups": len(excluded_groups), "out_of_fold_prediction": "yes, one source-isolated outer fold", "five_way_clip_oof": False},
        "limitations": [
            "The 100 pilot clips are one transitive source-group component, so five-way clip OOF predictions are structurally impossible without leakage.",
            "The supervised result is therefore a single source-isolated development fold, not a five-fold estimate.",
            "Synthetic training mixtures use strongly known inserted intervals, but human review of the pilot remains pending.",
            "The 0.5 frame threshold is a development setting, not a calibrated final detector threshold.",
        ],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    json_dump(summary, output_root / "phase5a_r2_supervised_summary.json")
    jsonl_dump(selected_graphs, output_root / "supervised_graphs_score_0.20.jsonl")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate the Phase 5A-R2 source-safe lightweight detector")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    print(json.dumps(run(args.output_root), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
