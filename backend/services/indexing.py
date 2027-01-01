"""Background audio indexing for uploaded product recordings."""

from __future__ import annotations

import json
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from sqlalchemy import delete, select

from backend.config import Settings
from backend.db import create_session_factory
from backend.models import AcousticGraph, AudioIndexEntry, AudioRecording, DetectedEvent, IndexingJob
from backend.services.jobs import update_job
from backend.services.model_registry import ModelRegistry


def read_audio_file(path: Path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Decode supported formats through libsndfile and resample with NumPy."""

    import scipy.signal

    values, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    if values.ndim == 2:
        values = values.mean(axis=1)
    waveform = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(waveform), initial=0.0))
    if peak > 1.0:
        waveform = waveform / peak
    if int(sample_rate) != int(target_sr):
        waveform = scipy.signal.resample_poly(waveform, target_sr, int(sample_rate)).astype(np.float32)
        sample_rate = target_sr
    return np.clip(waveform, -1.0, 1.0), int(sample_rate)


def windows(waveform: np.ndarray, sample_rate: int, seconds: float = 5.0, hop: float = 2.5) -> tuple[list[np.ndarray], list[dict[str, float]]]:
    size = max(1, int(round(seconds * sample_rate)))
    step = max(1, int(round(hop * sample_rate)))
    if len(waveform) <= size:
        padded = np.zeros(size, dtype=np.float32)
        padded[: len(waveform)] = waveform
        return [padded], [{"start_seconds": 0.0, "end_seconds": round(len(waveform) / sample_rate, 6)}]
    arrays: list[np.ndarray] = []
    spans: list[dict[str, float]] = []
    start = 0
    while start < len(waveform):
        end = min(len(waveform), start + size)
        if end - start < size:
            padded = np.zeros(size, dtype=np.float32)
            padded[: end - start] = waveform[start:end]
            arrays.append(padded)
        else:
            arrays.append(waveform[start:end].copy())
        spans.append({"start_seconds": round(start / sample_rate, 6), "end_seconds": round(end / sample_rate, 6)})
        if end >= len(waveform):
            break
        start += step
    return arrays, spans


def _processor_audio(processor: Any, values: list[np.ndarray], sample_rate: int) -> dict[str, Any]:
    for kwargs in (
        {"audio": values, "sampling_rate": sample_rate, "return_tensors": "pt", "padding": True},
        {"audios": values, "sampling_rate": sample_rate, "return_tensors": "pt", "padding": True},
        {"raw_speech": values, "sampling_rate": sample_rate, "return_tensors": "pt", "padding": True},
    ):
        try:
            return processor(**kwargs)
        except TypeError:
            continue
    raise RuntimeError("local audio processor rejected all supported input contracts")


def _normalize(tensor: Any, torch: Any) -> np.ndarray:
    import torch.nn.functional as functional

    return functional.normalize(tensor, dim=-1).detach().cpu().numpy().astype(np.float32)


def _clap_embeddings(registry: ModelRegistry, waveform: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray, list[dict[str, float]], str] | None:
    loaded = registry.maybe("clap")
    if not loaded:
        return None
    processor, model, torch, device = loaded["processor"], loaded["model"], loaded["torch"], loaded["device"]
    model_sample_rate = int(loaded.get("sample_rate", sample_rate))
    if sample_rate != model_sample_rate:
        import scipy.signal

        waveform = scipy.signal.resample_poly(waveform, model_sample_rate, sample_rate).astype(np.float32)
        sample_rate = model_sample_rate
    arrays, spans = windows(waveform, sample_rate)
    with torch.inference_mode():
        whole_inputs = _processor_audio(processor, [waveform], sample_rate)
        whole_inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in whole_inputs.items()}
        whole = _normalize(model.audio_projection(model.audio_model(**whole_inputs).pooler_output), torch)[0]
        window_inputs = _processor_audio(processor, arrays, sample_rate)
        window_inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in window_inputs.items()}
        window = _normalize(model.audio_projection(model.audio_model(**window_inputs).pooler_output), torch)
    return whole, window, spans, str(loaded["version"])


def _ast_description(registry: ModelRegistry, waveform: np.ndarray, sample_rate: int, top_tags: int = 20) -> tuple[list[str], str, str] | None:
    loaded = registry.maybe("ast")
    if not loaded:
        return None
    processor, model, torch, device = loaded["processor"], loaded["model"], loaded["torch"], loaded["device"]
    inputs = _processor_audio(processor, [waveform], sample_rate)
    inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
    with torch.inference_mode():
        probabilities = torch.sigmoid(model(**inputs).logits)[0]
        values, indices = torch.topk(probabilities, k=min(top_tags, probabilities.shape[-1]))
    labels = getattr(model.config, "id2label", {})
    tags = [str(labels.get(int(index), labels.get(str(int(index)), f"AudioSet class {int(index)}"))).replace("_", " ").strip() for index in indices.detach().cpu().tolist()]
    scores = [float(value) for value in values.detach().cpu().tolist()]
    return tags, "audio tags: " + ", ".join(tags), str(loaded["version"])


def _minilm_embedding(registry: ModelRegistry, text: str) -> tuple[np.ndarray, str] | None:
    loaded = registry.maybe("minilm")
    if not loaded:
        return None
    tokenizer, model, torch, device = loaded["tokenizer"], loaded["model"], loaded["torch"], loaded["device"]
    inputs = tokenizer([text], padding=True, truncation=True, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).expand(output.size()).float()
        pooled = (output * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        embedding = _normalize(pooled, torch)[0]
    return embedding, str(loaded["version"])


def _frame_graph(registry: ModelRegistry, audio_id: str, waveform: np.ndarray, sample_rate: int, settings: Settings) -> dict[str, Any] | None:
    loaded = registry.maybe("frame_mn10")
    if not loaded:
        return None
    from scripts.phase5a_acoustic_graph import PILOT_CLASSES, build_audio_graph, map_audioset_label

    session, labels = loaded["session"], loaded["labels"]
    input_name = session.get_inputs()[0].name
    result = session.run([session.get_outputs()[0].name], {input_name: waveform[None, :].astype(np.float32, copy=False)})[0]
    scores = np.asarray(result, dtype=np.float32)
    if scores.ndim != 3 or scores.shape[0] != 1:
        raise RuntimeError(f"frame_mn10 returned unexpected shape {scores.shape}")
    frame_scores = scores[0]
    predictions: list[dict[str, Any]] = []
    for frame_index, row in enumerate(frame_scores):
        top: list[dict[str, Any]] = []
        for label_index, score in enumerate(row):
            mapped, status = map_audioset_label(str(labels[label_index]), strict=True)
            if mapped in PILOT_CLASSES and status == "heuristic_supported":
                top.append({"source_label": str(labels[label_index]), "score": float(score)})
        if top:
            predictions.append({"window_index": frame_index, "start_seconds": frame_index * 0.04, "end_seconds": min(len(waveform) / sample_rate, (frame_index + 1) * 0.04), "top_labels": top})
    graph = build_audio_graph(
        audio_id,
        waveform,
        sample_rate,
        window_predictions=predictions,
        split="product",
        model={"name": "frame_mn10", "providers": loaded["providers"], "version": loaded["version"]},
        configuration={"mapping_mode": "strict_token_v1", "score_threshold": 0.20, "nms_iou": 0.50, "max_proposals_per_class": 128, "threshold_status": "development_only_provisional_not_calibrated", "D01_presence_state": "deferred_detector_failure_is_not_absence"},
    )
    graph["provenance"]["source"] = "raw_product_audio_only"
    return graph


class IndexingService:
    """Owns background index execution and isolates all artifacts under backend_data."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.registry = ModelRegistry(settings)
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="audioquest-index")
        self._lock = threading.Lock()
        self._futures: dict[str, Any] = {}

    def submit(self, job_id: str) -> None:
        with self._lock:
            if job_id in self._futures and not self._futures[job_id].done():
                return
            self._futures[job_id] = self.executor.submit(self.run, job_id)

    def run(self, job_id: str) -> None:
        session_factory = create_session_factory(self.settings)
        session = session_factory()
        job = session.get(IndexingJob, job_id)
        if job is None:
            session.close()
            return
        try:
            audio = session.get(AudioRecording, job.audio_id) if job.audio_id else None
            if audio is None or audio.status == "deleted":
                raise FileNotFoundError("audio recording is unavailable")
            update_job(session, job, status="running", progress_percent=5, message="Decoding and preparing local model inputs", error_message=None)
            waveform, sample_rate = read_audio_file(Path(audio.storage_path), target_sr=16000)
            root = self.settings.index_root / audio.id
            root.mkdir(parents=True, exist_ok=True)
            model_versions: dict[str, Any] = {}
            tags: list[str] = []
            description = "unlabelled audio recording"
            clap = _clap_embeddings(self.registry, waveform, sample_rate)
            clap_path = window_path = None
            spans = None
            if clap:
                whole, window_embedding, spans, version = clap
                clap_path = root / "clap_whole.npy"
                window_path = root / "clap_windows.npy"
                np.save(clap_path, whole)
                np.save(window_path, window_embedding)
                model_versions["clap"] = version
            update_job(session, job, status="running", progress_percent=35, message="Generating acoustic descriptions", error_message=None)
            ast = _ast_description(self.registry, waveform, sample_rate)
            if ast:
                tags, description, version = ast
                model_versions["ast"] = version
            mini = _minilm_embedding(self.registry, description)
            mini_path = None
            if mini:
                embedding, version = mini
                mini_path = root / "minilm.npy"
                np.save(mini_path, embedding)
                model_versions["minilm"] = version
            update_job(session, job, status="running", progress_percent=65, message="Constructing predicted acoustic graph", error_message=None)
            graph = _frame_graph(self.registry, audio.id, waveform, sample_rate, self.settings)
            session.execute(delete(DetectedEvent).where(DetectedEvent.audio_id == audio.id))
            session.execute(delete(AcousticGraph).where(AcousticGraph.audio_id == audio.id))
            if graph:
                for node in graph.get("nodes", []):
                    session.add(DetectedEvent(audio_id=audio.id, event_instance_id=node["event_id"], event_class=node["event_class"], start_seconds=node["start_seconds"], end_seconds=node["end_seconds"], raw_score=node.get("raw_score"), confidence_status="uncalibrated_detector_score", detector_source="frame_mn10", uncertainty_json=node.get("uncertainty")))
                session.add(AcousticGraph(audio_id=audio.id, schema_version=graph["schema_version"], graph_kind="predicted_acoustic_graph", status="available", calibration_status="uncalibrated_abstention", graph_json=graph))
                model_versions["frame_mn10"] = self.registry.descriptors()[-1].get("version", "local")
            artifact_manifest = {"audio_id": audio.id, "schema_version": "audioquest.product_index.v1", "model_versions": model_versions, "description": description, "tags": tags}
            (root / "manifest.json").write_text(json.dumps(artifact_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            existing = session.scalar(select(AudioIndexEntry).where(AudioIndexEntry.audio_id == audio.id))
            if existing is None:
                existing = AudioIndexEntry(id=str(uuid.uuid4()), audio_id=audio.id, artifact_root=str(root.resolve()))
                session.add(existing)
            existing.index_status = "ready" if model_versions else "partial"
            existing.description = description
            existing.tags_json = tags
            existing.artifact_root = str(root.resolve())
            existing.clap_embedding_path = str(clap_path.resolve()) if clap_path else None
            existing.clap_window_path = str(window_path.resolve()) if window_path else None
            existing.window_spans_json = spans
            existing.minilm_embedding_path = str(mini_path.resolve()) if mini_path else None
            existing.model_versions_json = model_versions
            existing.error_message = None if model_versions else "No local product model artifacts were ready; the record remains searchable by metadata only."
            session.commit()
            update_job(session, job, status="succeeded", progress_percent=100, message="Indexing completed with local-only predictions", error_message=None)
        except Exception as exc:
            session.rollback()
            job = session.get(IndexingJob, job_id)
            if job is not None:
                update_job(session, job, status="failed", progress_percent=100, message="Indexing failed", error_message=f"{type(exc).__name__}: {exc}")
        finally:
            session.close()
