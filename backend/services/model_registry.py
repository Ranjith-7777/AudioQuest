"""Lazy, local-only model registry for product indexing.

The registry never downloads checkpoints. It reports missing local artifacts as
not ready and keeps research calibration state separate from product inference.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import Settings


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _snapshot(cache_root: Path, owner: str, repo: str) -> Path | None:
    root = cache_root / f"models--{owner}--{repo}" / "snapshots"
    candidates = sorted((path for path in root.iterdir() if path.is_dir()), key=lambda path: path.name, reverse=True) if root.exists() else []
    return candidates[0] if candidates else None


class ModelRegistry:
    """Process-local lazy loaders for CLAP, AST, MiniLM and frame_mn10."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.RLock()
        self._loaded: dict[str, Any] = {}
        self._errors: dict[str, str] = {}

    def descriptors(self) -> list[dict[str, Any]]:
        clap = _snapshot(self.settings.model_cache_root, "laion", "clap-htsat-unfused")
        ast = _snapshot(self.settings.model_cache_root, "MIT", "ast-finetuned-audioset-10-10-0.4593")
        minilm = _snapshot(self.settings.model_cache_root, "sentence-transformers", "all-MiniLM-L6-v2")
        frame = self.settings.frame_mn10_root
        rows = [
            {
                "name": "clap",
                "version": "laion/clap-htsat-unfused",
                "status": "ready_local" if clap and (clap / "pytorch_model.bin").exists() else "not_ready",
                "readiness_status": "local_checkpoint_available" if clap else "missing_local_checkpoint",
                "license": "Apache-2.0 (model card; verify current terms before redistribution)",
                "checkpoint_size_bytes": self._binary_size(clap),
                "provenance": "Phase 3A local cache; LAION-CLAP HTSAT",
            },
            {
                "name": "ast",
                "version": "MIT/ast-finetuned-audioset-10-10-0.4593",
                "status": "ready_local" if ast and (ast / "model.safetensors").exists() else "not_ready",
                "readiness_status": "local_checkpoint_available" if ast else "missing_local_checkpoint",
                "license": "BSD-3-Clause (recorded in Phase 3B provenance)",
                "checkpoint_size_bytes": self._binary_size(ast),
                "provenance": "Phase 3B local cache; AudioSet AST classifier",
            },
            {
                "name": "minilm",
                "version": "sentence-transformers/all-MiniLM-L6-v2",
                "status": "ready_local" if minilm and (minilm / "model.safetensors").exists() else "not_ready",
                "readiness_status": "local_checkpoint_available" if minilm else "missing_local_checkpoint",
                "license": "Apache-2.0 (model card)",
                "checkpoint_size_bytes": self._binary_size(minilm),
                "provenance": "Phase 3B local cache; direct Transformers mean pooling",
            },
            {
                "name": "frame_mn10",
                "version": "frame_mn10 local ONNX mirror",
                "status": "ready_local" if (frame / "frame_mn10.onnx").exists() and (frame / "labels.json").exists() else "not_ready",
                "readiness_status": "local_checkpoint_available" if (frame / "frame_mn10.onnx").exists() else "missing_local_checkpoint",
                "license": "MIT mirror; upstream AudioSet provenance and overlap risk remain documented",
                "checkpoint_size_bytes": (frame / "frame_mn10.onnx").stat().st_size if (frame / "frame_mn10.onnx").exists() else 0,
                "provenance": "Phase 5A-R2 local frame_mn10 candidate",
            },
        ]
        for row in rows:
            if row["name"] in self._errors:
                row["load_error"] = self._errors[row["name"]]
        return rows

    @staticmethod
    def _binary_size(path: Path | None) -> int:
        if not path or not path.exists():
            return 0
        return sum(item.stat().st_size for item in path.rglob("*") if item.is_file() and item.suffix.lower() in {".bin", ".safetensors", ".onnx", ".pt", ".pth"})

    def _load_clap(self) -> dict[str, Any]:
        import torch
        from transformers import AutoProcessor, ClapModel

        path = _snapshot(self.settings.model_cache_root, "laion", "clap-htsat-unfused")
        if not path:
            raise FileNotFoundError("local CLAP snapshot is unavailable")
        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        model = ClapModel.from_pretrained(path, local_files_only=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        return {"processor": processor, "model": model, "torch": torch, "device": device, "sample_rate": int(getattr(getattr(processor, "feature_extractor", None), "sampling_rate", 48000)), "version": path.name}

    def _load_ast(self) -> dict[str, Any]:
        import torch
        from transformers import AutoModelForAudioClassification, AutoProcessor

        path = _snapshot(self.settings.model_cache_root, "MIT", "ast-finetuned-audioset-10-10-0.4593")
        if not path:
            raise FileNotFoundError("local AST snapshot is unavailable")
        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        model = AutoModelForAudioClassification.from_pretrained(path, local_files_only=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        return {"processor": processor, "model": model, "torch": torch, "device": device, "sample_rate": int(getattr(getattr(processor, "feature_extractor", None), "sampling_rate", 16000)), "version": path.name}

    def _load_minilm(self) -> dict[str, Any]:
        import torch
        from transformers import AutoModel, AutoTokenizer

        path = _snapshot(self.settings.model_cache_root, "sentence-transformers", "all-MiniLM-L6-v2")
        if not path:
            raise FileNotFoundError("local MiniLM snapshot is unavailable")
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModel.from_pretrained(path, local_files_only=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        return {"tokenizer": tokenizer, "model": model, "torch": torch, "device": device, "version": path.name}

    def _load_frame(self) -> dict[str, Any]:
        import onnxruntime as ort

        root = self.settings.frame_mn10_root
        model_path = root / "frame_mn10.onnx"
        labels_path = root / "labels.json"
        if not model_path.exists() or not labels_path.exists():
            raise FileNotFoundError("local frame_mn10 ONNX artifacts are unavailable")
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        session = ort.InferenceSession(str(model_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"])
        return {"session": session, "labels": labels, "version": _sha256(model_path), "providers": session.get_providers()}

    def _get(self, name: str) -> dict[str, Any]:
        with self._lock:
            if name in self._loaded:
                return self._loaded[name]
            try:
                loader = {"clap": self._load_clap, "ast": self._load_ast, "minilm": self._load_minilm, "frame_mn10": self._load_frame}[name]
                value = loader()
            except Exception as exc:
                self._errors[name] = f"{type(exc).__name__}: {exc}"
                raise
            self._loaded[name] = value
            return value

    def maybe(self, name: str) -> dict[str, Any] | None:
        try:
            return self._get(name)
        except Exception:
            return None

    def available(self, name: str) -> bool:
        return any(row["name"] == name and row["status"] == "ready_local" for row in self.descriptors())
