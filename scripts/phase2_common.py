"""Shared Phase 2 ground-truth utilities.

This module deliberately contains no detector, retrieval model, TCSP, SC-P-TSAG,
or SES implementation.  It provides deterministic source handling, PCM audio
I/O, the RRD v1.0 logical-form evaluator used for provisional qrels, and small
schema helpers used by the generator and validators.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import wave
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


SCHEMA_VERSION = "audioquest.phase2.schema.v1"
LOGICAL_FORM_VERSION = "audioquest.logical_form.v1"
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
SPLITS = ("development", "calibration", "validation", "test")
REASONING_CATEGORIES = ("order", "overlap", "duration", "negation", "mixed_binding")


def json_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def jsonl_write(records: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def jsonl_read(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def stable_int(*parts: Any, seed: int = 0) -> int:
    payload = "|".join(str(part) for part in (seed, *parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def stable_hex(*parts: Any, seed: int = 0, length: int = 16) -> str:
    payload = "|".join(str(part) for part in (seed, *parts)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:length]


def read_audio(path: Path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Read a WAV as float32 mono in [-1, 1], resampling deterministically."""
    sr, data = wavfile.read(str(path))
    if data.ndim == 2:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        scale = max(abs(info.min), info.max)
        audio = data.astype(np.float32) / float(scale)
    else:
        audio = data.astype(np.float32)
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(audio), initial=0.0))
    if peak > 1.0:
        audio = audio / peak
    if sr != target_sr:
        divisor = math.gcd(int(sr), int(target_sr))
        up = target_sr // divisor
        down = sr // divisor
        audio = resample_poly(audio, up, down).astype(np.float32)
        sr = target_sr
    return np.clip(audio, -1.0, 1.0), int(sr)


def write_audio(path: Path, audio: np.ndarray, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = np.nan_to_num(np.asarray(audio, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    clean = np.clip(clean, -1.0, 1.0)
    wavfile.write(str(path), sr, (clean * 32767.0).round().astype(np.int16))


def duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / float(handle.getframerate())


def fit_audio(audio: np.ndarray, length: int) -> np.ndarray:
    if len(audio) >= length:
        start = (len(audio) - length) // 2
        return audio[start : start + length].copy()
    output = np.zeros(length, dtype=np.float32)
    output[: len(audio)] = audio
    return output


def apply_fade(audio: np.ndarray, fade_samples: int) -> np.ndarray:
    if len(audio) < 2 or fade_samples <= 0:
        return audio
    n = min(fade_samples, len(audio) // 2)
    envelope = np.ones(len(audio), dtype=np.float32)
    envelope[:n] = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
    envelope[-n:] = np.linspace(1.0, 0.0, n, endpoint=True, dtype=np.float32)
    return audio * envelope


def normalize_gain(audio: np.ndarray, target_rms: float = 0.08) -> tuple[np.ndarray, float]:
    rms = float(np.sqrt(np.mean(np.square(audio), dtype=np.float64))) if len(audio) else 0.0
    if rms <= 1e-8:
        return audio.copy(), 1.0
    gain = min(4.0, target_rms / rms)
    return audio * gain, gain


def canonical_license(license_url: str) -> str:
    value = (license_url or "").lower()
    if "publicdomain/zero" in value or value.endswith("cc0"):
        return "CC0"
    if "/by/3.0" in value or "by/3.0" in value:
        return "CC_BY_3.0"
    if "by-nc" in value:
        return "CC_BY_NC_3.0"
    if "sampling+" in value or "sampling_plus" in value:
        return "CC_SAMPLING_PLUS_1.0"
    if not value:
        return "UNKNOWN"
    return "OTHER"


def source_group_key(dataset: str, source_id: str, relative_path: str) -> str:
    dataset = (dataset or "unknown").lower()
    if dataset == "freesound":
        return f"freesound:{source_id}"
    if dataset == "musan":
        return f"musan:{relative_path.replace('\\', '/')}"
    return f"{dataset}:{source_id or relative_path}"


def interval_before(x: dict[str, Any], y: dict[str, Any]) -> bool:
    return float(x["end_seconds"]) < float(y["start_seconds"])


def interval_overlap(x: dict[str, Any], y: dict[str, Any]) -> bool:
    return max(float(x["start_seconds"]), float(y["start_seconds"])) < min(
        float(x["end_seconds"]), float(y["end_seconds"])
    )


def interval_longer(x: dict[str, Any], y: dict[str, Any]) -> bool:
    return (float(x["end_seconds"]) - float(x["start_seconds"])) > (
        float(y["end_seconds"]) - float(y["start_seconds"])
    )


def _distinct_pairs(logical_form: dict[str, Any]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for variable in logical_form.get("variables", []):
        left = variable["id"]
        for right in variable.get("distinct_from", []):
            pairs.add(tuple(sorted((left, right))))
    return pairs


def evaluate_logical_form(logical_form: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate R07's deterministic ground-truth semantics.

    PRESENT/ABSENT use one clip-wide class state. Relational predicates require
    one assignment over existing event IDs, with explicit distinctness. The
    result includes all valid witnesses so qrels do not select an arbitrary one.
    """
    by_class: dict[str, list[dict[str, Any]]] = {}
    by_id: dict[str, dict[str, Any]] = {}
    for event in events:
        by_class.setdefault(event["event_class"], []).append(event)
        by_id[event["event_id"]] = event

    for predicate in logical_form.get("predicates", []):
        op = predicate["op"]
        if op == "PRESENT" and not by_class.get(predicate["class"]):
            return {"relevance": 0, "witness_assignments": [], "assignment_count": 0}
        if op == "ABSENT" and by_class.get(predicate["class"]):
            return {"relevance": 0, "witness_assignments": [], "assignment_count": 0}

    variables = logical_form.get("variables", [])
    if not variables:
        return {"relevance": 1, "witness_assignments": [{}], "assignment_count": 1}

    domains = [by_class.get(variable["class"], []) for variable in variables]
    if any(not domain for domain in domains):
        return {"relevance": 0, "witness_assignments": [], "assignment_count": 0}

    distinct_pairs = _distinct_pairs(logical_form)
    witnesses: list[dict[str, str]] = []
    for values in itertools.product(*domains):
        assignment = {variable["id"]: event["event_id"] for variable, event in zip(variables, values)}
        if any(assignment[left] == assignment[right] for left, right in distinct_pairs):
            continue
        valid = True
        for predicate in logical_form.get("predicates", []):
            op = predicate["op"]
            if op in {"PRESENT", "ABSENT"}:
                continue
            left = by_id[assignment[predicate["x"]]]
            right = by_id[assignment[predicate["y"]]]
            if op == "BEFORE":
                truth = interval_before(left, right)
            elif op == "AFTER":
                truth = interval_before(right, left)
            elif op == "OVERLAP":
                truth = interval_overlap(left, right)
            elif op == "LONGER":
                truth = interval_longer(left, right)
            else:
                raise ValueError(f"Unsupported RRD operator: {op}")
            if not truth:
                valid = False
                break
        if valid:
            witnesses.append(assignment)
    return {
        "relevance": int(bool(witnesses)),
        "witness_assignments": witnesses,
        "assignment_count": len(witnesses),
    }


def logical_form_with_aliases(logical_form: dict[str, Any]) -> dict[str, Any]:
    """R05 binding relaxation: split shared variables while retaining other constraints."""
    result = json.loads(json.dumps(logical_form))
    variables = result.get("variables", [])
    predicates = result.get("predicates", [])
    occurrences: dict[str, list[dict[str, Any]]] = {}
    for predicate in predicates:
        for field in ("x", "y"):
            if field in predicate:
                occurrences.setdefault(predicate[field], []).append(predicate)
    for variable in variables:
        refs = occurrences.get(variable["id"], [])
        if len(refs) < 2:
            continue
        aliases = [f"{variable['id']}_{index + 1}" for index in range(len(refs))]
        for index, predicate in enumerate(refs):
            for field in ("x", "y"):
                if predicate.get(field) == variable["id"]:
                    predicate[field] = aliases[index]
        alias_vars = []
        other_ids = [other["id"] for other in variables if other["id"] != variable["id"]]
        for alias in aliases:
            alias_vars.append({"id": alias, "class": variable["class"], "distinct_from": other_ids.copy()})
        for other in variables:
            if other["id"] != variable["id"]:
                other["distinct_from"] = [
                    alias if value == variable["id"] else value for value in other.get("distinct_from", [])
                ] + aliases
        result["variables"].remove(variable)
        result["variables"].extend(alias_vars)
    return result


def schema_check_audio(record: dict[str, Any]) -> list[str]:
    errors = []
    for field in ("audio_id", "split", "duration_seconds", "events", "composition"):
        if field not in record:
            errors.append(f"missing audio field: {field}")
    if record.get("split") not in SPLITS:
        errors.append(f"invalid split: {record.get('split')}")
    if abs(float(record.get("duration_seconds", -1)) - 10.0) > 0.01:
        errors.append("audio duration is not 10 seconds")
    for event in record.get("events", []):
        start = float(event.get("start_seconds", -1))
        end = float(event.get("end_seconds", -1))
        if not (0 <= start < end <= 10.0):
            errors.append(f"invalid event interval: {event.get('event_id')}")
        if event.get("event_class") not in TARGET_CLASSES:
            errors.append(f"unsupported event class: {event.get('event_class')}")
    return errors

