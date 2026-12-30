"""Generate the Phase 2 AudioQuest-Comp and AudioQuest-Sem pilot.

The renderer is an approved Scaper-equivalent deterministic compositor: it
loads source WAVs, applies deterministic crop/fade/gain, places event instances
on a 10-second canvas, adds licensed background audio and seeded noise, then
writes mono PCM16 WAV.  It does not run an acoustic model or infer absence.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile

from phase2_common import (
    LOGICAL_FORM_VERSION,
    REASONING_CATEGORIES,
    SCHEMA_VERSION,
    SPLITS,
    TARGET_CLASSES,
    apply_fade,
    canonical_license,
    duration_seconds,
    evaluate_logical_form,
    fit_audio,
    json_dump,
    jsonl_write,
    logical_form_with_aliases,
    normalize_gain,
    read_audio,
    sha256_file,
    source_group_key,
    stable_hex,
    stable_int,
    write_audio,
)


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT / "configs" / "phase2_pilot.json"
DESED_ROOT = PROJECT / "datasets" / "raw" / "DESED_synth_soundbank"
SOURCE_MANIFEST = PROJECT / "datasets" / "metadata" / "phase2_source_manifest.json"
COMP_ROOT = PROJECT / "datasets" / "processed" / "audioquest_comp_pilot"
SEM_ROOT = PROJECT / "datasets" / "processed" / "audioquest_sem_pilot"


def read_config(path: Path) -> dict[str, Any]:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def local_wav_index() -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = defaultdict(list)
    for path in DESED_ROOT.rglob("*.wav"):
        normalized = path.as_posix()
        marker = "/soundbank/"
        if marker not in normalized:
            continue
        tail = normalized.split(marker, 1)[1]
        index[tail].append(path)
    return index


def row_relative_path(filename: str) -> str:
    normalized = (filename or "").replace("\\", "/").lstrip("/")
    if "soundbank/" in normalized:
        normalized = normalized.split("soundbank/", 1)[1]
    return normalized.replace("foreground1/", "foreground_on_off/")


def choose_local_path(candidates: list[Path], filename: str) -> Path | None:
    if not candidates:
        return None
    normalized = (filename or "").replace("\\", "/").lower()
    prefer_eval = "/eval/" in normalized or "/evaluation/" in normalized
    prefer_train = "/training/" in normalized or "/train/" in normalized
    ranked = sorted(
        candidates,
        key=lambda path: (
            0 if prefer_eval and "/audio/eval/" in path.as_posix() else 1,
            0 if prefer_train and "/audio/train/" in path.as_posix() else 1,
            path.as_posix(),
        ),
    )
    return ranked[0]


def canonical_event_class(directory_name: str) -> str | None:
    value = re.sub(r"_nOn(?:_nOff)?$|_nOff$", "", directory_name)
    return value if value in TARGET_CLASSES else None


def build_source_manifest(config: dict[str, Any]) -> dict[str, Any]:
    index = local_wav_index()
    records: list[dict[str, Any]] = []
    excluded = Counter()
    unmatched: list[dict[str, str]] = []
    for license_file in ("license_training.tsv", "license_eval.tsv"):
        path = DESED_ROOT / license_file
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                filename = row.get("filename", "")
                tail = row_relative_path(filename)
                local = choose_local_path(index.get(tail, []), filename)
                if local is None:
                    unmatched.append({"license_file": license_file, "filename": filename})
                    continue
                parts = tail.split("/")
                role_dir = parts[0] if parts else "unknown"
                dataset = (row.get("dataset") or "freesound").strip().lower()
                license_code = canonical_license(row.get("license", ""))
                source_id = str(row.get("id") or "").strip()
                source_group = source_group_key(dataset, source_id, tail)
                role = "foreground" if role_dir.startswith("foreground") else "background"
                class_name = None
                source_variant = role_dir
                if role == "foreground" and len(parts) >= 2:
                    source_variant = parts[1]
                    class_name = canonical_event_class(parts[1])
                if role_dir == "background_long":
                    role = "background"
                    source_variant = "background_long"
                if dataset == "freesound" and license_code in {"CC0", "CC_BY_3.0"}:
                    eligible = True
                    eligibility_reason = "approved_freesound_allowlist"
                elif dataset == "musan" and role == "background" and license_code == "CC0":
                    eligible = True
                    eligibility_reason = "approved_musan_cc0_background"
                else:
                    eligible = False
                    eligibility_reason = "excluded_license_or_source_policy"
                if role == "foreground" and class_name is None:
                    eligible = False
                    eligibility_reason = "unsupported_or_ambiguous_foreground_label"
                if not eligible:
                    excluded[eligibility_reason] += 1
                sr, data = wavfile.read(str(local))
                frames = int(data.shape[0])
                record = {
                    "source_recording_id": f"desed:{license_file}:{tail}",
                    "dataset": "DESED_synthetic",
                    "license_table": license_file,
                    "source_dataset": dataset,
                    "source_id": source_id,
                    "source_group_id": source_group,
                    "relative_path": local.relative_to(PROJECT).as_posix(),
                    "source_path": str(local),
                    "relative_soundbank_path": tail,
                    "role": role,
                    "source_variant": source_variant,
                    "event_class": class_name,
                    "license_code": license_code,
                    "license_url": row.get("license", ""),
                    "creator": row.get("username", ""),
                    "download_url": row.get("download", ""),
                    "attribution": (
                        f"Freesound user {row.get('username', '')}, source {source_id}, "
                        f"{license_code}"
                        if dataset == "freesound"
                        else f"{dataset} source {source_id or tail}, {license_code}"
                    ),
                    "sample_rate": int(sr),
                    "frames": frames,
                    "duration_seconds": frames / float(sr),
                    "eligible": eligible,
                    "eligibility_reason": eligibility_reason,
                }
                records.append(record)

    eligible = [record for record in records if record["eligible"]]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in eligible:
        groups[record["source_group_id"]].append(record)
    proportions = config["split_proportions"]
    group_count = len(groups)
    raw_targets = {split: group_count * float(proportions[split]) for split in SPLITS}
    targets = {split: int(math.floor(raw_targets[split])) for split in SPLITS}
    for split in sorted(SPLITS, key=lambda name: -(raw_targets[name] - targets[name])):
        if sum(targets.values()) < group_count:
            targets[split] += 1
    ordered_groups = sorted(groups, key=lambda key: stable_int("source-group", key, seed=config["seed"]))
    group_splits: dict[str, str] = {}
    cursor = 0
    for split in SPLITS:
        for key in ordered_groups[cursor : cursor + targets[split]]:
            group_splits[key] = split
        cursor += targets[split]
    for record in records:
        record["split"] = group_splits.get(record["source_group_id"], None)
        record.pop("source_path", None)

    group_summary = {}
    for key, members in groups.items():
        group_summary[key] = {
            "split": group_splits[key],
            "source_group_id": key,
            "member_count": len(members),
            "roles": sorted({member["role"] for member in members}),
            "event_classes": sorted({member["event_class"] for member in members if member["event_class"]}),
            "recording_ids": sorted(member["source_recording_id"] for member in members),
        }
    output = {
        "schema_version": SCHEMA_VERSION,
        "manifest_type": "phase2_source_manifest",
        "generated_by": "scripts/phase2_generate_pilot.py",
        "seed": config["seed"],
        "normative_reference": "docs/RRD.pdf",
        "source_policy": {
            "included": ["DESED Freesound CC0/CC BY 3.0", "DESED MUSAN CC0 backgrounds"],
            "excluded": ["CC BY-NC 3.0", "CC Sampling+ 1.0", "YouTube", "unmapped labels"],
            "esc50": "not admitted to pilot; no validated interval-level mapping was available before generation",
        },
        "split_policy": {
            "unit": "global source_group_id",
            "proportions": proportions,
            "group_counts": targets,
            "split_assignment_before_composition": True,
        },
        "summary": {
            "license_rows": len(records),
            "eligible_rows": len(eligible),
            "excluded_rows": sum(excluded.values()),
            "unmatched_rows": len(unmatched),
            "eligible_source_groups": len(groups),
            "eligible_foreground_rows": sum(record["role"] == "foreground" for record in eligible),
            "eligible_background_rows": sum(record["role"] == "background" for record in eligible),
            "excluded_by_reason": dict(excluded),
            "split_group_counts": {split: sum(value == split for value in group_splits.values()) for split in SPLITS},
        },
        "records": records,
        "source_groups": group_summary,
        "unmatched_license_rows": unmatched,
    }
    json_dump(output, SOURCE_MANIFEST)
    return output


def load_manifest() -> dict[str, Any]:
    import json

    return json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))


def class_words(value: str) -> str:
    return value.replace("_", " ").lower()


def variable(var_id: str, class_name: str, distinct_from: list[str] | None = None) -> dict[str, Any]:
    return {"id": var_id, "class": class_name, "distinct_from": distinct_from or []}


def lf(variables: list[dict[str, Any]], predicates: list[dict[str, Any]], intent: str) -> dict[str, Any]:
    return {
        "schema_version": LOGICAL_FORM_VERSION,
        "type": "conjunction",
        "intent": intent,
        "variables": variables,
        "predicates": predicates,
    }


def query_text_for(logical_form: dict[str, Any], style: str) -> str:
    predicates = logical_form.get("predicates", [])
    variables = {v["id"]: class_words(v["class"]) for v in logical_form.get("variables", [])}
    if style == "paraphrase":
        for predicate in predicates:
            op = predicate["op"]
            if op == "BEFORE":
                return f"What recording has {variables[predicate['x']]} followed by {variables[predicate['y']]}?"
            if op == "OVERLAP":
                return f"Find audio where {variables[predicate['x']]} and {variables[predicate['y']]} happen together."
            if op == "LONGER":
                return f"Find a clip in which {variables[predicate['x']]} lasts longer than {variables[predicate['y']]} ."
        if any(p["op"] == "ABSENT" for p in predicates):
            positive = next((v for v in variables.values()), "the target sound")
            absent = next(p["class"] for p in predicates if p["op"] == "ABSENT")
            return f"Find {positive} occurring without any {class_words(absent)}."
    clauses = []
    for predicate in predicates:
        op = predicate["op"]
        if op == "PRESENT":
            clauses.append(f"{class_words(predicate['class'])} is present")
        elif op == "ABSENT":
            clauses.append(f"no {class_words(predicate['class'])} is present")
        elif op == "BEFORE":
            clauses.append(f"{variables[predicate['x']]} is before {variables[predicate['y']]}")
        elif op == "AFTER":
            clauses.append(f"{variables[predicate['x']]} is after {variables[predicate['y']]}")
        elif op == "OVERLAP":
            clauses.append(f"{variables[predicate['x']]} overlaps {variables[predicate['y']]}")
        elif op == "LONGER":
            clauses.append(f"{variables[predicate['x']]} lasts longer than {variables[predicate['y']]}")
    return "Find a recording where " + ", and ".join(clauses) + "."


def make_query_family(audio: dict[str, Any], index: int) -> list[dict[str, Any]]:
    category = audio["reasoning_category"]
    family_id = f"aqsem-family-{index:04d}"
    events = audio["events"]
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        by_class[event["event_class"]].append(event)
    if category == "order":
        a, b = events[0]["event_class"], events[1]["event_class"]
        base = lf(
            [variable("x", a, ["y"]), variable("y", b, ["x"])],
            [{"op": "BEFORE", "x": "x", "y": "y"}],
            "order",
        )
        counter = lf(
            [variable("x", a, ["y"]), variable("y", b, ["x"])],
            [{"op": "AFTER", "x": "x", "y": "y"}],
            "order_counterfactual",
        )
    elif category == "overlap":
        a, b = events[0]["event_class"], events[1]["event_class"]
        base = lf(
            [variable("x", a, ["y"]), variable("y", b, ["x"])],
            [{"op": "OVERLAP", "x": "x", "y": "y"}],
            "overlap",
        )
        counter = lf(
            [variable("x", a, ["y"]), variable("y", b, ["x"])],
            [{"op": "BEFORE", "x": "x", "y": "y"}],
            "overlap_counterfactual",
        )
    elif category == "duration":
        a, b = events[0]["event_class"], events[1]["event_class"]
        base = lf(
            [variable("x", a, ["y"]), variable("y", b, ["x"])],
            [{"op": "LONGER", "x": "x", "y": "y"}],
            "duration",
        )
        counter = lf(
            [variable("x", a, ["y"]), variable("y", b, ["x"])],
            [{"op": "LONGER", "x": "y", "y": "x"}],
            "duration_counterfactual",
        )
    elif category == "negation":
        positive = events[0]["event_class"]
        base = lf(
            [variable("x", positive)],
            [{"op": "PRESENT", "class": positive}, {"op": "ABSENT", "class": "Speech"}],
            "negation",
        )
        counter = lf(
            [variable("x", positive)],
            [{"op": "PRESENT", "class": positive}, {"op": "PRESENT", "class": "Speech"}],
            "negation_counterfactual",
        )
    else:
        if audio.get("binding_fixture") == "multiple_witnesses":
            base = lf(
                [variable("b", "Alarm_bell_ringing", ["d", "c"]), variable("d", "Dog", ["b", "c"]), variable("c", "Cat", ["b", "d"])],
                [{"op": "BEFORE", "x": "b", "y": "d"}, {"op": "BEFORE", "x": "d", "y": "c"}],
                "mixed_multiple_witnesses",
            )
            counter = logical_form_with_aliases(base)
            counter["intent"] = "mixed_binding_relaxation"
        elif audio.get("binding_fixture") == "different_instances_no_witness":
            base = lf(
                [variable("b", "Alarm_bell_ringing", ["d", "c"]), variable("d", "Dog", ["b", "c"]), variable("c", "Cat", ["b", "d"])],
                [{"op": "BEFORE", "x": "b", "y": "d"}, {"op": "BEFORE", "x": "d", "y": "c"}],
                "mixed_shared_binding",
            )
            counter = logical_form_with_aliases(base)
            counter["intent"] = "mixed_binding_relaxation"
        else:
            base = lf(
                [variable("b", "Alarm_bell_ringing", ["d", "c"]), variable("d", "Dog", ["b", "c"]), variable("c", "Cat", ["b", "d"])],
                [{"op": "BEFORE", "x": "b", "y": "d"}, {"op": "BEFORE", "x": "d", "y": "c"}],
                "mixed_binding",
            )
            counter = lf(
                [variable("b", "Alarm_bell_ringing", ["d", "c"]), variable("d", "Dog", ["b", "c"]), variable("c", "Cat", ["b", "d"])],
                [{"op": "AFTER", "x": "d", "y": "b"}, {"op": "AFTER", "x": "d", "y": "c"}],
                "mixed_counterfactual",
            )
    forms = [
        ("original", base, "canonical"),
        ("paraphrase", base, "equivalent_paraphrase"),
        ("counterfactual", counter, "meaning_changing_or_binding_edit"),
    ]
    records = []
    for variant, form, transform in forms:
        records.append(
            {
                "schema_version": SCHEMA_VERSION,
                "query_id": f"{family_id}:{variant}",
                "query_family_id": family_id,
                "audio_id": audio["audio_id"],
                "split": audio["split"],
                "corpus_id": "audioquest_comp_pilot",
                "reasoning_category": category,
                "variant": variant,
                "transformation": transform,
                "query_text": query_text_for(form, "paraphrase" if variant == "paraphrase" else "canonical"),
                "logical_form": form,
                "ground_truth_source": "composition_recipe_and_event_instances",
                "human_review_status": "pending_two_independent_reviewers",
            }
        )
    return records


def event_spec(category: str, index: int) -> tuple[list[tuple[str, float, float]], str | None]:
    classes = TARGET_CLASSES
    a = classes[index % len(classes)]
    b = classes[(index + 1) % len(classes)]
    if category == "order":
        da, db = 1.0 + (index % 4) * 0.2, 0.8 + (index % 3) * 0.15
        gap = 0.001 if index % 5 == 0 else 0.08 + (index % 3) * 0.03
        return [(a, 1.0, 1.0 + da), (b, 1.0 + da + gap, 1.0 + da + gap + db)], None
    if category == "overlap":
        da, db = 1.2 + (index % 4) * 0.1, 1.1 + (index % 3) * 0.1
        overlap = 0.001 if index % 5 == 0 else 0.35 + (index % 3) * 0.15
        start_a = 1.8
        start_b = start_a + da - overlap
        return [(a, start_a, start_a + da), (b, start_b, start_b + db)], None
    if category == "duration":
        da, db = (1.0, 1.0) if index % 5 == 0 else (1.8 + (index % 3) * 0.2, 0.8 + (index % 2) * 0.15)
        return [(a, 1.5, 1.5 + da), (b, 5.0, 5.0 + db)], None
    if category == "negation":
        positive = classes[(index + 2) % len(classes)]
        specs = [(positive, 3.0, 4.4)]
        if index % 2 == 1:
            specs.append(("Speech", 6.0, 7.0))
        return specs, None
    fixture = (index % 4)
    if fixture == 0:
        return [
            ("Alarm_bell_ringing", 1.0, 1.6),
            ("Dog", 3.0, 4.0),
            ("Cat", 6.0, 7.0),
        ], "one_shared_witness"
    if fixture == 1:
        return [
            ("Dog", 0.2, 0.8),
            ("Alarm_bell_ringing", 1.0, 1.6),
            ("Cat", 4.0, 4.5),
            ("Dog", 4.6, 5.4),
        ], "different_instances_no_witness"
    if fixture == 2:
        return [
            ("Alarm_bell_ringing", 1.0, 1.6),
            ("Dog", 2.0, 2.8),
            ("Dog", 3.0, 3.8),
            ("Cat", 5.0, 5.8),
        ], "multiple_witnesses"
    return [
        ("Alarm_bell_ringing", 1.0, 1.6),
        ("Dog", 3.0, 4.0),
        ("Cat", 6.0, 7.0),
        ("Cat", 2.0, 2.6),
        ("Dog", 5.0, 5.8),
        ("Alarm_bell_ringing", 8.0, 8.8),
    ], "original_and_counterfactual_different_assignments"


def choose_source(records: list[dict[str, Any]], cursor: dict[str, int], key: str, blocked_groups: set[str]) -> dict[str, Any]:
    if not records:
        raise RuntimeError(f"No eligible source available for {key}")
    available = [record for record in records if record["source_group_id"] not in blocked_groups] or records
    index = cursor.get(key, 0) % len(available)
    cursor[key] = cursor.get(key, 0) + 1
    return available[index]


def render_event(source: dict[str, Any], desired_seconds: float, cache: dict[str, np.ndarray], sr: int) -> tuple[np.ndarray, float, float]:
    path = PROJECT / source["relative_path"]
    if source["relative_path"] not in cache:
        audio, actual_sr = read_audio(path, sr)
        if actual_sr != sr:
            raise RuntimeError(f"Unexpected sample rate after conversion: {path}")
        cache[source["relative_path"]] = audio
    audio = cache[source["relative_path"]]
    target = max(1, int(round(desired_seconds * sr)))
    if len(audio) > target:
        crop_start = (len(audio) - target) // 2
        clip = audio[crop_start : crop_start + target].copy()
    else:
        crop_start = 0
        clip = audio.copy()
    clip = apply_fade(clip, max(1, int(0.01 * sr)))
    clip, gain = normalize_gain(clip, target_rms=0.065)
    return clip, crop_start / sr, gain


def generate_clip(
    config: dict[str, Any], manifest: dict[str, Any], index: int, split: str, category: str,
    source_cursor: dict[str, int], audio_cache: dict[str, np.ndarray],
) -> dict[str, Any]:
    sr = int(config["sample_rate"])
    total_samples = int(config["clip_duration_seconds"] * sr)
    rng = np.random.default_rng(stable_int("clip", index, seed=config["seed"]))
    records = [r for r in manifest["records"] if r["eligible"] and r["split"] == split]
    foreground = [r for r in records if r["role"] == "foreground" and r["event_class"] in TARGET_CLASSES]
    backgrounds = [r for r in records if r["role"] == "background"]
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in foreground:
        by_class[record["event_class"]].append(record)
    specs, fixture = event_spec(category, index)
    rendered_events: list[dict[str, Any]] = []
    used_groups: set[str] = set()
    mix = np.zeros(total_samples, dtype=np.float32)
    for event_number, (class_name, start, end) in enumerate(specs, start=1):
        candidates = by_class.get(class_name, [])
        source = choose_source(candidates, source_cursor, f"{split}:{class_name}", used_groups)
        used_groups.add(source["source_group_id"])
        desired = max(0.05, end - start)
        clip_audio, crop_start, gain = render_event(source, desired, audio_cache, sr)
        actual_end = start + len(clip_audio) / sr
        start_sample = int(round(start * sr))
        end_sample = min(total_samples, start_sample + len(clip_audio))
        if start_sample < 0 or start_sample >= total_samples or end_sample <= start_sample:
            raise RuntimeError(f"Invalid render placement for {index}: {start}, {actual_end}")
        mix[start_sample:end_sample] += clip_audio[: end_sample - start_sample]
        rendered_events.append(
            {
                "event_id": f"{index:04d}:event-{event_number:02d}",
                "event_class": class_name,
                "start_seconds": round(start, 6),
                "end_seconds": round(actual_end, 6),
                "source_recording_id": source["source_recording_id"],
                "source_group_id": source["source_group_id"],
                "source_path": source["relative_path"],
                "source_dataset": source["source_dataset"],
                "source_id": source["source_id"],
                "source_variant": source["source_variant"],
                "source_interval": {
                    "start_seconds": round(crop_start, 6),
                    "end_seconds": round(crop_start + len(clip_audio) / sr, 6),
                    "original_duration_seconds": source["duration_seconds"],
                },
                "license": {
                    "code": source["license_code"],
                    "url": source["license_url"],
                    "creator": source["creator"],
                    "attribution": source["attribution"],
                },
                "render_gain": round(gain, 8),
                "interval_verification": {
                    "status": "pending_two_independent_human_reviewers",
                    "candidate_basis": "isolated_DESED_source_interval_and_deterministic_composition_recipe",
                    "human_review_records": [],
                },
            }
        )

    background_info = None
    if backgrounds:
        background = choose_source(backgrounds, source_cursor, f"{split}:background", used_groups)
        used_groups.add(background["source_group_id"])
        bg, _ = read_audio(PROJECT / background["relative_path"], sr)
        bg = fit_audio(bg, total_samples)
        bg, bg_gain = normalize_gain(bg, target_rms=0.018)
        mix += bg
        background_info = {
            "source_recording_id": background["source_recording_id"],
            "source_group_id": background["source_group_id"],
            "source_path": background["relative_path"],
            "license": {
                "code": background["license_code"],
                "url": background["license_url"],
                "creator": background["creator"],
                "attribution": background["attribution"],
            },
            "render_gain": round(bg_gain, 8),
        }
    snr_db = float(config["noise_snr_db"][index % len(config["noise_snr_db"])])
    event_rms = max(float(np.sqrt(np.mean(np.square(mix), dtype=np.float64))), 0.02)
    noise_rms = event_rms / (10.0 ** (snr_db / 20.0))
    mix += rng.normal(0.0, noise_rms, total_samples).astype(np.float32)
    peak = float(np.max(np.abs(mix), initial=0.0))
    peak_scale = 1.0
    if peak > 0.98:
        peak_scale = 0.98 / peak
        mix *= peak_scale
    audio_id = f"aqc-{category}-{split[:3]}-{index:04d}"
    output_path = COMP_ROOT / "audio" / f"{audio_id}.wav"
    write_audio(output_path, mix, sr)
    audio_record = {
        "schema_version": SCHEMA_VERSION,
        "audio_id": audio_id,
        "split": split,
        "duration_seconds": config["clip_duration_seconds"],
        "sample_rate": sr,
        "channels": 1,
        "audio_path": output_path.relative_to(PROJECT).as_posix(),
        "audio_sha256": sha256_file(output_path),
        "reasoning_category": category,
        "binding_fixture": fixture,
        "composition": {
            "recipe_id": f"phase2-{category}-v1",
            "generator": "deterministic_scaper_equivalent_numpy_scipy",
            "generator_version": "phase2-pilot-1.0",
            "seed": stable_int("clip", index, seed=config["seed"]),
            "background": background_info,
            "noise_snr_db": snr_db,
            "noise_seed": stable_int("noise", index, seed=config["seed"]),
            "peak_scale": peak_scale,
            "source_groups": sorted(used_groups),
        },
        "events": rendered_events,
        "ground_truth_status": "provisional_automated_pending_human_review",
        "human_review_status": "pending_two_independent_reviewers",
    }
    return audio_record


def generate_pilot(config: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    for root in (COMP_ROOT, SEM_ROOT):
        (root / "audio").mkdir(parents=True, exist_ok=True)
    total = sum(int(value) for value in config["reasoning_counts"].values())
    split_counts = config["split_clip_counts"]
    split_plan = [split for split in SPLITS for _ in range(int(split_counts[split]))]
    if len(split_plan) != total:
        raise RuntimeError("split_clip_counts must sum to reasoning_counts total")
    categories = []
    for category in REASONING_CATEGORIES:
        categories.extend([category] * int(config["reasoning_counts"][category]))
    # Interleave categories deterministically so every split receives a mixture.
    category_plan = [categories[(index * 37) % total] for index in range(total)]
    remaining = Counter(categories)
    for category in category_plan:
        remaining[category] -= 1
    if any(value != 0 for value in remaining.values()):
        raise RuntimeError(f"category plan mismatch: {remaining}")
    source_cursor: dict[str, int] = {}
    audio_cache: dict[str, np.ndarray] = {}
    audio_records = []
    for index, (split, category) in enumerate(zip(split_plan, category_plan)):
        audio_records.append(generate_clip(config, manifest, index, split, category, source_cursor, audio_cache))
    jsonl_write(audio_records, COMP_ROOT / "audio_annotations.jsonl")

    query_records: list[dict[str, Any]] = []
    for index, audio in enumerate(audio_records):
        query_records.extend(make_query_family(audio, index))
    jsonl_write(query_records, COMP_ROOT / "query_families.jsonl")
    jsonl_write(query_records, SEM_ROOT / "query_families.jsonl")

    qrels = []
    for query in query_records:
        for audio in audio_records:
            result = evaluate_logical_form(query["logical_form"], audio["events"])
            qrels.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "qrel_id": f"{query['query_id']}::{audio['audio_id']}",
                    "query_id": query["query_id"],
                    "query_family_id": query["query_family_id"],
                    "audio_id": audio["audio_id"],
                    "corpus_id": query["corpus_id"],
                    "split": audio["split"],
                    "relevance": result["relevance"],
                    "witness_assignments": result["witness_assignments"],
                    "assignment_count": result["assignment_count"],
                    "evaluation_semantics": "RRD_R07_ground_truth_event_intervals",
                    "relevance_status": "provisional_pending_human_review",
                    "human_review_status": "pending_two_independent_reviewers",
                    "counterfactual_not_assumed_negative": query["variant"] == "counterfactual",
                }
            )
    jsonl_write(qrels, COMP_ROOT / "relevance_judgments.jsonl")
    jsonl_write(qrels, SEM_ROOT / "relevance_judgments.jsonl")

    review_queue = []
    for audio in audio_records:
        family_queries = [q for q in query_records if q["audio_id"] == audio["audio_id"]]
        review_queue.append(
            {
                "schema_version": SCHEMA_VERSION,
                "audio_id": audio["audio_id"],
                "split": audio["split"],
                "audio_path": audio["audio_path"],
                "reasoning_category": audio["reasoning_category"],
                "binding_fixture": audio["binding_fixture"],
                "event_ids": [event["event_id"] for event in audio["events"]],
                "query_ids": [query["query_id"] for query in family_queries],
                "rubric_version": "audioquest.phase2.human_review.v1",
                "required_reviewers": 2,
                "review_status": "pending_two_independent_reviewers",
                "review_records": [],
            }
        )
    jsonl_write(review_queue, COMP_ROOT / "human_review_queue.jsonl")
    jsonl_write(review_queue, SEM_ROOT / "human_review_queue.jsonl")

    split_counts_actual = Counter(audio["split"] for audio in audio_records)
    category_counts = Counter(audio["reasoning_category"] for audio in audio_records)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "manifest_type": "phase2_pilot_generation_summary",
        "generator": "scripts/phase2_generate_pilot.py",
        "normative_reference": "docs/RRD.pdf",
        "status": "GENERATED_PENDING_MANDATORY_HUMAN_REVIEW",
        "audioquest_comp": {
            "clips": len(audio_records),
            "duration_seconds": config["clip_duration_seconds"],
            "reasoning_category_counts": dict(category_counts),
            "split_counts": dict(split_counts_actual),
            "audio_annotations": str((COMP_ROOT / "audio_annotations.jsonl").relative_to(PROJECT)),
            "query_families": str((COMP_ROOT / "query_families.jsonl").relative_to(PROJECT)),
            "relevance_judgments": str((COMP_ROOT / "relevance_judgments.jsonl").relative_to(PROJECT)),
        },
        "audioquest_sem": {
            "query_count": len(query_records),
            "query_family_count": len(audio_records),
            "paraphrase_and_counterfactuals_grouped": True,
            "query_families": str((SEM_ROOT / "query_families.jsonl").relative_to(PROJECT)),
        },
        "human_review": {
            "required_reviewers_per_clip": 2,
            "reviewed_clips": 0,
            "status": "PENDING; no human records fabricated",
        },
        "deviations": [
            "ESC-50 was not admitted because validated interval-level mappings and audible-event review were not complete before synthesis.",
            "Qrels are provisional automated judgments from composition metadata and must not be called final until D06 human review is complete.",
            "The 10-class DESED ontology is used; missing DESED sources remain out of scope and exact DCASE20 reproduction is not claimed.",
        ],
    }
    json_dump(summary, COMP_ROOT / "generation_summary.json")
    json_dump(summary, SEM_ROOT / "generation_summary.json")
    json_dump(
        {
            "schema_version": SCHEMA_VERSION,
            "query_count": len(query_records),
            "family_count": len(audio_records),
            "corpus_id": "audioquest_comp_pilot",
            "query_family_split_rule": "all paraphrases and transformations remain in the source clip split",
        },
        PROJECT / "datasets" / "metadata" / "phase2_query_manifest.json",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("build-manifest", "generate", "all"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = read_config(args.config)
    manifest = build_source_manifest(config) if args.command in {"build-manifest", "all"} or not SOURCE_MANIFEST.exists() else load_manifest()
    if args.command in {"generate", "all"}:
        summary = generate_pilot(config, manifest)
        print(json.dumps(summary, indent=2))
    else:
        print(json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()

