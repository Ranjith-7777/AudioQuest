"""Phase 6A Semantic Evidence Signature (SES) mathematical scoring.

Implements the RRD SES record SES(Q,a) = [E,R,B,J,C,U]. Calibrated scoring
requires explicit sampled worlds with known class presence, event existence and
boundary distributions. Uncalibrated frame_mn10 graphs receive an abstaining
fallback record; detector scores are never relabelled as probabilities.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
from pathlib import Path
from typing import Any, Iterable

try:
    from jsonschema import Draft7Validator
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("Phase 6A requires jsonschema") from exc

try:
    from scripts.phase2_common import jsonl_read, logical_form_with_aliases
    from scripts.phase3a_clap_baseline import PROJECT, load_development_inputs
    from scripts.phase4c_tcsp import parse_query
    from scripts.phase5b_scp_tsag import counterfactual_recording_states
    from scripts.phase5c_scp_tsag_solver import solve_query_world
except ModuleNotFoundError:  # pragma: no cover
    from phase2_common import jsonl_read, logical_form_with_aliases
    from phase3a_clap_baseline import PROJECT, load_development_inputs
    from phase4c_tcsp import parse_query
    from phase5b_scp_tsag import counterfactual_recording_states
    from phase5c_scp_tsag_solver import solve_query_world


SCHEMA_VERSION = "audioquest.ses.v1"
SEMANTICS_VERSION = "RRD-v1.0-R07-R08"
SCHEMA_PATH = PROJECT / "schemas" / "audioquest_ses_v1.schema.json"
EXAMPLES_PATH = PROJECT / "examples" / "phase6a_ses_examples.json"
PRIMARY_GRAPH_PATH = PROJECT / "tmp" / "phase5a_r2_frame_mn10" / "frame_mn10_graphs_score_0.20.jsonl"
OUTPUT_ROOT = PROJECT / "tmp" / "phase6a_ses"
RELATION_OPERATORS = {"BEFORE", "AFTER", "OVERLAP", "LONGER"}
UNARY_OPERATORS = {"PRESENT", "ABSENT"}


def json_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def jsonl_dump(records: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def normalize_probability(value: float | int | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"probability outside [0,1]: {value}")
    return value


def normalize_cosine(cosine: float) -> float:
    cosine = float(cosine)
    if not math.isfinite(cosine) or not -1.0 <= cosine <= 1.0:
        raise ValueError("cosine must be finite and within [-1,1]")
    return (1.0 + cosine) / 2.0


def _query_form(query: dict[str, Any]) -> dict[str, Any]:
    return query.get("logical_form", query)


def _classes_in_query(query: dict[str, Any]) -> list[str]:
    form = _query_form(query)
    classes = {variable.get("class") for variable in form.get("variables", [])}
    classes.update(predicate.get("class") for predicate in form.get("predicates", []) if predicate.get("op") in UNARY_OPERATORS)
    return sorted(value for value in classes if value)


def _contradictory_presence(query: dict[str, Any]) -> str | None:
    form = _query_form(query)
    present = {predicate.get("class") for predicate in form.get("predicates", []) if predicate.get("op") == "PRESENT"}
    absent = {predicate.get("class") for predicate in form.get("predicates", []) if predicate.get("op") == "ABSENT"}
    overlap = sorted(value for value in present & absent if value)
    return overlap[0] if overlap else None


def validate_worlds(worlds: list[dict[str, Any]]) -> None:
    if not worlds:
        raise ValueError("at least one world is required")
    for world in worlds:
        for class_name, state in world.get("class_presence", {}).items():
            if state is not None and not isinstance(state, bool):
                raise ValueError(f"invalid presence state for {class_name}")
        for event in world.get("events", []):
            state = world.get("class_presence", {}).get(event.get("event_class"))
            if state is False:
                raise ValueError(f"contradictory evidence: event {event.get('event_id')} exists while class state is false")


def _probability_for_query(query: dict[str, Any], worlds: list[dict[str, Any]]) -> tuple[float | None, float | None, list[dict[str, Any]]]:
    rows = [solve_query_world(_query_form(query), world, algorithm="structured_pruning", calibration_status=world.get("calibration_status", "synthetic_diagnostic")) for world in worlds]
    if any(row.get("status") in {"UNKNOWN_PRESENCE", "AMBIGUOUS", "UNSUPPORTED"} for row in rows):
        return None, None, rows
    truths = [bool(row.get("truth")) for row in rows]
    probability = sum(truths) / len(truths)
    return probability, math.sqrt(probability * (1.0 - probability) / len(truths)), rows


def _query_without_predicate(query: dict[str, Any], index: int) -> dict[str, Any]:
    result = copy.deepcopy(_query_form(query))
    del result["predicates"][index]
    return result


def _marginal_query(query: dict[str, Any], predicate: dict[str, Any]) -> dict[str, Any]:
    form = _query_form(query)
    unary = [item for item in form.get("predicates", []) if item.get("op") in UNARY_OPERATORS]
    predicates = unary + ([] if predicate.get("op") in UNARY_OPERATORS else [copy.deepcopy(predicate)])
    if predicate.get("op") in UNARY_OPERATORS:
        predicates = unary
    return {**copy.deepcopy(form), "predicates": predicates}


def _class_state_evidence(query: dict[str, Any], worlds: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    result: dict[str, Any] = {}
    unknown_any = False
    for class_name in _classes_in_query(query):
        present = absent = unknown = 0
        for world in worlds:
            state = world.get("class_presence", {}).get(class_name)
            if state is None and world.get("presence_complete"):
                state = False
            if state is True:
                present += 1
            elif state is False:
                absent += 1
            else:
                unknown += 1
        unknown_any = unknown_any or unknown > 0
        observed = present + absent
        result[class_name] = {"present": present / observed if observed else None, "absent": absent / observed if observed else None, "unknown_worlds": unknown}
    return ("unknown" if unknown_any else "available"), result


def _empty_ses(status: str, reason: str, *, query_id: str | None, audio_id: str | None, uncertainty_status: str, detector_source: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "query_id": query_id,
        "audio_id": audio_id,
        "E": {"status": "unknown" if status in {"ABSTAINED", "AMBIGUOUS", "UNSUPPORTED"} else "not_applicable", "class_state_probabilities": {}},
        "R": {"status": "unknown" if status != "EXECUTED" else "not_applicable", "constraints": []},
        "B": {"status": "unknown" if status != "EXECUTED" else "not_applicable", "relaxed_probability": None, "original_probability": None, "binding_gap": None},
        "J": {"status": "unknown" if status != "EXECUTED" else "not_applicable", "probability": None, "mc_standard_error": None, "world_count": 0},
        "C": {"status": "not_applicable", "recording_state_probabilities": None, "assignment_state_nonexclusive": True, "no_context": None},
        "U": {"status": uncertainty_status, "world_count": 0, "seed": None, "mc_standard_error": None, "calibration_id": None, "detector_source": detector_source, "limitations": [reason]},
        "fallback": {"type": "abstain", "reason": reason},
        "ranking_input": None,
    }


def fallback_ses(query: dict[str, Any], *, query_id: str | None = None, audio_id: str | None = None, detector_source: str = "frame_mn10", reason: str = "calibrated SC-P-TSAG worlds unavailable") -> dict[str, Any]:
    return _empty_ses("ABSTAINED", reason, query_id=query_id, audio_id=audio_id, uncertainty_status="uncalibrated_abstention", detector_source=detector_source)


def score_ses(query: dict[str, Any], worlds: list[dict[str, Any]], *, query_id: str | None = None, audio_id: str | None = None, seed: int | None = None, calibration_id: str | None = None, detector_source: str = "synthetic_diagnostic", counterfactual: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute SES(Q,a) from an explicit calibrated or synthetic world list."""
    validate_worlds(worlds)
    form = _query_form(query)
    if query.get("status") in {"AMBIGUOUS", "UNSUPPORTED"}:
        return _empty_ses(str(query["status"]), "query status is not executable", query_id=query_id, audio_id=audio_id, uncertainty_status="synthetic_diagnostic", detector_source=detector_source)
    contradictory_class = _contradictory_presence(form)
    if contradictory_class:
        return _empty_ses("AMBIGUOUS", f"contradictory PRESENT/ABSENT state for {contradictory_class}", query_id=query_id, audio_id=audio_id, uncertainty_status="synthetic_diagnostic", detector_source=detector_source)
    joint, joint_se, joint_rows = _probability_for_query(form, worlds)
    if joint is None:
        return _empty_ses("ABSTAINED", "worlds contain unknown presence or unsupported solver status", query_id=query_id, audio_id=audio_id, uncertainty_status="uncalibrated_abstention", detector_source=detector_source)
    e_status, class_states = _class_state_evidence(form, worlds)
    relation_rows = []
    relation_status = "available"
    for index, predicate in enumerate(form.get("predicates", [])):
        context_query = _query_without_predicate(form, index)
        context_probability, _, context_rows = _probability_for_query(context_query, worlds)
        marginal_probability, _, marginal_rows = _probability_for_query(_marginal_query(form, predicate), worlds)
        contextual_probability = joint / context_probability if context_probability and context_probability > 0 else None
        gap = context_probability - joint if context_probability is not None else None
        if gap is not None and gap < -1e-9:
            return _empty_ses("INVALID_EVIDENCE", f"negative constraint gap at predicate {index}", query_id=query_id, audio_id=audio_id, uncertainty_status="synthetic_diagnostic", detector_source=detector_source)
        relation_rows.append({"predicate_index": index, "operator": predicate.get("op"), "marginal_probability": normalize_probability(marginal_probability), "context_probability": normalize_probability(context_probability), "contextual_probability": normalize_probability(contextual_probability), "constraint_gap": normalize_probability(max(0.0, gap) if gap is not None else None)})
        if marginal_probability is None or context_probability is None:
            relation_status = "unknown"
    try:
        relaxed = logical_form_with_aliases(form)
        relaxed_probability, _, _ = _probability_for_query(relaxed, worlds)
    except Exception:
        relaxed_probability = None
    binding_gap_value = relaxed_probability - joint if relaxed_probability is not None else None
    if binding_gap_value is not None and binding_gap_value < -1e-9:
        return _empty_ses("INVALID_EVIDENCE", "negative binding gap", query_id=query_id, audio_id=audio_id, uncertainty_status="synthetic_diagnostic", detector_source=detector_source)
    if counterfactual is not None:
        counterfactual_record = {"status": "available", "recording_state_probabilities": counterfactual_recording_states(form, _query_form(counterfactual), worlds)["recording_state_probabilities"], "assignment_state_nonexclusive": True, "no_context": counterfactual_recording_states(form, _query_form(counterfactual), worlds).get("no_context")}
    else:
        counterfactual_record = {"status": "not_applicable", "recording_state_probabilities": None, "assignment_state_nonexclusive": True, "no_context": None}
    uncertainty_status = "synthetic_diagnostic" if detector_source == "synthetic_diagnostic" else "calibrated"
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "EXECUTED",
        "query_id": query_id,
        "audio_id": audio_id,
        "E": {"status": e_status, "class_state_probabilities": class_states},
        "R": {"status": relation_status, "constraints": relation_rows},
        "B": {"status": "available" if relaxed_probability is not None else "unknown", "relaxed_probability": normalize_probability(relaxed_probability), "original_probability": normalize_probability(joint), "binding_gap": normalize_probability(max(0.0, binding_gap_value) if binding_gap_value is not None else None)},
        "J": {"status": "available", "probability": normalize_probability(joint), "mc_standard_error": joint_se, "world_count": len(worlds)},
        "C": counterfactual_record,
        "U": {"status": uncertainty_status, "world_count": len(worlds), "seed": seed, "mc_standard_error": joint_se, "calibration_id": calibration_id, "detector_source": detector_source, "limitations": ["Synthetic distributions are diagnostics only."] if detector_source == "synthetic_diagnostic" else []},
        "fallback": None,
        "ranking_input": None,
    }


def rank_with_ses(retrieval_score: float, ses: dict[str, Any], alpha: float) -> dict[str, Any]:
    """Prepare the RRD R = alpha*S + (1-alpha)*J integration value."""
    retrieval_score = normalize_probability(retrieval_score)
    alpha = normalize_probability(alpha)
    if retrieval_score is None or alpha is None:
        raise ValueError("retrieval_score and alpha are required")
    joint = ses.get("J", {}).get("probability") if ses.get("status") == "EXECUTED" else None
    if joint is None:
        return {"status": "ABSTAINED", "combined_score": None, "retrieval_score": retrieval_score, "joint_probability": None, "alpha": alpha, "alpha_status": "development_only_not_selected", "reason": "SES joint probability unavailable"}
    score = alpha * retrieval_score + (1.0 - alpha) * normalize_probability(joint)
    return {"status": "AVAILABLE", "combined_score": score, "retrieval_score": retrieval_score, "joint_probability": joint, "alpha": alpha, "alpha_status": "development_only_not_selected", "reason": None}


def validate_ses(record: dict[str, Any]) -> None:
    errors = sorted(Draft7Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))).iter_errors(record), key=lambda error: list(error.path))
    if errors:
        raise ValueError("invalid SES record: " + "; ".join(error.message for error in errors[:3]))


def run(output_root: Path = OUTPUT_ROOT) -> dict[str, Any]:
    examples = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))
    worlds = examples["worlds"]
    query = examples["query"]
    contradiction = examples["contradictory_query"]
    ses = score_ses(query, worlds, query_id="synthetic-query", audio_id="synthetic-audio", seed=20260211, calibration_id="synthetic_ses_v1", detector_source="synthetic_diagnostic", counterfactual=contradiction)
    validate_ses(ses)
    contradiction_ses = score_ses(contradiction, worlds, query_id="contradictory-query", audio_id="synthetic-audio", detector_source="synthetic_diagnostic")
    validate_ses(contradiction_ses)
    ranking_available = rank_with_ses(0.8, ses, 0.4)
    ranking_abstained = rank_with_ses(0.8, fallback_ses(query), 0.4)
    predicted_fallback_count = 0
    predicted_graph_count = 0
    development_pair_count = 0
    if PRIMARY_GRAPH_PATH.exists():
        predicted_graph_count = len(jsonl_read(PRIMARY_GRAPH_PATH))
    try:
        _, queries, _ = load_development_inputs()
        predicted_fallback_count = len(queries) * predicted_graph_count
        development_pair_count = predicted_fallback_count
    except Exception:
        pass
    summary = {
        "schema_version": "audioquest.phase6a.ses_run.v1",
        "status": "DEVELOPMENT_ONLY_SES_FOUNDATION_COMPLETE",
        "normative_reference": "docs/RRD.pdf",
        "scope": {"split": "development", "heldout_accessed": False, "ground_truth_modified": False, "oracle_annotations_used_for_predicted_scoring": False, "predicted_graph_fallback_pairs": development_pair_count},
        "ses_equation": "SES(Q,a) = [E,R,B,J,C,U]",
        "synthetic_fixture": {
            "status": ses["status"],
            "joint_probability": ses["J"]["probability"],
            "mc_standard_error": ses["J"]["mc_standard_error"],
            "constraint_evidence": ses["R"],
            "binding_evidence": ses["B"],
            "counterfactual_evidence": ses["C"],
            "contradictory_query_status": contradiction_ses["status"],
            "expected_joint_probability": examples["expected"]["joint_probability"],
            "expected_constraint_gap_before": examples["expected"]["constraint_gap_before"],
            "normalization_boundary_checks": {"cosine_minus_one": normalize_cosine(-1.0), "cosine_one": normalize_cosine(1.0), "probability_zero": normalize_probability(0.0), "probability_one": normalize_probability(1.0)},
        },
        "retrieval_integration": {"formula": "R = alpha*S(full_query,a) + (1-alpha)*J", "candidate_set_policy": "Phase 3 rankings supply candidates; SES does not change candidate retrieval", "alpha_status": "required input, development-only, not selected", "available_example": ranking_available, "abstaining_example": ranking_abstained},
        "frame_mn10_policy": {"predicted_graph_count": predicted_graph_count, "fallback_records_expected": predicted_fallback_count, "probability_claim": False, "missed_detection_is_absence": False, "fallback_status": "ABSTAINED"},
        "limitations": [
            "Synthetic worlds are independently authored diagnostics and not human-verified benchmark evidence.",
            "frame_mn10 is uncalibrated; predicted acoustic graphs receive abstaining SES records.",
            "No final alpha or retrieval hyperparameter is selected.",
            "Human verification, calibration and benchmark freezing remain pending.",
        ]
    }
    output_root.mkdir(parents=True, exist_ok=True)
    json_dump(summary, output_root / "phase6a_ses_summary.json")
    jsonl_dump([ses, contradiction_ses, {"ranking_available": ranking_available}, {"ranking_abstained": ranking_abstained}], output_root / "phase6a_ses_examples.jsonl")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6A SES mathematical scoring diagnostics")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    print(json.dumps(run(args.output_root), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
