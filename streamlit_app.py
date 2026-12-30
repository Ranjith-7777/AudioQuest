"""Local AudioQuest Phase 2B human-review dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.io import wavfile

from review.phase2b_backend import (
    COMP_ROOT,
    DEFAULT_DB_PATH,
    TARGET_CLASSES,
    audit_split_boundaries,
    compute_iaa,
    export_bundle,
    get_adjudication_cases,
    get_adjudication_payload,
    get_current_review,
    get_reviewer_progress,
    initialize_database,
    list_clips_for_reviewer,
    load_artifacts,
    regenerate_adjudicated_qrels,
    register_user,
    save_adjudication,
    save_review,
    validate_review_schema,
)
from scripts.phase2_common import evaluate_logical_form


PROJECT = Path(__file__).resolve().parent
AI_ROOT = PROJECT / "datasets" / "metadata" / "phase2c_poc"

st.set_page_config(page_title="AudioQuest human review", page_icon=":material/hearing:", layout="wide")


@st.cache_data(show_spinner=False)
def cached_artifacts():
    return load_artifacts()


@st.cache_data(show_spinner=False, max_entries=64)
def cached_waveform(path: str) -> pd.DataFrame:
    sample_rate, data = wavfile.read(path)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        data = data.astype(np.float32) / max(abs(info.min), info.max)
    else:
        data = data.astype(np.float32)
    stride = max(1, len(data) // 3000)
    values = data[::stride]
    times = np.arange(len(values), dtype=np.float32) * stride / float(sample_rate)
    return pd.DataFrame({"time_seconds": times, "amplitude": values})


@st.cache_data(show_spinner=False)
def cached_ai_validation() -> tuple[dict, list[dict], list[dict], list[dict]]:
    summary_path = AI_ROOT / "validation_summary.json"
    if not summary_path.exists():
        return {}, [], [], []
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    def read_jsonl(name: str) -> list[dict]:
        path = AI_ROOT / name
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    return summary, read_jsonl("ai_clip_validation.jsonl"), read_jsonl("ai_event_validation.jsonl"), read_jsonl("ai_query_validation.jsonl")


def render_waveform(audio: dict) -> None:
    path = PROJECT / audio["audio_path"]
    st.audio(path, format="audio/wav", width="stretch")
    waveform = cached_waveform(str(path))
    line = alt.Chart(waveform).mark_line(color="#1f6feb", strokeWidth=1).encode(
        x=alt.X("time_seconds:Q", title="Time (seconds)"),
        y=alt.Y("amplitude:Q", title="Amplitude", scale=alt.Scale(domain=[-1, 1])),
        tooltip=[alt.Tooltip("time_seconds:Q", format=".3f"), alt.Tooltip("amplitude:Q", format=".3f")],
    )
    event_rows = pd.DataFrame(
        [
            {"start": event["start_seconds"], "end": event["end_seconds"], "event_class": event["event_class"], "event_id": event["event_id"]}
            for event in audio.get("events", [])
        ]
    )
    chart = line
    if not event_rows.empty:
        spans = alt.Chart(event_rows).mark_rect(opacity=0.16).encode(
            x=alt.X("start:Q"),
            x2=alt.X2("end:Q"),
            color=alt.Color("event_class:N", title="Event class"),
            tooltip=["event_id:N", "event_class:N", "start:Q", "end:Q"],
        )
        chart = spans + line
    st.altair_chart(chart.properties(height=250), width="stretch")


def review_lookup(rows: list[dict], key: str) -> dict:
    return {row[key]: row for row in rows}


def action_index(value: str) -> int:
    options = ["unreviewed", "accept", "reject", "uncertain", "correct"]
    return options.index(value) if value in options else 0


def render_reviewer_page(reviewer_id: str, annotations: list[dict], queries: list[dict]) -> None:
    clips = list_clips_for_reviewer(DEFAULT_DB_PATH, reviewer_id)
    with st.sidebar:
        st.subheader("Your progress")
        progress = get_reviewer_progress(DEFAULT_DB_PATH, reviewer_id)
        st.metric("Submitted clips", f"{progress['submitted']} / {len(annotations)}")
        st.caption("Only your own drafts and submissions are visible in reviewer mode.")
        split_filter = st.selectbox("Split", ["all", "development", "calibration", "validation", "test"], key="review_split")
        category_filter = st.selectbox("Reasoning category", ["all", "order", "overlap", "duration", "negation", "mixed_binding"], key="review_category")
        status_filter = st.selectbox("Review status", ["all", "unreviewed", "draft", "submitted"], key="review_status")
    filtered = [
        clip for clip in clips
        if (split_filter == "all" or clip["split"] == split_filter)
        and (category_filter == "all" or clip["reasoning_category"] == category_filter)
        and (status_filter == "all" or clip["status"] == status_filter)
    ]
    if not filtered:
        st.info("No clips match the current filters.")
        return
    labels = [f"{clip['audio_id']} · {clip['split']} · {clip['reasoning_category']} · {clip['status']}" for clip in filtered]
    selected_label = st.selectbox("Clip to review", labels, key="selected_clip")
    selected_id = selected_label.split(" · ", 1)[0]
    by_audio = {record["audio_id"]: record for record in annotations}
    by_audio_queries: dict[str, list[dict]] = {}
    for query in queries:
        by_audio_queries.setdefault(query["audio_id"], []).append(query)
    audio = by_audio[selected_id]
    clip_queries = by_audio_queries.get(selected_id, [])
    current = get_current_review(DEFAULT_DB_PATH, selected_id, reviewer_id)
    event_current = review_lookup(current["events"], "event_id")
    query_current = review_lookup(current["queries"], "query_id")
    incidental_current = review_lookup(current["incidentals"], "incidental_id")

    st.header(f"Review {audio['audio_id']}")
    st.caption(f"Split: {audio['split']} · Category: {audio['reasoning_category']} · Fixture: {audio.get('binding_fixture') or 'none'}")
    render_waveform(audio)
    st.info("Machine recommendations are hidden during initial independent review. They remain in the separate AI/audit view and may be exposed only after independent submissions are complete.")
    with st.expander("Composition and provenance", expanded=False):
        st.json({"composition": audio["composition"], "events": audio["events"]}, expanded=False)

    with st.form(f"review_form_{reviewer_id}_{selected_id}", border=True):
        st.subheader("Clip-level review")
        previous_clip = current.get("clip") or {}
        heard = st.checkbox("I listened to the complete 10-second clip", value=bool(previous_clip.get("heard", 0)), key=f"heard_{selected_id}")
        masking_options = ["unreviewed", "none", "minor_masking", "major_masking", "clipping"]
        old_masking = previous_clip.get("masking_status", "unreviewed")
        masking = st.selectbox("Masking or clipping", masking_options, index=masking_options.index(old_masking) if old_masking in masking_options else 0, key=f"masking_{selected_id}")
        background_notes = st.text_area("Background and incidental-sound notes", value=previous_clip.get("background_notes", ""), key=f"background_{selected_id}")
        clip_notes = st.text_area("Overall review notes", value=previous_clip.get("notes", ""), key=f"clip_notes_{selected_id}")

        st.subheader("Event identity and timestamp verification")
        st.dataframe(
            pd.DataFrame([
                {"event_id": event["event_id"], "class": event["event_class"], "start": event["start_seconds"], "end": event["end_seconds"], "source": event["source_recording_id"]}
                for event in audio["events"]
            ]),
            hide_index=True,
            width="stretch",
        )
        event_payloads = []
        for event in audio["events"]:
            previous = event_current.get(event["event_id"], {})
            st.markdown(f"**{event['event_id']} — {event['event_class']}**")
            cols = st.columns([1.2, 1.3, 1, 1, 1])
            with cols[0]:
                action = st.selectbox("Action", ["unreviewed", "accept", "reject", "uncertain", "correct"], index=action_index(previous.get("action", "unreviewed")), key=f"event_action_{selected_id}_{event['event_id']}")
            with cols[1]:
                old_class = previous.get("observed_class", event["event_class"])
                observed_class = st.selectbox("Audible class", TARGET_CLASSES, index=TARGET_CLASSES.index(old_class) if old_class in TARGET_CLASSES else 0, key=f"event_class_{selected_id}_{event['event_id']}")
            with cols[2]:
                observed_start = st.number_input("Start (s)", min_value=0.0, max_value=10.0, value=float(previous.get("observed_start", event["start_seconds"])), step=0.01, format="%.3f", key=f"event_start_{selected_id}_{event['event_id']}")
            with cols[3]:
                observed_end = st.number_input("End (s)", min_value=0.0, max_value=10.0, value=float(previous.get("observed_end", event["end_seconds"])), step=0.01, format="%.3f", key=f"event_end_{selected_id}_{event['event_id']}")
            with cols[4]:
                confidence_options = ["unreviewed", "high", "medium", "low"]
                old_conf = previous.get("confidence", "unreviewed")
                confidence = st.selectbox("Confidence", confidence_options, index=confidence_options.index(old_conf) if old_conf in confidence_options else 0, key=f"event_conf_{selected_id}_{event['event_id']}")
            audible_options = ["unreviewed", "audible", "not_audible", "uncertain"]
            old_audible = previous.get("audible", "unreviewed")
            audible = st.selectbox("Audible identity", audible_options, index=audible_options.index(old_audible) if old_audible in audible_options else 0, key=f"event_audible_{selected_id}_{event['event_id']}")
            timestamp_options = ["unreviewed", "verified", "corrected", "uncertain"]
            old_timestamp = previous.get("timestamp_status", "unreviewed")
            timestamp_status = st.selectbox("Timestamp status", timestamp_options, index=timestamp_options.index(old_timestamp) if old_timestamp in timestamp_options else 0, key=f"event_time_{selected_id}_{event['event_id']}")
            notes = st.text_input("Event notes", value=previous.get("notes", ""), key=f"event_notes_{selected_id}_{event['event_id']}")
            event_payloads.append({"event_id": event["event_id"], "action": action, "observed_class": observed_class, "observed_start": observed_start, "observed_end": observed_end, "audible": audible, "timestamp_status": timestamp_status, "confidence": confidence, "notes": notes})

        st.subheader("Incidental sounds")
        st.caption("Add only actually audible incidental events. Blank rows are not judgments.")
        incidental_payloads = []
        for index in range(5):
            incidental_id = f"incidental-{index + 1:02d}"
            previous = incidental_current.get(incidental_id, {})
            cols = st.columns([1.5, 1.2, 1, 1, 1.1, 2])
            with cols[0]:
                incidental_options = ["-- none --"] + TARGET_CLASSES
                old_inc_class = previous.get("event_class", "-- none --")
                inc_class = st.selectbox("Class", incidental_options, index=incidental_options.index(old_inc_class) if old_inc_class in incidental_options else 0, key=f"inc_class_{selected_id}_{index}")
            with cols[1]:
                inc_action = st.selectbox("Action", ["unreviewed", "accept", "reject", "uncertain", "correct"], index=action_index(previous.get("action", "unreviewed")), key=f"inc_action_{selected_id}_{index}")
            with cols[2]:
                inc_start = st.number_input("Start", min_value=0.0, max_value=10.0, value=float(previous.get("observed_start", 0.0)), step=0.01, key=f"inc_start_{selected_id}_{index}")
            with cols[3]:
                inc_end = st.number_input("End", min_value=0.0, max_value=10.0, value=float(previous.get("observed_end", 0.5)), step=0.01, key=f"inc_end_{selected_id}_{index}")
            with cols[4]:
                inc_conf_options = ["unreviewed", "high", "medium", "low"]
                old_inc_conf = previous.get("confidence", "unreviewed")
                inc_conf = st.selectbox("Confidence", inc_conf_options, index=inc_conf_options.index(old_inc_conf) if old_inc_conf in inc_conf_options else 0, key=f"inc_conf_{selected_id}_{index}")
            with cols[5]:
                inc_notes = st.text_input("Notes", value=previous.get("notes", ""), key=f"inc_notes_{selected_id}_{index}")
            if inc_class != "-- none --":
                incidental_payloads.append({"incidental_id": incidental_id, "event_class": inc_class, "observed_start": inc_start, "observed_end": inc_end, "action": inc_action, "confidence": inc_conf, "notes": inc_notes})

        st.subheader("Query and logical-form review")
        query_payloads = []
        for query in clip_queries:
            previous = query_current.get(query["query_id"], {})
            with st.expander(f"{query['variant']} · {query['query_id']}", expanded=query["variant"] == "original"):
                st.write(query["query_text"])
                st.json(query["logical_form"], expanded=False)
                provisional = evaluate_logical_form(query["logical_form"], audio["events"])
                st.caption(f"Provisional automated relevance for this clip: {bool(provisional['relevance'])}; this is not a human judgment.")
                action = st.selectbox("Query action", ["unreviewed", "accept", "reject", "uncertain", "correct"], index=action_index(previous.get("action", "unreviewed")), key=f"query_action_{selected_id}_{query['query_id']}")
                ambiguity_options = ["unreviewed", "supported", "ambiguous", "unsupported"]
                old_ambiguity = previous.get("ambiguity", "unreviewed")
                ambiguity = st.selectbox("Scope", ambiguity_options, index=ambiguity_options.index(old_ambiguity) if old_ambiguity in ambiguity_options else 0, key=f"query_ambiguity_{selected_id}_{query['query_id']}")
                cf_options = ["unreviewed", "correct", "incorrect", "uncertain", "not_applicable"]
                old_cf = previous.get("counterfactual_correct", "unreviewed")
                counterfactual_correct = st.selectbox("Counterfactual / transformation", cf_options, index=cf_options.index(old_cf) if old_cf in cf_options else 0, key=f"query_cf_{selected_id}_{query['query_id']}")
                relevance_options = ["unreviewed", "relevant", "not relevant", "uncertain"]
                old_relevance = previous.get("relevance_judgment")
                old_label = "relevant" if old_relevance == 1 else "not relevant" if old_relevance == 0 else "unreviewed"
                relevance = st.selectbox("Relevance for this clip", relevance_options, index=relevance_options.index(old_label), key=f"query_rel_{selected_id}_{query['query_id']}")
                query_notes = st.text_area("Query notes", value=previous.get("notes", ""), key=f"query_notes_{selected_id}_{query['query_id']}")
                query_payloads.append({"query_id": query["query_id"], "action": action, "ambiguity": ambiguity, "counterfactual_correct": counterfactual_correct, "relevance_judgment": 1 if relevance == "relevant" else 0 if relevance == "not relevant" else None, "notes": query_notes})

        st.divider()
        save_draft = st.form_submit_button("Save draft", icon=":material/save:")
        submit_review = st.form_submit_button("Submit independent review", type="primary", icon=":material/check:")
    if save_draft or submit_review:
        try:
            save_review(DEFAULT_DB_PATH, reviewer_id, selected_id, {"heard": heard, "masking_status": masking, "background_notes": background_notes, "notes": clip_notes}, event_payloads, incidental_payloads, query_payloads, submit=submit_review)
            st.success("Review submitted." if submit_review else "Draft saved.")
            st.rerun()
        except Exception as exc:
            st.error(str(exc))


def render_adjudicator_page(adjudicator_id: str, annotations: list[dict]) -> None:
    cases = get_adjudication_cases(DEFAULT_DB_PATH)
    st.header("Adjudication")
    st.caption("Only clips with two submitted independent reviews appear here. Every resolution is versioned and appended to the audit log.")
    if not cases:
        st.info("No unresolved disagreements are available yet.")
        return
    labels = [f"{case['audio_id']} · {case['scope']} · {case['target_id']}" for case in cases]
    selected = st.selectbox("Disagreement", labels, key="adjudication_case")
    case = cases[labels.index(selected)]
    payload = get_adjudication_payload(DEFAULT_DB_PATH, case)
    by_audio = {record["audio_id"]: record for record in annotations}
    audio = by_audio[case["audio_id"]]
    render_waveform(audio)
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader(f"Reviewer A: {case['reviewer_a']}")
        st.json(payload["reviewer_a"] or {"status": "missing"}, expanded=False)
    with col_b:
        st.subheader(f"Reviewer B: {case['reviewer_b']}")
        st.json(payload["reviewer_b"] or {"status": "missing"}, expanded=False)
    with st.form("adjudication_form", border=True):
        decision = st.selectbox("Resolution", ["accept_a", "accept_b", "corrected", "uncertain"], key="adj_decision")
        selected_row = payload["reviewer_a"] if decision == "accept_a" else payload["reviewer_b"]
        resolution = dict(selected_row or {})
        if decision == "corrected":
            if case["scope"] == "event":
                resolution["action"] = st.selectbox("Final event action", ["accept", "reject", "uncertain", "correct"], key="adj_event_action")
                event_class = resolution.get("observed_class", audio["events"][0]["event_class"])
                resolution["observed_class"] = st.selectbox("Final class", TARGET_CLASSES, index=TARGET_CLASSES.index(event_class) if event_class in TARGET_CLASSES else 0, key="adj_event_class")
                resolution["observed_start"] = st.number_input("Final start", min_value=0.0, max_value=10.0, value=float(resolution.get("observed_start", 0.0)), step=0.01, key="adj_event_start")
                resolution["observed_end"] = st.number_input("Final end", min_value=0.0, max_value=10.0, value=float(resolution.get("observed_end", 1.0)), step=0.01, key="adj_event_end")
                resolution["confidence"] = st.selectbox("Final confidence", ["high", "medium", "low", "uncertain"], key="adj_event_confidence")
            elif case["scope"] == "query":
                resolution["action"] = st.selectbox("Final query action", ["accept", "reject", "uncertain", "correct"], key="adj_query_action")
                resolution["ambiguity"] = st.selectbox("Final scope", ["supported", "ambiguous", "unsupported"], key="adj_query_ambiguity")
                resolution["counterfactual_correct"] = st.selectbox("Final transformation", ["correct", "incorrect", "uncertain", "not_applicable"], key="adj_query_cf")
                relevance = st.selectbox("Final relevance", ["relevant", "not relevant", "uncertain"], key="adj_query_relevance")
                resolution["relevance_judgment"] = 1 if relevance == "relevant" else 0 if relevance == "not relevant" else None
            else:
                resolution["action"] = st.selectbox("Final incidental action", ["accept", "reject", "uncertain", "correct"], key="adj_inc_action")
                resolution["event_class"] = st.selectbox("Final incidental class", TARGET_CLASSES, key="adj_inc_class")
                resolution["observed_start"] = st.number_input("Final incidental start", min_value=0.0, max_value=10.0, value=float(resolution.get("observed_start", 0.0)), step=0.01, key="adj_inc_start")
                resolution["observed_end"] = st.number_input("Final incidental end", min_value=0.0, max_value=10.0, value=float(resolution.get("observed_end", 1.0)), step=0.01, key="adj_inc_end")
        elif decision == "uncertain":
            resolution = {"action": "uncertain", "reason": "adjudicator marked unresolved"}
        notes = st.text_area("Adjudication rationale", key="adj_notes")
        save = st.form_submit_button("Save adjudication", type="primary", icon=":material/gavel:")
    if save:
        try:
            save_adjudication(DEFAULT_DB_PATH, adjudicator_id, case["audio_id"], case["scope"], case["target_id"], decision, resolution, notes)
            st.success("Adjudication saved to the append-only audit trail.")
            st.rerun()
        except Exception as exc:
            st.error(str(exc))


def render_audit_page() -> None:
    st.header("Agreement, integrity and export")
    split_audit = audit_split_boundaries()
    iaa = compute_iaa(DEFAULT_DB_PATH)
    with st.container(horizontal=True):
        st.metric("Split audit", split_audit["status"])
        st.metric("Paired submitted clips", iaa["paired_submitted_clips"])
        st.metric("Event action κ", "—" if iaa["event_action_cohen_kappa"] is None else f"{iaa['event_action_cohen_kappa']:.3f}")
        st.metric("Query relevance κ", "—" if iaa["query_relevance_cohen_kappa"] is None else f"{iaa['query_relevance_cohen_kappa']:.3f}")
    with st.expander("Dataset split audit", expanded=True):
        st.json(split_audit)
    with st.expander("Inter-annotator agreement", expanded=True):
        st.json(iaa)
    with st.expander("Review database schema validation", expanded=False):
        errors = validate_review_schema(DEFAULT_DB_PATH)
        st.success("No database schema errors." if not errors else "Schema errors found.")
        if errors:
            st.json(errors)
    result = regenerate_adjudicated_qrels(DEFAULT_DB_PATH, require_all=True)
    if result["status"] != "COMPLETE":
        st.warning(f"Benchmark freezing is blocked: {result['finalized_clips']} of 200 clips are complete. Unreviewed samples are never marked verified.")
    else:
        st.success(f"All clips are complete. {len(result['qrels'])} adjudicated qrels are ready for export.")
    if st.button("Export review bundle", type="primary", icon=":material/download:"):
        try:
            bundle = export_bundle(DEFAULT_DB_PATH, require_complete=False)
            st.session_state["last_bundle"] = bundle
            st.success(f"Bundle exported to {bundle['directory']}")
        except Exception as exc:
            st.error(str(exc))
    bundle = st.session_state.get("last_bundle")
    if bundle:
        st.download_button("Download latest review bundle", data=bundle["zip_bytes"], file_name="audioquest_phase2b_review_bundle.zip", mime="application/zip", icon=":material/download:")
        st.caption("The manifest records whether the bundle is final or still pending review/adjudication.")


def render_ai_validation_page() -> None:
    summary, clip_records, event_records, query_records = cached_ai_validation()
    st.header("AI-assisted validation")
    if not summary:
        st.info("No Phase 2C proof-of-concept validation artifacts are available yet.")
        return
    st.warning("Machine recommendations are advisory only. Human records are stored in a separate SQLite database and are not modified by this page.")
    coverage = summary.get("coverage", {})
    results = summary.get("results", {})
    with st.container(horizontal=True):
        st.metric("POC clips", summary.get("scope", {}).get("clip_count", 0))
        st.metric("Queries checked", summary.get("scope", {}).get("query_count", 0))
        st.metric("Selected qrel pairs", summary.get("scope", {}).get("qrel_pairs", 0))
        st.metric("Model coverage", f"{100 * coverage.get('pretrained_model_coverage', 0):.1f}%")
    st.subheader("Validation coverage and results")
    st.json({"coverage": coverage, "results": results, "estimated_workload_reduction": summary.get("estimated_workload_reduction", {})}, expanded=False)
    if clip_records:
        st.subheader("Clip recommendations")
        st.dataframe(pd.DataFrame(clip_records), hide_index=True, width="stretch")
    flagged_queries = [record for record in query_records if record.get("flags")]
    st.subheader("Flagged query checks")
    if flagged_queries:
        st.dataframe(pd.DataFrame(flagged_queries), hide_index=True, width="stretch")
    else:
        st.success("No deterministic logical-form failures were found.")
    st.subheader("Model dependency audit")
    st.json(summary.get("model_evaluation", {}), expanded=False)
    st.caption("The proof of concept used no model downloads and produced no human judgments or benchmark-freeze decision.")


initialize_database(DEFAULT_DB_PATH)
st.title("AudioQuest — Phase 2B human review")
st.caption("Review state is persisted in SQLite. Original Phase 2 audio, annotations, queries and provisional qrels are read-only.")

with st.sidebar:
    st.header("Session")
    role = st.selectbox("Mode", ["reviewer", "adjudicator", "audit", "AI validation"], key="app_role")
    user_id = st.text_input("Reviewer or adjudicator ID", value=st.session_state.get("user_id", ""), key="user_id_input")
    if user_id.strip():
        st.session_state["user_id"] = user_id.strip()

annotations, queries = cached_artifacts()
if not st.session_state.get("user_id"):
    st.info("Enter a unique ID in the sidebar to begin. Reviewer IDs must not be shared.")
elif role == "reviewer":
    register_user(DEFAULT_DB_PATH, st.session_state["user_id"], "reviewer")
    render_reviewer_page(st.session_state["user_id"], annotations, queries)
elif role == "adjudicator":
    register_user(DEFAULT_DB_PATH, st.session_state["user_id"], "adjudicator")
    render_adjudicator_page(st.session_state["user_id"], annotations)
elif role == "AI validation":
    register_user(DEFAULT_DB_PATH, st.session_state["user_id"], "audit")
    render_ai_validation_page()
else:
    register_user(DEFAULT_DB_PATH, st.session_state["user_id"], "audit")
    render_audit_page()

