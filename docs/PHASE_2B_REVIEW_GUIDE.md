# AudioQuest Phase 2B review guide

## Launch

From the AudioQuest project directory:

```powershell
python -m streamlit run streamlit_app.py --server.port 8502
```

Open the local URL shown by Streamlit, normally
`http://localhost:8502`. The app creates
`datasets/metadata/phase2_review.sqlite3` on first launch. This database is
separate from the original Phase 2 artifacts; the dashboard never overwrites
the generated WAVs, annotations, queries or provisional qrels.

## Reviewer workflow

1. Select **reviewer** mode and enter a unique reviewer ID. Do not share IDs.
2. Filter by split/category/status and open a clip.
3. Listen to the complete clip, inspect the waveform and proposed event spans,
   and review every generated event's audible identity and timestamps.
4. Add incidental sounds only when actually audible. Leave unused incidental
   rows blank.
5. Review all three query-family variants, their logical forms, ambiguity,
   counterfactual transformation and relevance for the displayed clip.
6. Use **Save draft** for resumable progress. Use **Submit independent review**
   only after every displayed event and query has a judgment and the complete
   clip has been heard.

Reviewer mode is scoped to the current reviewer ID. It does not display another
reviewer's initial judgments or disagreement details.

## Adjudication workflow

After two reviewers submit the same clip, select **adjudicator** mode with a
separate adjudicator ID. Resolve each disagreement by accepting reviewer A,
accepting reviewer B, entering a correction, or marking the item uncertain.
Include the rationale. Each resolution is versioned and added to the append-only
audit log.

The **audit** mode reports split leakage, inter-annotator agreement and review
schema status. It can export a review bundle at any time, but the benchmark
manifest remains pending until every clip has two submitted reviews and every
disagreement is resolved. Adjudicated qrels are generated only from final
consensus/adjudication event annotations using the RRD R07 semantics.

## Estimated workload

The pilot contains 200 clips, each 10 seconds, with three query-family members
per clip. Two independent reviewers therefore perform up to 400 clip reviews
and 1,200 query-form checks. A practical planning estimate is 3–5 minutes per
clip for ordinary cases, with mixed-binding and incidental-sound cases taking
longer: approximately 10–17 hours per reviewer, or 20–34 person-hours before
adjudication. Add time for any disagreements and corrections. These are planning
estimates, not recorded human results.

No sample may be marked human-verified by script, and no Phase 3 work should
begin until the review queue, adjudications, final exports and benchmark-freeze
approval are complete.
