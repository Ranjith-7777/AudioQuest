# AudioQuest Phase 2 Human-Review Rubric

Version: `audioquest.phase2.human_review.v1`
Normative basis: RRD v1.0, R10, R11, R12 and D06

The generated review queue is a request for review, not a review record. No
human-review result may be entered unless two independent reviewers actually
listen to the clip and record their decisions. Disagreements require an
adjudication record naming the adjudicator and the resolved rationale.

For every clip, each reviewer records:

1. **Audible event identity** — whether every claimed target event is audible,
   its class, and whether an incidental target-class event is present.
2. **Timestamp accuracy** — observed start/end in seconds, boundary confidence,
   and whether the proposed interval is acceptable within the registered
   tolerance. Touching boundaries must remain distinguishable from overlap.
3. **Incidental events and background** — audible unannotated events,
   background identity, clipping, silence, or masking.
4. **Temporal relations** — independently verified BEFORE, AFTER and OVERLAP
   judgments using strict RRD semantics.
5. **Duration comparisons** — independently verified LONGER judgments,
   including equal-duration edge cases.
6. **Negation** — whether the absent class is genuinely absent from the full
   clip; a missed or masked event is not automatically evidence of absence.
7. **Variable binding** — whether one event instance satisfies the complete
   conjunction, including repeated-event and multiple-witness fixtures.
8. **Query clarity** — supported, ambiguous, or unsupported, with the reason.
9. **Relevance correctness** — whether the provisional qrel is supported by
   the reviewed event instances and RRD logical form.

Required record fields are `clip_id`, `reviewer_id`, `reviewer_independent`;
the rubric version; per-event observations; per-query judgments; confidence;
free-text notes; and timestamp. Adjudication records additionally contain the
two source reviewer record IDs, the disagreement type, adjudicator ID, and the
resolution.

Paraphrases and counterfactuals remain grouped by `query_family_id`. Final
comparative evaluation must use a paired query-family cluster bootstrap with
10,000 resamples and 95% confidence intervals. Individual paraphrases must not
be treated as independent bootstrap units.

Current pilot status: **pending human review**. The project contains a review
queue but no fabricated reviewer or adjudication records.
