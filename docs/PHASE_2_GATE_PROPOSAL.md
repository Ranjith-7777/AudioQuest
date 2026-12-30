# AudioQuest Phase 2 Gate Proposal

Status: **APPROVED FOR PHASE 2 PILOT GENERATION; FINAL VALIDATION PENDING HUMAN REVIEW**

This document records the source audit and the approved Phase 2 gate dispositions. The normative RRD v1.0 is present and was read completely (25 pages, rendered and visually checked). Pilot generation is authorized under the ground-truth-only scope; final validation remains blocked until the required two-reviewer human audit and adjudication are complete.

## RRD gate and reconciliation

`docs/RRD.pdf` is the normative specification. It contains 25 pages; the controlling requirements are R05/R07 for typed variables, shared-event binding, distinctness and strict temporal semantics; R10 for source-level splitting, licensing, audible-boundary review, Scaper recipes and frozen qrels; R11/R12 for traceability and validation; and D01-D06 for approval-controlled implementation decisions.

The previously agreed ten Phase 2 decisions are consistent with RRD v1.0:

- the conservative license allowlist excludes unknown or incompatible sources;
- the 10-class DESED ontology is retained;
- ESC-50 is supplementary only and cannot supply exact event boundaries without an interval-level listening audit;
- global source groups are split before composition at 50/20/10/20;
- annotations use exact R07 semantics, shared variables and explicit distinctness;
- counterfactual and multi-query relevance is evaluated from independently verified event annotations;
- missing DESED sources are reported, not fabricated or silently substituted.

The prior `Base.pdf` remains only a reference paper and is not used as the normative specification.

## Source findings

- DESED has 10 target foreground classes and enough eligible isolated material for a 200-clip pilot.
- The available DESED package has 42 `background_long` files, 12 MUSAN CC0 backgrounds, and no training-background or validation soundbank files.
- DESED license tables map all 1,896 extracted WAVs after normalizing the documented `foreground1` to `foreground_on_off` alias.
- ESC-50 has 2,000 validated clips, but its `category` field is a clip-level label, not an exact audible interval annotation. It should not be used to assert exact event boundaries without a listening audit.
- 42 numeric Freesound IDs occur in both ESC-50 `src_file` metadata and DESED license IDs. Those IDs must share one global source group if both datasets are used.
- 170 DESED source IDs are reused across foreground variants; 36 are reused across foreground and background roles. These related files must remain in one split.

## Source policy accepted for the pilot scope

The stated Phase 2 decisions approve using only:

1. DESED Freesound CC0 and CC BY 3.0 foreground recordings.
2. DESED MUSAN background recordings marked CC0.
3. DESED Freesound CC0 and CC BY 3.0 `background_long` recordings.

CC BY-NC, CC Sampling+, and YouTube recordings remain excluded because their restrictions are not approved for this pilot. ESC-50 remains an audited reference/auxiliary source; it is not admitted to the Comp pilot unless a particular interval is manually verified and the source is license-compatible.

## Ontology accepted for the pilot scope

The canonical ontology is the 10 DESED target classes:

`Alarm_bell_ringing`, `Blender`, `Cat`, `Dishes`, `Dog`, `Electric_shaver_toothbrush`, `Frying`, `Running_water`, `Speech`, and `Vacuum_cleaner`.

DESED variants such as `_nOn`, `_nOff`, `_nOn_nOff`, `foreground_on_off`, and `foreground_short` would preserve their `source_variant` but map to the canonical event class. No ESC-50 category would be automatically merged into a DESED class. For example, `church_bells` would not automatically become `Alarm_bell_ringing`, and `pouring_water` would not automatically become `Running_water`.

Background identity, background role, source dataset, and manually observed incidental events would be separate provenance fields, not target ontology classes.

## Split accepted for the pilot scope

Split before composition using a deterministic seeded assignment of global source groups. A source group includes:

- the dataset and source ID;
- all derived clips for that source ID;
- all DESED variants and role aliases for that source;
- any matching ESC-50/DESED Freesound source ID.

The requested 50/20/10/20 proportions apply to source groups. The pilot generator will report the achieved integer counts and deviations rather than silently claiming exact proportions. Composition quotas remain targets, as required by R10.

## Approved annotation contract (D03)

The eventual JSONL schema would contain at least:

- `audio_id`, `split`, `duration_seconds`, and rendered-audio checksum;
- event instances with `event_id`, canonical class, source recording ID, source path, start/end timestamps, source interval, and license/attribution;
- composition recipe, random seed, background ID, gain/SNR, and source variants;
- query ID, query family, natural-language query, canonical logical form, applicable corpus ID, relevance label, witness assignments, and review status.

R07 freezes the semantics: `BEFORE(x,y)` is `end(x) < start(y)`, `AFTER(x,y)` is its inverse, `OVERLAP` requires positive intersection, `LONGER` is strict duration comparison, touching endpoints satisfy neither `BEFORE` nor `OVERLAP`, and a conjunction must be witnessed by one assignment respecting explicit distinctness. D03 is approved with versioned machine-readable JSON/JSONL schemas, separate ground-truth and future prediction fields, schema validation, and round-trip serialization tests. The implementation records schema version `audioquest.phase2.schema.v1` and logical-form version `audioquest.logical_form.v1`.

## Proposed 200-clip allocation

The requested total is preserved:

| Reasoning category | Clips |
|---|---:|
| Order | 40 |
| Overlap | 40 |
| Duration | 40 |
| Negation | 40 |
| Mixed reasoning and repeated-event binding | 40 |
| Total | 200 |

Each recording may receive multiple applicable queries and counterfactuals. Relevance will be computed per query/corpus pair, not as one positive label per recording. The five repeated-event fixtures required by the task will include at least:

1. One event instance satisfying every conjunct.
2. Different instances satisfying separate conjuncts with no shared witness.
3. Multiple valid witnesses.
4. Original and counterfactual queries satisfied by different assignments.
5. An ambiguous/unsupported case retained as a failed or review-needed fixture rather than silently relabeled.

## Approved gate dispositions

The following are not resolved by the ten source/semantics decisions and cannot be defaulted by the agent:

| Gate | RRD requirement | Current status |
|---|---|---|
| D01 | Coherent presence-state inference and thresholds | Explicitly deferred. Phase 2 uses independently verified ground-truth event annotations and never treats detector failure as absence. |
| D02 | Retrieval budgets, fusion and tie-breaking | Explicitly deferred to baseline development/calibration before test evaluation. |
| D03 | Versioned schemas and interfaces | Approved; implemented as `audioquest.phase2.schema.v1` and `audioquest.logical_form.v1`. |
| D04 | Learned parser/ranker | Explicitly deferred; excluded from Phase 2. |
| D05 | Ontology and calibration/checkpoint decisions | 10-class DESED ontology approved; validated ESC-50 mappings only, with inference thresholds and model calibration deferred. Unsupported/ambiguous labels are recorded. |
| D06 | Human-review rubric and bootstrap grouping | Approved; two independent reviewers, adjudication, family-grouped paraphrase/counterfactuals, and 10,000-resample paired query-family bootstrap with 95% intervals. |

Pilot generation is authorized under these dispositions. Final validation cannot be declared complete until the review queue is filled by two actual independent reviewers and disagreements are adjudicated. No models or TCSP/SC-P-TSAG/SES work will run.
