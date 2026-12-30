# AudioQuest Phase 2 Report — Dataset Engineering Pilot

Status: **AUTOMATED VALIDATION PASSED; FINAL VALIDATION PENDING HUMAN REVIEW**
Normative specification: [RRD v1.0](RRD.pdf)
Configuration: [phase2_pilot.json](../configs/phase2_pilot.json)

## 1. Scope and gate disposition

The complete 25-page RRD v1.0 was read and rendered before implementation.
The approved Phase 2 decisions are consistent with R05, R07, R10, R11 and R12.
The gate dispositions are recorded in
[PHASE_2_GATE_PROPOSAL.md](PHASE_2_GATE_PROPOSAL.md):

- D01 explicitly deferred coherent presence-state inference and thresholds;
  Phase 2 uses ground-truth annotations and never infers absence from detector
  failure.
- D02 explicitly deferred retrieval budgets, fusion and ranking tie-breaking to
  baseline development and calibration.
- D03 approved versioned machine-readable schemas and normative interfaces.
- D04 explicitly deferred learned parser and ranker components.
- D05 approved the ten-class DESED ontology and only validated ESC-50 mappings;
  inference thresholds and model calibration remain deferred.
- D06 approved two independent human reviewers, adjudication, grouped
  paraphrase/counterfactual families and a 10,000-resample paired query-family
  bootstrap with 95% confidence intervals.

No model, CLAP, detector, TCSP, SC-P-TSAG, SES or training execution was run.

## 2. Source inventory and license audit

The reproducible source manifest is
[phase2_source_manifest.json](../datasets/metadata/phase2_source_manifest.json).
The approved DESED-only pilot source inventory contains:

| Quantity | Result |
|---|---:|
| License rows inspected | 1,896 |
| Eligible rows | 1,531 |
| Excluded rows | 365 |
| Unmatched license rows | 0 |
| Eligible foreground rows | 1,482 |
| Eligible background rows | 49 |
| Eligible global source groups | 596 |
| CC0 eligible rows | 716 |
| CC BY 3.0 eligible rows | 815 |

Excluded material includes CC BY-NC 3.0, CC Sampling+ 1.0 and YouTube rows.
All generated event records carry source IDs, license URL/code, creator and
attribution. The earlier Phase 1 limitation remains: unavailable DESED sources
were not reconstructed, and exact DCASE20 reproduction is not claimed.

ESC-50 was deliberately not admitted to the Comp pilot because its labels are
clip-level and no two-reviewer interval audit had validated class mappings
before synthesis. This is a documented scope deviation, not a silent class
mapping.

## 3. Leakage-safe source split

Global source groups were assigned before composition using seed `20260117`.
Same-source variants, derived recordings, foreground/background role aliases and
same-origin files remain together. The achieved source-group counts are:

| Split | Groups | Proportion |
|---|---:|---:|
| Development | 298 | 49.997% |
| Calibration | 119 | 19.966% |
| Validation | 60 | 10.067% |
| Test | 119 | 19.966% |

The pilot uses 100/40/20/40 generated clips in those splits. Automated checks
found no source group in more than one clip split and no query-family split
leakage. Cross-dataset duplicate handling is represented by the global source
key policy; ESC-50 was not selected for this generated corpus.

## 4. AudioQuest-Comp generation

The generator is [phase2_generate_pilot.py](../scripts/phase2_generate_pilot.py).
It is a deterministic Scaper-equivalent compositor implemented with NumPy,
SciPy and the standard WAV writer. Each clip is mono, 16 kHz, PCM16 and exactly
10 seconds. It places isolated DESED source audio at registered intervals,
adds an approved background where available, and adds deterministic seeded
noise at 20, 10, 5 or 0 dB conditions. Each recipe stores its seed, source
groups, background, noise condition, crop interval, gain and rendered checksum.

The exact achieved composition counts are:

| Reasoning category | Clips |
|---|---:|
| Temporal ordering | 40 |
| Event overlap | 40 |
| Duration comparison | 40 |
| Negation | 40 |
| Mixed constraints and repeated-event binding | 40 |
| **Total** | **200** |

The pilot includes near-boundary order/overlap cases, equal-duration cases,
negative negation cases with speech present, varying noise, hard negatives from
the full corpus and four repeated-binding fixture types:

1. one shared event instance satisfies all constraints;
2. different instances satisfy individual relations but no shared witness;
3. multiple valid witnesses are retained;
4. original and counterfactual forms are both relevant through different
   assignments.

## 5. Schemas, queries and qrels

The machine-readable schema version is `audioquest.phase2.schema.v1` and the
logical-form version is `audioquest.logical_form.v1`. Ground-truth annotations
are separate from future model-prediction fields. JSON/JSONL loading and
round-trip serialization are tested by the validator.

The Sem pilot contains 200 query families and 600 queries: original,
equivalent paraphrase and counterfactual/binding-edit variants. Families remain
in the clip's source split. Provisional relevance judgments cover the complete
600-query × 200-audio Cartesian product: 120,000 qrels. Every qrel was
recomputed from the event-instance annotations using the RRD reference
semantics; no counterfactual was automatically labeled negative.

## 6. Validation results

The validator is [phase2_validate.py](../scripts/phase2_validate.py), with its
machine-readable output at
[phase2_validation_report.json](../datasets/metadata/phase2_validation_report.json).

Automated results:

- 200/200 audio files readable and exactly 10 seconds;
- category counts exactly 40 each;
- clip split counts exactly 100/40/20/40;
- 600/600 queries and 120,000/120,000 qrels recomputed;
- no source-group leakage or query-family leakage;
- all audio, query, qrel and review-queue records passed
  [audioquest_phase2_v1.schema.json](../schemas/audioquest_phase2_v1.schema.json);
- strict touching-endpoint, overlap and equal-duration tests passed;
- shared-event binding, relaxed binding and multiple-witness fixtures passed;
- license/provenance fields present on every generated event;
- targeted regression suite: **5 passed**.

Running the repository-wide pytest command also collected the upstream ESC-50
test module, which requires an uninstalled optional `librosa` dependency. The
AudioQuest Phase 2 suite was therefore run explicitly with `python -m pytest
-q tests` and passed; this upstream dependency issue is recorded rather than
concealed.

## 7. Human-review status

The review artifacts are [HUMAN_REVIEW_RUBRIC.md](HUMAN_REVIEW_RUBRIC.md) and
the generated `human_review_queue.jsonl` files. The queue covers all 200 clips,
requires two independent reviewers and has zero review records. No human
verification has been fabricated. Final qrels and final validation status must
remain pending until the reviewers listen to the clips, record event identity
and boundaries, verify incidentals and relations, judge query ambiguity and
relevance, and adjudicate disagreements.

## 8. Deviations and readiness

Documented deviations are:

- ESC-50 was not used in the pilot because its interval-level mappings were not
  human-validated before synthesis;
- Sem and qrel sizes are pilot sizes, not the later 3,000-query target;
- qrels and annotations are provisional until D06 human review completes;
- missing DESED source audio was not fabricated or substituted.

Current readiness is **READY_WITH_SCOPE_PENDING_HUMAN_REVIEW** for the generated
pilot and schema/test artifacts. It is not fully validated and is not approved
for scientific comparison or Phase 3. Stop here pending completion of the
human-review queue and explicit approval for any scaling or Phase 3 work.
