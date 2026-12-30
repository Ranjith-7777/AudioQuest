# AudioQuest Phase 2C — Final Automated Validation Report

Status: `FULL_AUTOMATED_VALIDATION_COMPLETE_PENDING_HUMAN_REVIEW`

This report covers deterministic validation of the complete 200-clip AudioQuest-Comp pilot. It does not fabricate human judgments, replace original queries, freeze the benchmark, download model checkpoints, train models, or begin Phase 3.

## Scope and RRD compliance

The validator uses `docs/RRD.pdf` as the normative specification and preserves the approved D01–D06 boundaries. No new model, calibration, ranking or evaluation policy was introduced. The run uses only existing Python dependencies and the existing RRD reference semantics.

All 200 clips were processed across the four RRD split assignments:

| Split | Clips | Queries |
|---|---:|---:|
| Development | 100 | 300 |
| Calibration | 40 | 120 |
| Validation | 20 | 60 |
| Test | 40 | 120 |

Source groups and query families have no cross-split leaks. Query audio/split assignments and qrel candidate-audio split fields are consistent.

## Automated results

- 200/200 clips validated against composition recipes and waveforms.
- 470 event instances checked for source-group membership, source intervals, rendered intervals, checksums, waveform shape and rendered energy.
- 600/600 logical forms validated, with zero logical-form failures.
- 120,000/120,000 provisional qrels audited and recomputed with zero mismatches.
- 40,000 counterfactual qrels evaluated; 2,136 were positive. Counterfactuals were evaluated, not assumed negative.
- 121,310 machine records passed the Phase 2C schema.
- No model inference or LLM review was used; coverage for both is 0%.

The recipe checker uses the registered 0.01-second tolerance for resampling and WAV-frame rounding. This tolerance does not change strict RRD temporal semantics.

## Investigation of the 40 flagged paraphrases

All 40 flags are the same generator defect repeated across distinct query families. The original paraphrase is:

> What recording has alarm bell ringing followed by dog?

Its preserved logical form requires:

```text
BEFORE(alarm_bell_ringing, dog)
AND BEFORE(dog, cat)
```

The surface text names the first relation but contains no valid reference to the required `Cat` event. Under RRD’s conjunction and shared-variable semantics, this is an automated assessment of a likely genuine semantic omission, not a valid implicit reference. Results:

- likely genuine semantic omissions: 40
- valid implicit-reference candidates: 0
- unresolved automated cases: 0
- human confirmation required: 40

The proposed correction, without modifying the original artifact, is:

> What recording has alarm bell ringing before dog, and that dog before cat?

Each proposal preserves the original text, original logical form, family ID and split. Corrections are proposals only and must be independently reviewed before any query replacement.

## Retrieval qrel split audit

The original full Cartesian qrel artifact remains preserved: 120,000 rows. It contains 16,800 rows pairing development/calibration queries with test candidates. Those rows were audited but were not supplied to any model development or calibration process.

Two derived views were created:

- `retrieval_qrels_dev_calibration_safe.jsonl`: 34,800 same-split development/calibration rows, with zero test rows.
- `retrieval_qrels_test_holdout.jsonl`: 4,800 same-split test rows, reserved for the post-freeze evaluation gate.

The safe view is the only authorized qrel input for development or calibration. The test holdout remains separate. No model training, model development or calibration occurred in this run.

## Human-review queue and blinding

`final_human_review_queue.jsonl` contains 240 queue items:

- 80 priority-1 items: 40 flagged clip families plus 40 flagged query-text/logical-form items.
- 160 priority-2 items: the remaining pilot clips.

The queue contains no machine explanations or proposed correction text. It records that two independent reviewers are required and that initial judgments must remain blinded. Machine details are in the separate `machine_review_triage.jsonl` and `query_correction_proposals.jsonl` artifacts.

The Streamlit reviewer mode now explicitly hides machine recommendations during initial independent review. The separate AI/audit view can be used only after independent submissions are complete. No human-review SQLite records were created or modified by this run.

## Workload and limitations

The deterministic pass performed 121,310 automated prechecks, but removed zero human-review items. Guaranteed workload reduction is therefore 0%; the result provides prioritization and consistency checks only. All 200 clips and the 40 flagged query items remain human-review eligible.

Limitations:

1. Audible class identity and incidental-sound presence were not independently established by a pretrained model.
2. No LLM semantic review was configured.
3. Proposed query corrections are machine assessments and require two independent human judgments plus adjudication.
4. The benchmark is not frozen and the test holdout has not been evaluated by a model.

## Generated artifacts

All full-run artifacts are under `datasets/metadata/phase2c_full/`:

- `validation_summary.json`
- `ai_clip_validation.jsonl`
- `ai_event_validation.jsonl`
- `ai_query_validation.jsonl`
- `ai_qrel_validation.jsonl`
- `query_correction_proposals.jsonl`
- `final_human_review_queue.jsonl`
- `machine_review_triage.jsonl`
- `retrieval_qrels_dev_calibration_safe.jsonl`
- `retrieval_qrels_test_holdout.jsonl`
- `phase2c_ai_validation.sqlite3`

The original 20-clip POC artifacts and original generated query/qrel files were preserved.

Validation commands:

```powershell
python scripts\phase2c_validate.py --clips 200
python -m pytest -q tests
```

Final state: automated validation is complete, human review is pending, and no further Phase 2C scaling or Phase 3 work should begin without approval.

