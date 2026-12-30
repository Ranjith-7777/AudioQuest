# AudioQuest Phase 2C — AI-Assisted Validation POC

Status: `POC_COMPLETE_PENDING_HUMAN_REVIEW`

This report covers the required 20-clip development-split proof of concept. It does not freeze the benchmark, create human judgments, scale validation, begin Phase 3, or train a model.

## Normative scope and safeguards

The validator was reconciled against the complete `docs/RRD.pdf` (RRD v1.0) and the approved D01–D06 decisions. No conflicting evaluation policy was introduced. D01 and D02 remain deferred; D03 and D04 are honored; D05 and D06 are honored within the current pilot scope.

Machine records are stored separately from the human-review SQLite database. The validator never writes human judgments, changes generated audio or annotations, treats a detector failure as absence, or marks an item human-verified. Every selected clip remains human-review eligible.

## Proof-of-concept scope

The run selected the lexicographically first 20 `development` audio IDs, before any test-set information was used for model development. It checked:

- 20/20 clips and 40 event instances against the original composition recipes.
- All 600 query logical forms, including paraphrase and counterfactual families.
- 12,000 provisional qrel pairs: 600 queries × 20 selected clips.
- 4,000 counterfactual qrel evaluations, of which 140 were positive. Counterfactuals were evaluated with the RRD reference semantics; they were not assumed negative.
- 12,660 machine prechecks in total: clips, events, queries and selected qrels.

## Results

| Area | Result |
|---|---:|
| Recipe / waveform clip coverage | 20/20 (100%) |
| Event recipe coverage | 40/40 |
| Invalid recipe or timestamp checks | 0 |
| Logical-form failures | 0/600 |
| Provisional qrel mismatches | 0/12,000 |
| Counterfactual qrels evaluated | 4,000 |
| Counterfactual positive qrels | 140 |
| AI schema errors | 0 |
| Pretrained-model inference coverage | 0% |
| LLM semantic-review coverage | 0% |
| Human judgments created | 0 |
| Benchmark frozen | No |

The deterministic recipe checks verified audio existence, SHA-256 agreement, 16 kHz sampling, 160,000 samples, finite waveform values, source-group membership, source interval geometry and nonzero rendered energy. Source interval comparisons use an explicit 0.01-second tolerance for resampling and WAV-frame rounding; this tolerance does not alter the RRD temporal operators.

The validator found 40 `text_missing_class_mention` flags in paraphrase-family query text. These are surface-text consistency flags, not logical-form failures. Their query IDs are recorded as priority items in `validation_summary.json` and shown in the dashboard for human inspection.

## Model and LLM dependency audit

No substantial model download was performed. The local-only audit considered:

- [PANNs inference](https://pypi.org/project/panns-inference/) / PANNs frame-wise SED as an AudioSet-trained candidate. The package and a suitable local checkpoint were unavailable.
- [MIT AST AudioSet checkpoint](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593?library=transformers) as a clip/event class-suggestion candidate. `transformers` is installed, but the checkpoint was not locally cached.

Both providers therefore report `not_run_no_local_approved_checkpoint`. No model score is used as evidence of absence or as a final class label. An approved future model run must record model version, checkpoint checksum, class mapping, calibration policy and split scope before use.

No LLM endpoint was configured. Query validation in this POC is deterministic and schema-based only.

## Dashboard integration

The existing Streamlit application has an `AI validation` role that displays coverage, confidence, flags, model availability, priority queries and the human-review policy. Initial reviewer mode explicitly hides machine recommendations so two independent judgments remain blinded; recommendations are available only in the separate AI/audit view after submissions. The application does not pre-submit forms, overwrite human judgments or expose one reviewer’s private judgments to another.

Machine artifacts are written under `datasets/metadata/phase2c_poc/`:

- `validation_summary.json`
- `selected_clip_manifest.json`
- `ai_clip_validation.jsonl`
- `ai_event_validation.jsonl`
- `ai_query_validation.jsonl`
- `ai_qrel_validation.jsonl`
- `phase2c_ai_validation.sqlite3`

## Workload and limitations

The POC provides triage and deterministic prechecks, not a guaranteed reduction in approved human review. It removed 0 human-review items and reports 0% guaranteed reduction. It can prioritize the 40 query-text flags, but all 20 clips remain eligible for review because no approved pretrained inference was run and audible class identity was not established by the recipe checker.

Remaining limitations are:

1. No local PANNs or AST checkpoint was available, so audible event identity and incidental sounds were not independently verified by a pretrained model.
2. No LLM semantic review was available.
3. Human listening, timestamp review, incidental-sound review, query ambiguity review and adjudication are still required under `HUMAN_REVIEW_RUBRIC.md`.
4. This run covers only 20 development clips. No calibration, validation or test audio was used for AI model development, and no scaling was performed.

## Verification commands

From the project directory:

```powershell
python scripts\phase2c_validate.py --clips 20
python -m pytest -q tests
python -m streamlit run streamlit_app.py
```

The next action is human review of the prioritized artifacts. Phase 2C must not be scaled and the benchmark must not be frozen until the approved human-review and adjudication gates are complete.

