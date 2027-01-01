# AudioQuest Phase 4B Report — TCSP Linguistic Constraint Extraction

Status: `DEVELOPMENT_ONLY_TCSP_CONSTRAINT_EXTRACTION_COMPLETE`

Date: 2027-01-01

## Scope and RRD reconciliation

RRD v1.0 was read completely: `docs/RRD.pdf` contains 25 pages. Phase 4B follows R04 and the related R01/R05 requirements:

- deterministic ontology plus grammar extraction;
- supported conjunctions of `PRESENT`, clip-wide `ABSENT`, `BEFORE`, `AFTER`, `OVERLAP` and `LONGER`;
- typed event variables, explicit default distinctness and source spans;
- canonical `AFTER(x,y) -> BEFORE(y,x)` storage;
- explicit ambiguity and unsupported-query states;
- no silent handling of disjunction, unsupported concepts or negated relations;
- unresolved binding/coreference retained for Phase 4C rather than guessed;
- logical-form equivalence evaluated modulo variable names and conjunction order;
- development-only evaluation with provisional logical forms used as labels after inference, never as parser input.

No conflict with the approved Phase 4B scope was found. Phase 4C, SC-P-TSAG and SES were not started.

## Implementation

The deterministic extractor is implemented in [`scripts/phase4b_tcsp.py`](../scripts/phase4b_tcsp.py) and emits the versioned schema [`schemas/audioquest_tcsp_constraints_v1.schema.json`](../schemas/audioquest_tcsp_constraints_v1.schema.json).

Each constraint preserves:

- surface and canonical operators;
- left/right relation arguments or unary event arguments;
- directionality and canonical directionality;
- cue and full constraint source spans;
- negation flag and clip-wide negation scope;
- mention IDs, canonical event classes and mention-local variable references.

The parser recognizes literal and paraphrastic cues such as `before`, `prior to`, `precedes`, `followed by`, `after`, `follows`, `overlaps`, `happen together`, `lasts longer than`, `outlasts` and equivalent presence/absence wording. It extracts multiple constraints from conjunctions without branching on individual benchmark query IDs.

Full binding is intentionally deferred. Positive surface mentions receive distinct typed variables by default; explicit or unresolved coreference is preserved in `variable_binding.unresolved_variable_references` for Phase 4C.

The comparison baseline is a literal lexical extractor supporting only canonical surface cues. It does not use normalized paraphrase rules.

## Development evaluation

The evaluation ran on exactly 300 development queries. Calibration, validation and test records were not accessed. Query text and the approved ontology were the only parser inputs. Provisional logical forms were loaded after inference solely for evaluation; no ground truth was modified.

### Aggregate metrics

| Method | Operator P | Operator R | Operator F1 | Constraint P | Constraint R | Constraint F1 | Argument accuracy | Direction accuracy | Exact constraint-set accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 4B deterministic extractor | 1.000 | 0.950 | 0.974 | 1.000 | 0.950 | 0.974 | 0.932 | 0.932 | 0.930 |
| Literal lexical baseline | 1.000 | 0.801 | 0.889 | 1.000 | 0.801 | 0.889 | 0.731 | 0.731 | 0.793 |

Operator-level results for the deterministic extractor were perfect for `PRESENT`, `ABSENT`, `AFTER`, `OVERLAP` and `LONGER`. `BEFORE` had precision 1.000, recall 0.874 and F1 0.933. The lower `BEFORE` recall is attributable to the documented mixed-binding records whose provisional forms require an event not present in the query surface.

### Category breakdown

| Reasoning category | Queries | Constraint P/R/F1 | Argument accuracy | Direction accuracy | Exact set accuracy |
|---|---:|---:|---:|---:|---:|
| Duration | 60 | 1.000 / 1.000 / 1.000 | 1.000 | 1.000 | 1.000 |
| Mixed binding | 63 | 1.000 / 0.833 / 0.909 | 0.833 | 0.833 | 0.667 |
| Negation | 54 | 1.000 / 1.000 / 1.000 | n/a | 1.000 | 1.000 |
| Order | 60 | 1.000 / 1.000 / 1.000 | 1.000 | 1.000 | 1.000 |
| Overlap | 63 | 1.000 / 1.000 / 1.000 | 1.000 | 1.000 | 1.000 |

Status counts for the deterministic extractor were 296 `SUPPORTED`, 4 `AMBIGUOUS` and 0 `UNSUPPORTED`. The lexical baseline marked 238 records supported and 62 unsupported because it does not normalize the paraphrase cues.

## Phase 4A ambiguity audit

The four Phase 4A ambiguous records were investigated and remain unchanged:

- `aqsem-family-0036:original` and `aqsem-family-0096:original`: `speech is present` and `no speech is present`;
- `aqsem-family-0036:paraphrase` and `aqsem-family-0096:paraphrase`: `speech occurring without any speech`.

Under the RRD, `PRESENT(Speech)` and clip-wide `ABSENT(Speech)` refer to the same class-presence state and are contradictory. The extractor reports `same_class_present_and_absent_in_one_query` as `AMBIGUOUS`; it does not rewrite or repair the provisional logical form.

## Failure audit

The development corpus contains 21 mixed-binding paraphrase records with the surface text `What recording has alarm bell ringing followed by dog?` while the provisional logical form also requires `Cat` and a second relation. Because `Cat` is not present in the text, the extractor correctly does not fabricate it. These records account for the mixed-binding recall and exact-set loss. They are retained as audit failures in the local Phase 4B prediction output.

Independently authored regression tests also cover:

- reversed ordering and AFTER canonicalization;
- positive-overlap paraphrases;
- duration inversion using `outlasts`;
- clip-wide negation scope;
- multi-constraint conjunctions;
- unsupported negated relations and disjunctions;
- unresolved event references for Phase 4C;
- contradictory presence/absence;
- schema validation and lexical-baseline behavior.

## Validation and reproducibility

Run the development-only extraction with:

```powershell
python scripts/phase4b_tcsp.py
```

Run the Phase 4B tests with:

```powershell
python -m pytest -q tests/test_phase4b_tcsp.py
```

The initial Phase 4B implementation run reported 39 tests before the independently authored ambiguous-temporal regression was added. The authoritative latest Phase 4B-era complete-suite result is:

```text
40 passed in 3.99s
```

Local generated prediction and summary files are written under ignored `tmp/phase4b_tcsp/`. They are not repository artifacts and do not contain held-out data.

## Restrictions and hand-off

This report records diagnostic development results only. The benchmark is not frozen. At the Phase 4B hand-off, no audio, acoustic graphs, reference recipes, calibration/validation/test data, model training, SC-P-TSAG, SES or Phase 4C binding had been used. Phase 4C is now a separate follow-on implementation and does not alter this report's development-only results.
