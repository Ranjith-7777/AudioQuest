# AudioQuest Phase 4C Report — TCSP Variable Binding and Logical-Form Compilation

Status: `DEVELOPMENT_ONLY_TCSP_BINDING_COMPILATION_COMPLETE`

Date: 2027-01-01

## Scope and RRD reconciliation

RRD v1.0 was read completely: `docs/RRD.pdf` contains 25 pages. Phase 4C follows R01, R04, R05, R07 and the interface contract in RRD v1.0:

- event-instance variables are typed by ontology class;
- separate positive mentions are distinct by default;
- explicit same-event references may reuse a variable;
- conjunction constraints use one consistent variable assignment;
- `AFTER` is stored as reversed canonical `BEFORE`;
- strict relation predicates and explicit distinctness are retained for the future SC-P-TSAG interface;
- unresolved references, unsupported structures and contradictory constraints are non-executable statuses;
- logical-form equivalence ignores variable names and conjunction order;
- no event absent from query text is inferred to satisfy a provisional form.

No conflict with the approved Phase 4C scope was found. SC-P-TSAG, SES and Phase 4D were not started.

## Implementation

The compiler is implemented in [`scripts/phase4c_tcsp.py`](../scripts/phase4c_tcsp.py) and emits [`schemas/audioquest_tcsp_compilation_v1.schema.json`](../schemas/audioquest_tcsp_compilation_v1.schema.json).

The output contains:

- typed variables with mention IDs, spans and symmetric `distinct_from` lists;
- conservative shared-variable resolution for explicit `same dog`/`that dog` references;
- explicit distinct handling for `another`, `different`, `second`, `separate` and `two` markers;
- unresolved reference records for pronoun-only or event-only anaphora;
- canonical `audioquest.logical_form.v1` output for supported queries;
- an auditable `candidate_logical_form` for ambiguous/unsupported queries, while executable `logical_form` is `null`;
- contradiction detection for presence/absence conflicts, strict temporal cycles, strict duration self-relations and same-pair BEFORE/OVERLAP conflicts;
- provenance identifying the future `parse_query(text)->logical_form/status` interface.

`PRESENT` and `ABSENT` are treated as RRD clip-level class-state predicates. Equivalence comparison ignores unreferenced legacy variables attached to those predicates because they do not affect the executable graph. This is a semantic comparison normalization, not a modification of provisional ground truth.

Historical note: the original Phase 4C run used permissive bare-class coreference. The Phase 4D RRD audit identified that behavior as inconsistent with default distinctness. The current compiler defaults to strict distinctness; `legacy_bare_coreference` is retained only to reproduce the historical Phase 4C result.

The naive baseline binds every surface mention of the same canonical class to one variable, regardless of explicit distinct markers.

## Development evaluation

Evaluation ran on exactly 300 development queries. The compiler received only query text and Phase 4B text-derived constraints. Provisional logical forms were loaded after compilation for evaluation only. Calibration, validation and test records were not accessed, and no ground-truth record was changed.

### Aggregate metrics

| Method | Canonical LF exact match | Binding accuracy | Coreference accuracy | Distinctness P/R/F1 | Constraint F1 |
|---|---:|---:|---:|---:|---:|
| Phase 4C text-only binder/compiler | 0.893 | 0.893 | 0.000 | 1.000 / 0.838 / 0.912 | 0.974 |
| Naive class-level binding baseline | 0.893 | 0.893 | 0.000 | 1.000 / 0.838 / 0.912 | 0.974 |

Coreference accuracy is the class-multiplicity agreement over the 11 development cases whose provisional forms contain repeated class variables. All 11 are binding-relaxation counterfactuals whose query text is identical to the original/shared-binding query; the text-only compiler cannot infer the hidden split. The development corpus contains no independently annotated explicit anaphoric reference family, so the regression suite is the primary direct test of `same` resolution.

The identical baseline result is itself a finding: the development records do not expose an explicit surface distinction for the binding-relaxation counterfactuals. The independently authored `another dog` regression demonstrates that the structured compiler preserves two Dog variables while the naive baseline overmerges them.

### Category breakdown

| Reasoning category | Queries | LF exact | Binding accuracy | Constraint F1 |
|---|---:|---:|---:|---:|
| Duration | 60 | 1.000 | 1.000 | 1.000 |
| Mixed binding | 63 | 0.492 | 0.492 | 0.909 |
| Negation | 54 | 1.000 | 1.000 | 1.000 |
| Order | 60 | 1.000 | 1.000 | 1.000 |
| Overlap | 63 | 1.000 | 1.000 | 1.000 |

Compiler statuses were 296 `SUPPORTED`, 4 `AMBIGUOUS` and 0 `UNSUPPORTED`. The four ambiguous records remain the Phase 4A contradictory speech presence/absence cases.

## Benchmark-quality findings

### Missing-Cat paraphrases

There are 21 mixed-binding paraphrase records with the surface text `What recording has alarm bell ringing followed by dog?` while the provisional form also requires `Cat` and a second relation. The compiler finds no Cat mention and does not fabricate one. All 21 findings have:

- `valid_implicit_reference: false`;
- `proposed_correction: null`;
- `provisional_logical_form_preserved: true`.

They are exported to the ignored local artifact `tmp/phase4c_tcsp/flawed_paraphrase_findings.json` for later human review.

### Text-identical binding-relaxation counterfactuals

Eleven mixed-binding counterfactuals reuse the exact surface query of their shared-binding originals but split the Dog variable in the provisional form. A text-only parser cannot recover that hidden edit without using the reference form as an inference input, which is prohibited. These cases lower exact binding metrics and are reported rather than silently corrected.

## Independently authored regression coverage

[`tests/test_phase4c_tcsp.py`](../tests/test_phase4c_tcsp.py) covers:

- same-event coreference sharing one typed variable;
- repeated same-class events separated by `another`;
- naive class-level overbinding;
- unresolved pronoun references;
- contradictory temporal cycles;
- clip-level presence without an unnecessary event variable;
- logical-form equivalence modulo variable renaming and conjunction order;
- schema validation and JSON round-trip serialization.

## Validation and reproducibility

Run the development-only compiler with:

```powershell
python scripts/phase4c_tcsp.py
```

Run Phase 4C regressions with:

```powershell
python -m pytest -q tests/test_phase4c_tcsp.py
```

The complete repository suite passed:

```text
48 passed in 3.83s
```

The earlier Phase 4B report’s `39 passed` value was the pre-regression count. It was reconciled to the latest Phase 4B-era count of `40 passed`; the current Phase 4C suite contains 48 tests after adding eight Phase 4C tests.

## Restrictions and hand-off

This is a diagnostic, development-only compiler foundation. The benchmark is not frozen. No held-out data, audio evidence, generation recipes, model training, SC-P-TSAG, SES or Phase 4D implementation was used. Phase 4C stops after compilation and validation and leaves inference execution for a later approved phase.
