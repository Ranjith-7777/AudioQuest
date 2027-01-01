# AudioQuest Phase 4D Report — TCSP Robustness Evaluation and Benchmark Quality Audit

Status: `DEVELOPMENT_ONLY_TCSP_ROBUSTNESS_AUDIT_COMPLETE`

## Scope and controls

Phase 4A–4C was reviewed against the complete normative RRD v1.0. The RRD PDF contains 25 pages and was read in full. This phase evaluated only the 300-query development split and a separate 100-query diagnostic suite. Calibration, validation and test data were not read, and no audio, generation recipe, qrel or provisional reference form was used as a parser input.

The existing Phase 4C results remain preserved in [`docs/PHASE_4C_REPORT.md`](PHASE_4C_REPORT.md). This report adds the RRD correction and a separate robustness audit; it does not rewrite the original development annotations.

## RRD correction: default distinctness

The Phase 4C compiler had a permissive behavior that merged repeated bare mentions of the same class. RRD default distinctness requires separate positive event mentions to remain distinct unless the query supplies an explicit supported coreference cue. The default `coreference` mode now follows that rule:

- bare repeated classes remain separate event-instance variables;
- `same`, `that` and `this` class references can share a variable when the textual cue is supported;
- explicit distinct markers remain distinct;
- unresolved event-only references remain non-executable;
- `legacy_bare_coreference` is retained only to reproduce the historical Phase 4C result;
- `class_baseline` remains the intentionally naive comparison baseline.

This is an implementation correction, not a modification to provisional ground truth.

### Preserved 300-query development comparison

| Method | Canonical LF exact match | Binding accuracy | Coreference accuracy | Distinctness P/R/F1 | Constraint F1 | Statuses |
|---|---:|---:|---:|---:|---:|---|
| Historical Phase 4C `legacy_bare_coreference` | 0.893 | 0.893 | 0.000 | 1.000 / 0.838 / 0.912 | 0.974 | 296 supported, 4 ambiguous |
| Phase 4D strict RRD binder | 0.790 | 0.790 | 0.262 | 0.772 / 0.893 / 0.828 | 0.974 | 296 supported, 4 ambiguous |
| Naive class-level baseline | 0.893 | 0.893 | 0.000 | 1.000 / 0.838 / 0.912 | 0.974 | 296 supported, 4 ambiguous |

The strict correction exposes the mixed-binding weakness rather than hiding it: mixed-binding LF exact match is 0.000 under strict default-distinctness, while duration, negation, order and overlap remain 1.000. Text-level constraint extraction is unchanged.

## Known benchmark-quality findings

### 21 missing-event paraphrases

The 21 previously reported mixed-binding records contain the surface query `What recording has alarm bell ringing followed by dog?`, while the provisional form also requires a `Cat` event and a second relation. The parser does not invent the missing Cat mention. Each record remains a finding with the original query and provisional form preserved; no correction was applied and no implicit reference was assumed.

### 11 text-identical binding counterfactuals

Eleven binding-relaxation counterfactuals reuse exactly the same query text as their shared-binding originals while changing the hidden variable assignment in the provisional form. A text-only parser cannot recover that assignment without using the reference form as an inference input. The cases are retained in the development sensitivity analysis and are not silently relabelled.

### Audit conclusion

Repeated bare-class handling is now RRD-compliant by default. The historical permissive mode is available solely for comparison and is explicitly named, so a future experiment cannot accidentally report it as the normative compiler.

## Synthetic diagnostic challenge suite

The separate suite contains 100 machine-authored synthetic diagnostics. It is independent of the 300-query benchmark records, is not a human-verified benchmark, and must not be described as human-validated. Reference logical forms were constructed and serialized before any parser predictions were run.

| Diagnostic family | Count |
|---|---:|
| Repeated events | 20 |
| Explicit coreference | 15 |
| Paraphrases | 15 |
| Temporal direction | 15 |
| Negation scope | 15 |
| Conjunctions | 10 |
| Ambiguity | 10 |
| **Total** | **100** |

Every record carries `authorship: machine_authored_synthetic_diagnostic` and `human_verified: false`. The generated local suite, predictions and ablation outputs are written under ignored `tmp/phase4d_tcsp/` and are reproducible from [`scripts/phase4d_tcsp.py`](../scripts/phase4d_tcsp.py).

## Diagnostic results

Candidate-form equivalence is evaluated on the 94 cases with a reference logical form. Executable-form accuracy is evaluated on the 90 supported reference cases. These are deliberately separate: an ambiguous or unsupported query can retain an auditable candidate form but must expose `logical_form: null` as a non-executable result.

| Method | Candidate LF eq. | Executable LF acc. | Binding acc. | Coreference acc. | Distinctness F1 | Constraint F1 | Ambiguity F1 | Unsupported F1 | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Complete strict TCSP | 0.872 | 0.889 | 0.872 | 0.667 | 0.938 | 0.994 | 0.800 | 1.000 | 0.175 |
| Lexical extraction baseline | 0.564 | 0.567 | 0.649 | 0.667 | 0.889 | 0.870 | 0.500 | 0.205 | 0.181 |
| Naive class-level binding | 0.766 | 0.778 | 0.766 | 0.000 | 0.876 | 0.994 | 0.400 | 1.000 | 0.170 |
| Ablation: no ontology normalization | 0.521 | 0.444 | 0.574 | 0.448 | 0.735 | 0.842 | 0.471 | 0.242 | 0.118 |
| Ablation: no paraphrase handling | 0.564 | 0.567 | 0.649 | 0.667 | 0.889 | 0.870 | 0.500 | 0.205 | 0.181 |
| Ablation: no structured binding | 0.766 | 0.778 | 0.766 | 0.000 | 0.876 | 0.994 | 0.400 | 1.000 | 0.170 |

Status detection for the complete compiler was 0.980 overall: 92 supported, 4 unsupported and 4 ambiguous. Ambiguity detection had precision 1.000, recall 0.667 and F1 0.800; unsupported detection was 1.000/1.000/1.000. The remaining ambiguity misses are reported in the local prediction artifact for review rather than suppressed.

### Complete compiler by diagnostic family

| Family | Candidate LF eq. | Executable LF acc. | Status accuracy |
|---|---:|---:|---:|
| Repeated events | 0.500 | 0.500 | 1.000 |
| Explicit coreference | 1.000 | 1.000 | 1.000 |
| Paraphrases | 1.000 | 1.000 | 1.000 |
| Temporal direction | 1.000 | 1.000 | 1.000 |
| Negation scope | 1.000 | 1.000 | 1.000 |
| Conjunctions | 1.000 | 1.000 | 1.000 |
| Ambiguity | 0.500 | not applicable to all cases | 0.800 |

The repeated-event result is the intended stress point: explicit distinction is preserved, while a surface form that does not state identity cannot be collapsed into a shared witness. The ambiguity-family result reflects executable-vs-candidate separation and the remaining parser ambiguity-detection misses.

## Interface validation

`parse_query(text)` is exposed by [`scripts/phase4c_tcsp.py`](../scripts/phase4c_tcsp.py) and returns the compilation envelope with:

- `status` equal to `SUPPORTED`, `AMBIGUOUS` or `UNSUPPORTED`;
- an executable `logical_form` only for supported input;
- an auditable `candidate_logical_form` for non-executable input;
- typed event variables, spans, distinctness, canonical `AFTER` reversal and provenance;
- schema version `audioquest.logical_form.v1` compatible with the future SC-P-TSAG input boundary.

The interface smoke test covers both a supported query and an ambiguous unresolved reference. SC-P-TSAG and SES were not implemented or executed.

## Validation and reproducibility

Run the full development-only audit:

```powershell
python scripts/phase4d_tcsp.py
```

Run the complete automated suite:

```powershell
python -m pytest -q
```

The final run passed:

```text
53 passed in 3.77s
```

The audit output is intentionally local and ignored. It includes the serialized suite, predictions, baseline predictions, ablation predictions and `phase4d_summary.json`; it contains synthetic diagnostics and aggregated metrics only.

## Limitations and hand-off

- The 100-query suite is machine-authored and has no human verification.
- The 21 missing-event paraphrases and 11 text-identical binding counterfactuals remain unresolved benchmark-quality findings.
- No detector, audio evidence or future model prediction was used to infer text semantics.
- Latencies are local Python text-parser timings, not deployment measurements.
- No held-out data was accessed.
- The benchmark is not frozen; human review remains pending.
- Phase 5, SC-P-TSAG, SES and inference execution were not started.

Phase 4D stops after the TCSP robustness evaluation and quality audit.
