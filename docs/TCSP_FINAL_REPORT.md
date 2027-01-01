# AudioQuest TCSP Final Report — Phases 4A–4D

Status: `TCSP_DEVELOPMENT_EVALUATION_COMPLETE_NOT_FROZEN`

## Executive summary

The AudioQuest TCSP text-processing stack now has a tested progression from ontology-aware entity extraction through linguistic constraint extraction, conservative typed-variable binding and RRD audit evaluation. The implementation is development-only. It has not been connected to SC-P-TSAG or SES, and the benchmark has not been frozen.

The most important result is a specification-quality correction: repeated bare event classes are distinct by default under RRD v1.0. The previous permissive behavior is retained only as a named legacy mode for historical comparison. This makes the parser honest about what the query text establishes and exposes the 11 text-identical binding counterfactuals instead of learning their hidden reference assignment.

## Implementation surface

- [`scripts/phase4a_tcsp.py`](../scripts/phase4a_tcsp.py): ontology-aware entity extraction and normalization.
- [`scripts/phase4b_tcsp.py`](../scripts/phase4b_tcsp.py): six-operator constraint extraction, direction normalization and unsupported/ambiguous detection.
- [`scripts/phase4c_tcsp.py`](../scripts/phase4c_tcsp.py): typed event variables, coreference, default distinctness, canonical compilation and `parse_query`.
- [`scripts/phase4d_tcsp.py`](../scripts/phase4d_tcsp.py): preserved-development comparison, synthetic challenge suite, ablations and audit summary.
- [`schemas/audioquest_tcsp_compilation_v1.schema.json`](../schemas/audioquest_tcsp_compilation_v1.schema.json): versioned compilation schema.
- [`tests/test_phase4a_tcsp.py`](../tests/test_phase4a_tcsp.py), [`tests/test_phase4b_tcsp.py`](../tests/test_phase4b_tcsp.py), [`tests/test_phase4c_tcsp.py`](../tests/test_phase4c_tcsp.py) and [`tests/test_phase4d_tcsp.py`](../tests/test_phase4d_tcsp.py): regression, schema, interface and RRD-audit tests.

## RRD conformance decisions

The RRD was read completely before evaluation. The implementation preserves:

1. ontology classes and source spans;
2. `PRESENT`, `ABSENT`, `BEFORE`, `AFTER`, `OVERLAP` and `LONGER` operators;
3. canonical `AFTER` to reversed `BEFORE` storage;
4. strict temporal relation orientation;
5. typed event-instance variables;
6. separate positive mentions by default;
7. supported explicit coreference only;
8. explicit distinctness metadata;
9. one conjunction-level assignment;
10. non-executable statuses for unresolved, ambiguous or unsupported structures;
11. logical-form equivalence modulo variable renaming and conjunction order;
12. no inference of events absent from query text.

## Preserved development result and RRD correction

The original Phase 4C historical result on 300 development queries remains recorded: canonical LF exact match 0.893, binding accuracy 0.893, coreference accuracy 0.000 over 11 repeated-class cases, distinctness F1 0.912 and constraint F1 0.974.

With the normative strict default-distinctness correction, the same 300 queries produce canonical LF exact match 0.790, binding accuracy 0.790, coreference accuracy 0.262 over 42 repeated-class cases, distinctness F1 0.828 and constraint F1 0.974. The four original ambiguous presence/absence records remain ambiguous. The mixed-binding category falls to 0.000 LF exact match because the hidden shared/split assignment cannot be recovered from the affected text; the other four categories remain at 1.000 LF exact match.

This difference is a benchmark-quality finding, not a hidden relabelling or a reason to replace provisional ground truth.

## Robustness challenge results

The independent diagnostic suite contains 100 machine-authored synthetic queries. It covers repeated events (20), explicit coreference (15), paraphrases (15), temporal direction (15), negation scope (15), conjunctions (10) and ambiguity (10). Reference forms were serialized before prediction. None of these cases is human-verified.

| Method | Candidate LF eq. | Executable LF acc. | Binding acc. | Coreference acc. | Distinctness F1 | Constraint F1 | Ambiguity F1 | Unsupported F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Complete strict TCSP | 0.872 | 0.889 | 0.872 | 0.667 | 0.938 | 0.994 | 0.800 | 1.000 |
| Lexical extraction | 0.564 | 0.567 | 0.649 | 0.667 | 0.889 | 0.870 | 0.500 | 0.205 |
| Naive class-level binding | 0.766 | 0.778 | 0.766 | 0.000 | 0.876 | 0.994 | 0.400 | 1.000 |

Candidate equivalence includes non-executable cases where a candidate form is retained for audit. Executable accuracy excludes ambiguous and unsupported references by denominator; therefore it must not be read as a frozen benchmark score.

## Ablation findings

| Ablation | Candidate LF eq. | Executable LF acc. | Constraint F1 | Distinctness F1 | Status accuracy |
|---|---:|---:|---:|---:|---:|
| No ontology normalization | 0.521 | 0.444 | 0.842 | 0.735 | 0.660 |
| No paraphrase handling | 0.564 | 0.567 | 0.870 | 0.889 | 0.670 |
| No structured variable binding | 0.766 | 0.778 | 0.994 | 0.876 | 0.880 |

Removing ontology normalization causes the largest overall degradation. Removing structured binding reproduces the naive baseline and loses explicit repeated-event identity. The paraphrase ablation uses literal cues and therefore exposes the dependence on normalized event vocabulary.

## Benchmark-quality findings

- 21 mixed-binding paraphrases require a Cat event absent from their surface text. The parser correctly refuses to fabricate it.
- 11 binding counterfactuals are text-identical to their originals and require hidden variable reassignment. They cannot be solved from text alone without leaking reference annotations.
- Bare repeated classes are no longer silently treated as shared identity.
- Ambiguous and unsupported cases retain candidate forms for audit but expose no executable logical form.

## Interface and test result

The final `parse_query(text)` interface returns a versioned compilation envelope suitable for a future SC-P-TSAG boundary and explicitly reports non-executable status. Schema validation and JSON round-trip coverage are present.

The complete suite passed:

```text
53 passed in 3.77s
```

Reproduce the audit with:

```powershell
python scripts/phase4d_tcsp.py
python -m pytest -q
```

## Final status and restrictions

TCSP evaluation is complete for this development-only phase. Human verification is pending, the benchmark is provisional and not frozen, and no held-out split was accessed. No training, model evaluation, SC-P-TSAG, SES or Phase 5 work was performed. The next phase requires explicit approval and must preserve the unresolved benchmark-quality findings rather than silently repairing them.
