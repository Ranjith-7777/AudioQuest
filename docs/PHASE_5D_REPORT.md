# Phase 5D — Integrated SC-P-TSAG Reasoning Evaluation

Status: development-only integration complete; benchmark not frozen; SES and later phases not started.

## Scope and controls

The complete RRD v1.0 was read and reconciled with TCSP, Phase 5A acoustic graphs, Phase 5B probabilistic semantics and the Phase 5C exact shared-variable solver. Evaluation used only the 100 development clips and 300 development queries, expanded to all 30,000 query-clip pairs. Calibration, validation, test data and qrels were not accessed.

The four configurations are intentionally separate:

1. reference logical forms + oracle acoustic graphs: semantic correctness control;
2. predicted TCSP logical forms + oracle graphs: linguistic parsing isolation;
3. predicted TCSP logical forms + predicted frame_mn10 point graphs: uncalibrated end-to-end diagnostic;
4. synthetic calibrated distributions + SC-P-TSAG: probabilistic reasoning correctness.

Configuration 1 is a control, not evidence of retrieval superiority. Oracle results are never presented as end-to-end performance.

## Pair-level metrics

Metrics are reported on decided pairs only for precision/recall/F1. Abstained positives and negatives remain separate, and abstentions are not silently counted as false negatives.

| configuration | TP | FP | TN | FN | coverage | abstention | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| reference LF + oracle graph | 2,212 | 0 | 27,788 | 0 | 100.0% | 0.0% | 1.000 | 1.000 | 1.000 |
| predicted TCSP + oracle graph | 1,992 | 252 | 27,136 | 220 | 98.7% | 1.3% | 0.888 | 0.901 | 0.894 |
| predicted TCSP + predicted point graph | 50 | 37 | 37 | 4 | 0.43% | 99.57% | 0.575 | 0.926 | 0.709 |

The configuration 3 F1 is only for 128 decided pairs and must not be interpreted as a benchmark result. It is dominated by 29,472 `UNKNOWN_PRESENCE` pairs and 400 TCSP ambiguity abstentions.

## Category analysis

The following table reports F1 on decided pairs and execution coverage for the two non-control configurations:

| category | predicted TCSP + oracle F1 / coverage | predicted TCSP + predicted graph F1 / coverage |
|---|---:|---:|
| duration | 1.000 / 100.0% | 0.000 / 0.4% |
| mixed binding | 0.761 / 100.0% | 0.000 / 0.0% |
| negation | 1.000 / 92.6% | 0.862 / 1.4% |
| order | 1.000 / 100.0% | 0.000 / 0.2% |
| overlap | 1.000 / 100.0% | 0.000 / 0.3% |

The 400 TCSP abstentions occur in four ambiguous query forms, all in the negation category. Mixed-binding parsing is the main linguistic source of decided errors against oracle graphs. Predicted acoustic graphs cause widespread unknown-presence abstention rather than silent negative decisions.

## Solver and pruning comparison

On predicted TCSP forms with oracle graphs, structured pruning and no-pruning backtracking both matched exhaustive enumeration on all 30,000 pairs. Structured pruning also matched exhaustive enumeration on predicted point graphs. Independent and class-level matching produced 220 oracle false positives by allowing different event instances to satisfy separate constraints or by ignoring binding/distinctness.

| solver | agreement with exhaustive | oracle false positives vs exhaustive | F1 vs control |
|---|---:|---:|---:|
| structured pruning | 100.0% | 0 | 0.894 |
| no structured pruning | 100.0% | 0 | 0.894 |
| exhaustive | 100.0% | 0 | 0.894 |
| independent constraints | 99.26% | 220 | 0.946 |
| class-level matching | 99.26% | 220 | 0.946 |

The higher baseline F1 is misleading: its extra positives are known shared-binding false positives. Exact truth agreement and witness validity are the relevant solver criteria here.

## Ablations

All ablations use predicted TCSP forms with oracle graphs and retain the same control labels.

| ablation | F1 | FP | FN | interpretation |
|---|---:|---:|---:|---|
| remove distinctness | 0.946 | 252 | 0 | same-class or distinct-instance constraints are lost |
| relax shared-variable binding | 0.894 | 252 | 220 | separate aliases can manufacture alternative witnesses |
| remove temporal constraints | 0.789 | 939 | 160 | presence-only matching creates many false positives |
| remove arc-consistency pruning | 0.894 | 252 | 220 | semantics remain exact; pruning affects search cost, not truth |

The ablations are diagnostics, not tuned alternatives. Safe pruning preserved exhaustive semantics in this development evaluation.

## Error attribution

- TCSP: 472 decided query-clip pairs differed from the reference-form control; 400 pairs abstained because four query forms were ambiguous.
- Acoustic grounding: 29,472 predicted-graph pairs had unknown presence, plus the 400 TCSP ambiguity pairs. Only 41 decided pairs changed relative to the predicted-TCSP/oracle-graph configuration.
- Reasoning: structured pruning had zero mismatches against exhaustive enumeration.

These counts identify component behavior on development pairs; they do not establish retrieval superiority.

## Synthetic calibrated configuration

The synthetic calibrated fixture uses explicit existence probabilities and paired onset/offset residuals. SC-P-TSAG matched exhaustive world-by-world truth at all tested sample counts:

| worlds M | J | Monte Carlo standard error | solver/reference mismatches |
|---:|---:|---:|---:|
| 128 | 0.711 | 0.0401 | 0 |
| 512 | 0.744 | 0.0193 | 0 |
| 1024 | 0.742 | 0.0137 | 0 |

These are synthetic reasoning checks only. They do not calibrate frame_mn10 or validate benchmark relevance.

## D01/D05 calibration readiness checklist

The system is not ready for production probabilistic execution. The following are still required:

- source-group-isolated calibration clips;
- two independent human reviews and adjudication per calibration clip;
- event identity, onset, offset, incidental-event and presence/absence judgments;
- class-wise existence calibration including no-proposal cases;
- paired onset/offset residual distributions with invalid-draw rejection statistics;
- coherent D01 class-presence state with a calibrated missed-event residual model;
- D05 ontology/matching/threshold approval;
- Brier score, reliability, interval coverage and class-stratified calibration reports;
- versioned calibration identifier, model hash and configuration hash.

Until these gates are satisfied, frame_mn10 scores remain uncalibrated, unknown presence remains explicit, and thresholds remain unfrozen.

## Reproducibility and stop condition

Run:

```powershell
python scripts/phase5d_integrated_evaluation.py
python -m pytest -q tests/test_phase5d_integrated_evaluation.py
python -m pytest -q
```

The complete suite passed with 84 tests. Local datasets, audio, model weights and generated outputs remain ignored. Phase 5D is complete; SES implementation, held-out evaluation and benchmark freezing were not performed.
