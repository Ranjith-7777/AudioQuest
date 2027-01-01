# Phase 5C — SC-P-TSAG Shared-Variable Constraint Solver

Status: development-only solver implementation complete; calibration is unavailable, the benchmark is not frozen, SES and Phase 5D have not started.

## RRD integration

The complete RRD v1.0 was read before implementation. Phase 5C integrates the Phase 4C typed logical-form interface and the Phase 5B RRD-v1.0-R07 world semantics. The solver uses typed event-instance domains, explicit `distinct_from` constraints, strict BEFORE/AFTER/OVERLAP/LONGER predicates, complementary PRESENT/ABSENT class state and one existential assignment satisfying the full conjunction.

All predicates in a sampled world use the same event instances. A shared variable is never independently resampled for separate constraints. The solver returns every valid witness assignment, not an arbitrary witness.

## Implementation

The implementation is in `scripts/phase5c_scp_tsag_solver.py` with a versioned result contract in `schemas/audioquest_scp_tsag_solver_v1.schema.json`.

The structured solver performs:

1. typed class-filtered candidate-domain construction;
2. safe arc-consistency pruning for relation and distinctness constraints;
3. smallest-domain/constraint-degree variable ordering;
4. deterministic backtracking with partial-constraint checks;
5. complete witness enumeration for existential satisfiability.

Exhaustive Cartesian enumeration remains a correctness reference. A no-structured-pruning backtracker, independent per-constraint matcher and class-level matcher are implemented as comparison baselines. Unknown class presence returns `UNKNOWN_PRESENCE`, not `UNSAT`; an uncalibrated detector miss is never treated as absence.

## Development-only evaluation

Evaluation used 100 development clips and 300 development query texts. The parser returned 296 supported logical forms and preserved four ambiguous queries. Reference logical forms were not inference inputs. Oracle graphs were built only after parsing and prediction for semantic diagnostics; they are not detector or retrieval results.

| method | truth agreement with exhaustive | false positives | false negatives | mean runtime (s) |
|---|---:|---:|---:|---:|
| structured pruning | 100.0% | 0 | 0 | 0.000689 |
| no structured pruning | 100.0% | 0 | 0 | 0.000381 |
| independent constraints | 98.3% | 5 | 0 | 0.000167 |
| class-level matching | 98.3% | 5 | 0 | 0.000174 |

The structured solver agreed with exhaustive enumeration on all 296 oracle cases: 179 satisfiable and 117 unsatisfiable. The independent and class-level baselines falsely accepted five cases by combining different event-instance witnesses or ignoring distinctness. The small development workload means structured pruning’s runtime is not a production performance claim; its correctness is the primary result.

The synthetic diagnostics in `examples/phase5c_solver_examples.json` independently cover:

- one shared dog that cannot satisfy two relations through different dog instances;
- distinct same-class variables that cannot reuse one event;
- multiple valid witnesses, all of which are returned.

All structured results matched exhaustive enumeration, and the multiple-witness case returned both valid assignments.

## Predicted frame_mn10 diagnostics

The primary detector remains the cached frame_mn10 graph at the existing provisional development setting. Its scores, identity mapping and boundaries are uncalibrated. Therefore the solver performs point-graph diagnostics only and does not produce a probabilistic joint relevance estimate. Across 296 supported query forms, 2 point-graph matches were found and 294 were `UNKNOWN_PRESENCE`; none of these results is an end-to-end retrieval metric.

AST and zero-shot CLAP outputs remain preserved diagnostic baselines. No detector threshold was changed or frozen.

## Monte Carlo convergence and reproducibility

The solver was evaluated on the paired-boundary synthetic distribution from Phase 5B. Shared-world sampling and solver execution were deterministic under seed `20260211`:

| worlds M | J | Monte Carlo standard error |
|---:|---:|---:|
| 128 | 0.711 | 0.0401 |
| 512 | 0.744 | 0.0193 |
| 1024 | 0.742 | 0.0137 |

Repeating the 512-world run with the same seed reproduced the estimate. These are synthetic diagnostics, not detector calibration or benchmark relevance probabilities.

## Future D01/D05 calibration protocol

Production probabilistic execution requires a source-group-isolated calibration split, separate from development and test. Each calibration clip must receive two independent human reviews plus adjudication covering audible identity, onset, offset, incidental events and clip-level presence/absence. Calibration records must retain reviewer IDs, adjudication status, source groups, model/configuration hashes and review provenance.

For event existence, match proposals to adjudicated events and fit class-wise `p = sigmoid(a_c * u + b_c)` on held-out matched proposals, pooling sparse classes only through approved change control. Include no-proposal negative cases; detector misses alone are not negatives. Report Brier score, reliability curves, calibration error and class-stratified coverage.

For temporal boundaries, estimate paired onset/offset residual distributions from matched calibration events. Sample residual pairs jointly, reject invalid `0 <= start < end <= T` intervals, report rejection rates, and version the residual distribution IDs. Independent onset and offset resampling is not allowed.

For D01 presence coherence, calibrate the class state as the OR of sampled proposal existence plus a residual missed-event flag conditional on no sampled proposal. PRESENT and ABSENT must be complements in every sampled world. A residual flag may support presence state but must not invent an event interval. If this calibration is infeasible, probabilistic execution must remain abstaining.

For D05, calibrate ambiguous identity distributions and proposal matching thresholds against adjudicated labels. Do not freeze the ontology, thresholds or checkpoint revision until the calibration review explicitly approves them.

## Tests and reproducibility

Run:

```powershell
python scripts/phase5c_scp_tsag_solver.py
python -m pytest -q tests/test_phase5c_scp_tsag_solver.py
python -m pytest -q
```

The complete suite passed with 80 tests. Local solver outputs, datasets, model weights and experiment caches remain ignored by Git. Safe implementation files, schemas, synthetic examples, tests and reports were committed and pushed.

## Stop condition

Phase 5C is complete. No SES, benchmark freezing, held-out access or Phase 5D work was performed.
