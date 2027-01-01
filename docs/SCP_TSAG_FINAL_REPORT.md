# SC-P-TSAG Final Foundation Report

## Status

The SC-P-TSAG foundation through Phase 5D is implemented and validated on development data only. The final benchmark remains provisional because human verification and detector calibration are incomplete. SES, held-out evaluation and benchmark freezing are explicitly out of scope.

## Integrated architecture

The completed path is:

`TCSP text -> typed logical form -> acoustic event graph -> calibrated/abstaining worlds -> shared-variable existential solver`

TCSP supplies typed variables, canonical operators and explicit distinctness. Acoustic graphs supply event instances but retain uncalibrated frame_mn10 uncertainty. Phase 5B defines the strict temporal semantics and coherent presence-state interface. Phase 5C performs exact domain construction, safe propagation, backtracking and exhaustive verification. Phase 5D evaluates the interfaces separately rather than collapsing semantic controls into retrieval claims.

## Final development findings

- 30,000 query-clip pairs were evaluated.
- Reference-form/oracle-graph control: 2,212 positive pairs.
- Predicted TCSP/oracle graph: F1 0.894 on 29,600 decided pairs, with 400 ambiguity abstentions.
- Predicted TCSP/frame_mn10 point graph: 99.57% abstention; no probability estimate was reported.
- Structured solver and exhaustive enumeration agreed on every evaluated pair.
- Independent and class-level baselines introduced 220 oracle false positives.
- Removing temporal constraints introduced 939 false positives.
- Removing distinctness produced 252 false positives.
- Synthetic calibrated worlds matched exhaustive SC-P-TSAG execution at M=128, 512 and 1024.

These findings characterize implementation correctness and failure modes. They are not claims of retrieval superiority, final benchmark accuracy or calibrated detector quality.

## Calibration gate

Before probabilistic production execution, the project needs adjudicated, source-group-isolated calibration data; proposal-to-event matches; no-proposal negatives; class-wise existence calibration; paired temporal residuals; D01 coherent presence calibration; D05 ontology and threshold approval; reliability/Brier/coverage reports; and versioned provenance hashes. Until then, detector confidence is not probability and missed detection is not absence.

## Reproducible commands

```powershell
python scripts/phase5d_integrated_evaluation.py
python -m pytest -q
```

The implementation stops here. No SES code, held-out data access or benchmark freeze was performed.
