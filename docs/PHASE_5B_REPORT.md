# Phase 5B — SC-P-TSAG Probabilistic Temporal Relation Modelling

Status: implementation and development-only validation complete; calibration is unavailable, the benchmark is not frozen, and Phase 5C has not started.

## RRD reconciliation and scope

The complete 25-page `docs/RRD.pdf` was read before implementation. The Phase 5B implementation follows the normative R07 semantics:

- `BEFORE(x,y)` is `end(x) < start(y)`.
- `AFTER(x,y)` is the reversed strict ordering `end(y) < start(x)`.
- `OVERLAP(x,y)` requires positive intersection: `max(starts) < min(ends)`.
- `LONGER(x,y)` is strict duration comparison: `duration(x) > duration(y)`.
- Touching endpoints satisfy neither strict BEFORE nor OVERLAP; equal durations do not satisfy LONGER.
- PRESENT and ABSENT use one complementary clip-level class-presence state.
- A query is true only when one existential assignment over existing event IDs satisfies every constraint and explicit distinctness.
- All constraints are evaluated in the same sampled world. Shared event variables are not resampled independently per relation.
- Monte Carlo uncertainty is represented as `J = mean(I(Q,H))`, with standard error `sqrt(J(1-J)/M)`.

The implementation is development-only and uses the cached 100 development clips and 300 development queries. Calibration, validation and test records were not read. Query parsing uses text only; reference logical forms and annotations are not inference inputs.

## Source-group clarification

The Phase 5A-R2 connected-component finding applies only to the 100 development clips. Those clips form one transitive source-group component, which is why a conventional five-way clip OOF split was rejected in Phase 5A-R2. The prior Phase 2 aggregate validation report documents that source groups do not cross the development/calibration/validation/test clip splits. No held-out records were opened during Phase 5B, so this phase neither re-audits nor changes the held-out boundary.

## Implementation

The implementation is in `scripts/phase5b_scp_tsag.py` and the versioned result contract is in `schemas/audioquest_scp_tsag_v1.schema.json`.

The probabilistic graph adapter represents each event’s identity, existence and boundary uncertainty separately. It requires calibrated existence probabilities, calibrated identity distributions and paired onset/offset residual distributions for strict probabilistic execution. Paired residuals are sampled as a unit and invalid intervals are rejected; execution fails if the requested number of valid worlds cannot be produced.

The frame_mn10 graphs remain the primary development detector source. Their scores and 40-ms boundaries are uncalibrated, so the adapter records `CALIBRATION_UNAVAILABLE` rather than converting detector confidence into probability. The coherent D01 presence/residual-missed-event model is exposed as a deferred interface. A missing frame_mn10 proposal is never interpreted as ABSENT. AST, short-window AST and zero-shot CLAP remain diagnostic baselines only.

## Development integration results

The integration used 100 frame_mn10 graphs and 300 development query texts. The existing deterministic TCSP parser returned 296 supported query forms and flagged four ambiguous forms; those ambiguity findings were preserved. The primary detector produced 100 calibration-abstention records because no held-out calibration distribution is available.

The separate oracle-graph diagnostic evaluated 296 supported parsed queries with complete class-presence knowledge: 179 were true and 117 false under the exact RRD relation semantics. This is a semantic execution diagnostic, not detector or retrieval performance.

The predicted point-graph diagnostic evaluated the same 296 forms without claiming probabilities. It found 2 true point-graph matches and 48 queries with unknown presence state. This low result is expected from the current detector coverage and is not converted into a calibrated relevance estimate.

## Numerical diagnostics

The independently authored examples are in `examples/phase5b_scp_tsag_examples.json`. They are synthetic diagnostics, not human-reviewed benchmark data.

All strict edge cases passed: endpoint-touching BEFORE and OVERLAP are false, reversed touching AFTER is false, equal-duration LONGER is false, and positive overlap is true.

The shared-world dependence example gives joint probability `1/3`; independently multiplying two marginal probabilities would give `4/9`, which is incorrect because the same event instance is shared. The paired-boundary synthetic sweep produced:

| worlds M | J | Monte Carlo standard error |
|---:|---:|---:|
| 128 | 0.711 | 0.0401 |
| 512 | 0.744 | 0.0193 |
| 1024 | 0.742 | 0.0137 |

These distributions are explicitly synthetic and do not calibrate frame_mn10.

## D01 and D05 decisions

- D01 remains deferred. No coherent missed-event residual model or calibrated clip-level presence state is available. The implementation exposes the interface and abstains when the state is not known.
- D05 remains deferred. No detector threshold, proposal-matching threshold, ontology revision or class calibration is frozen.
- Uncalibrated detector scores are never called probabilities.
- Human review is still pending; qrels and the benchmark remain provisional.

## Tests and reproducibility

Focused tests cover strict temporal boundaries, reversed relations, equal durations, shared-variable dependence, paired residual reproducibility, calibration abstention and complementary presence/absence. Run:

```powershell
python scripts/phase5b_scp_tsag.py
python -m pytest -q tests/test_phase5b_scp_tsag.py
python -m pytest -q
```

The integration outputs under `tmp/phase5b_scp_tsag/` are ignored by Git. No datasets, audio, model weights, local experiment outputs or detailed benchmark labels are committed.

## Stop condition

SC-P-TSAG foundation work is complete for this phase. Because calibration is unavailable and human verification is incomplete, no detector threshold or probability model is frozen. Phase 5C shared-variable constraint solving and SES have not begun.
