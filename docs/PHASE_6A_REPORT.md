# Phase 6A — SES Mathematical Evidence Scoring

Status: development-only SES foundation complete; benchmark not frozen; Phase 6B not started.

## RRD compliance

The complete RRD v1.0 was read before implementation. The implementation preserves the prescribed Semantic Evidence Signature:

`SES(Q,a) = [E, R, B, J, C, U]`

- `E`: event presence and clip-level absence evidence;
- `R`: marginal and contextual constraint probabilities plus constraint gaps;
- `B`: binding-relaxation evidence and gap;
- `J`: joint query satisfaction probability and Monte Carlo error;
- `C`: recording-level counterfactual states, with assignment-level evidence marked non-exclusive;
- `U`: uncertainty, sampling, calibration and provenance limitations.

The retrieval integration interface preserves the RRD formulation:

`R_rank = alpha * S(full_query,a) + (1-alpha) * J`

where `S` is the normalized retrieval score. `alpha` is a required development-only input; no final value is selected. SES does not alter the Phase 3 candidate set.

## Calibrated and abstaining paths

`scripts/phase6a_ses.py` accepts explicit sampled worlds with known event identity, existence, boundaries and complementary class presence. It validates probabilities, rejects contradictory world evidence and computes all SES fields deterministically from shared worlds.

For frame_mn10 predicted point graphs, calibrated existence and boundary distributions are unavailable. The SES adapter therefore emits `ABSTAINED` records with null `J`, `R`, `B` and probability-bearing fields. It never converts raw detector scores into probabilities and never treats a missed proposal as ABSENT. The existing 100 development graphs × 300 development queries produce 30,000 explicit fallback records.

Unsupported, ambiguous and contradictory queries are preserved as non-executable records. A query containing both PRESENT and ABSENT for the same class returns `AMBIGUOUS`. Missing candidate scores or unavailable SES evidence return an abstaining retrieval result with `combined_score=null`.

## Synthetic numerical diagnostics

The independently authored fixture is in `examples/phase6a_ses_examples.json`; it is synthetic and not human-verified benchmark data.

Observed results:

- joint satisfaction `J = 0.25`;
- Monte Carlo standard error `0.216506` for four explicit worlds;
- BEFORE marginal probability `0.25`;
- BEFORE context probability `0.75`;
- BEFORE contextual probability `0.333333`;
- BEFORE constraint gap `0.50`;
- ABSENT(Speech) constraint gap `0.0`;
- contradictory PRESENT/ABSENT query status: `AMBIGUOUS`;
- boundary normalization maps cosine `-1` to `0` and cosine `1` to `1`.

The retrieval interface example gives `0.4*0.8 + 0.6*0.25 = 0.47`, explicitly labelled illustrative and not a selected hyperparameter. The same interface abstains when `J` is unavailable.

## Mathematical safeguards and tests

Implemented and tested:

- probability and normalized cosine range checks;
- reproducible SES serialization and scoring;
- complementary PRESENT/ABSENT states;
- monotonic constraint gaps `J(Q without j) - J(Q)` under shared worlds;
- nonnegative binding gaps `J(relaxed) - J(original)`;
- contradictory evidence rejection;
- missing/abstaining candidate behavior;
- schema validation for SES records;
- no oracle substitution into predicted acoustic scoring.

## Calibration and limitations

Production SES requires the D01/D05 gates to be completed first: source-group-isolated human-adjudicated calibration data, proposal matching, no-proposal negatives, class-wise existence calibration, paired onset/offset residuals, coherent class-presence residual modeling, D05 ontology/threshold approval, reliability/Brier/coverage reports and versioned calibration identifiers.

No final scoring hyperparameters, alpha, detector threshold or calibration model were selected. Synthetic scores do not establish detector calibration or retrieval improvement. Human review remains pending and the benchmark remains provisional.

## Reproducibility

```powershell
python scripts/phase6a_ses.py
python -m pytest -q tests/test_phase6a_ses.py
python -m pytest -q
```

The complete test suite passed with 89 tests. Safe SES code, schema, numerical fixtures, tests and documentation are committed; datasets, weights and experiment outputs remain ignored. Phase 6A is complete and Phase 6B has not begun.
