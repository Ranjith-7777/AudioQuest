# Phase 6B — Full AudioQuest Retrieval Integration

Status: development-only integration complete; calibration and human review are pending. The benchmark is not frozen, no final ranking hyperparameter was selected, and Phase 6C has not started.

## Scope and RRD compliance

The implementation was checked against the complete local RRD v1.0 at [docs/RRD.pdf](RRD.pdf) (SHA-256: `99f6afde8ec5116703237f3f68d35b4e9b2cb4b8eb9c67d9ee9ea1fccbd53abc`). It uses only the development split:

- 100 development clips;
- 300 development queries;
- the four cached Phase 3 views: CLAP whole-clip, CLAP window, AST-description BM25 and AST-description MiniLM dense;
- Phase 3C's approved primary per-view candidate depth of 50 and RRF `k=60`.

The integration did not read calibration, validation or test records. It did not use reference annotations or reference logical forms as retrieval or parser inputs. Reference qrels were not needed for this integration measurement and no new retrieval metric is claimed here.

## Implemented interfaces

`scripts/phase6b_integration.py` provides the versioned `audioquest.search.v1` search record and `search_audio(...)` interface. The path is:

```text
cached Phase 3 embeddings/rankings
    -> Phase 3C deterministic RRF candidate union
    -> Phase 4C TCSP parse_query
    -> predicted frame_mn10 point graph
    -> SC-P-TSAG structured point-graph diagnostic
    -> Phase 6A SES abstention or explicit calibrated fixture
    -> explainable result record
```

The schema is [audioquest_search_v1.schema.json](../schemas/audioquest_search_v1.schema.json). Each result preserves:

- cached RRF score and baseline rank;
- parser status and canonical logical form when executable;
- predicted event IDs, classes, timestamps, raw scores and uncertainty fields;
- SC-P-TSAG status, witness assignments and constraint-level diagnostic evidence;
- counterfactual status;
- SES status, calibration status and limitations;
- `combined_score: null` whenever comparable calibrated `J` is unavailable.

The point-graph solver is deliberately labelled `uncalibrated_point_diagnostic`. `SAT` or `UNSAT` in this diagnostic is not converted into calibrated relevance, and a detector miss is never treated as an ABSENT state.

## Ranking policy

The normative integration formula is preserved:

```text
R_rank = alpha * S(full_query,a) + (1-alpha) * J
```

No production alpha was selected. The real development run passes no alpha and uses the similarity-only fallback. If any candidate lacks a comparable calibrated SES joint probability, the complete candidate list remains in the deterministic RRF order; it is not legal to compare a calibrated combined score to an incompatible fallback score. The fallback sets every result's `combined_score` to `null`.

Tie-breaking is deterministic:

1. RRF score descending;
2. audio ID ascending;
3. if a fully calibrated synthetic list is explicitly enabled, combined score descending and audio ID ascending.

Missing entries in a view contribute zero RRF, and the candidate set is the union of entries returned within the per-view budget. This matches the Phase 3C cache policy. No extra candidate budget or final alpha was selected.

## Development run results

Command:

```powershell
python scripts\phase6b_integration.py
```

Observed local results:

| Measure | Result |
|---|---:|
| Queries processed | 300 |
| Development clips | 100 |
| Candidate budget per view | 50 |
| RRF k | 60 |
| Cached views | 4 |
| Candidate result records | 23,865 |
| Mean candidate count/query | 79.55 |
| Parser SUPPORTED | 296 |
| Parser AMBIGUOUS | 4 |
| Real calibrated SES executions | 0 |
| Real SES fallback queries | 300 / 300 (100%) |
| Real execution coverage | 0 / 23,865 (0%) |
| Baseline ordering consistency | 300 / 300 (100%) |
| Mean query latency | 33.785 ms |
| Median query latency | 32.1768 ms |
| Maximum query latency | 171.0074 ms |
| Total integration runtime | 12.2861 s |
| Model inference rerun | No |

The four ambiguous records are the two repeated benchmark families containing contradictory `PRESENT(Speech)` and `ABSENT(Speech)` state requests. They remain marked ambiguous and are not forced into positive or negative ranking evidence.

The point-graph diagnostic statuses across result candidates were:

| Status | Count |
|---|---:|
| `UNKNOWN_PRESENCE` | 23,395 |
| `SAT` | 83 |
| `UNSAT` | 41 |
| Parser `not_executed` | 346 |

These are diagnostic statuses only. They do not create calibrated probabilities, freeze absence, or replace human verification.

## Synthetic integration control

`tmp/phase6b_integration/synthetic_reranking_fixture.json` is ignored and synthetic only. With an explicitly supplied illustrative `alpha=0.4`, a baseline candidate order `[synthetic-a, synthetic-b]` changed to `[synthetic-b, synthetic-a]` because the second candidate had higher synthetic `J`. The resulting combined scores were `0.42` and `0.89`. This verifies that valid calibrated evidence can change the order through the RRD formula; it is not a benchmark result and does not select alpha.

## Tests and safeguards

Added [test_phase6b_integration.py](../tests/test_phase6b_integration.py), covering:

- null combined scores and exact baseline preservation under abstention;
- refusal to mix calibrated and abstaining candidates;
- synthetic calibrated re-ranking;
- no default alpha selection;
- search schema validation;
- rejection of reference annotations/logical forms marked as production inputs.

The complete suite passed:

```text
95 passed in 6.44s
```

## Artifacts and reproducibility

Shareable implementation artifacts are:

- [phase6b_integration.py](../scripts/phase6b_integration.py);
- [audioquest_search_v1.schema.json](../schemas/audioquest_search_v1.schema.json);
- [test_phase6b_integration.py](../tests/test_phase6b_integration.py);
- this report.

The detailed 23,865-record search trace and cache audit are written locally under `tmp/phase6b_integration/` and remain excluded from Git with the existing experiment-output policy. No audio, model weights, embeddings, qrels, sensitive review records or held-out data were added to the repository.

## Limitations and next gate

The real integration cannot produce SES `J` until D01/D05 calibration is approved and source-group-isolated human-adjudicated data support coherent existence, identity and boundary distributions. Human verification remains pending. The benchmark remains provisional and unfrozen. Phase 6C must not begin until the next approved phase gate.
