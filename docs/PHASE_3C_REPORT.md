# AudioQuest Phase 3C — Hybrid Retrieval and Reciprocal Rank Fusion

Status: `DEVELOPMENT_ONLY_HYBRID_RRF_COMPLETE_PENDING_HUMAN_REVIEW`

Phase 3C was executed under the approved development-only exception. It
reused the cached Phase 3A/3B embeddings, AST descriptions, and rankings. No
model inference was rerun, no non-development data was accessed, and no
benchmark or hyperparameter was frozen.

## Scope and RRD compliance

The run uses only:

- 100 development clips;
- 300 development queries;
- 30,000 development query × candidate qrel pairs for evaluation.

Calibration, validation, and test records were not used as model or retrieval
inputs. Event annotations, logical forms, and generation recipes were not used
in scoring. Qrels were used only after retrieval to calculate reference
metrics.

The implementation follows RRD R06/R11/R12: exact ranked-list fusion, explicit
candidate depth, deterministic tie-breaking, missing-result handling, ranking
agreement diagnostics, category breakdowns, and registered raw outputs. RRF
does not implement RRD temporal, duration, negation, or shared-event-binding
semantics; those remain future reasoning components.

## Reused retrieval views

| View | Source cache | Re-inference |
|---|---|---:|
| CLAP whole clip | `tmp/phase3a_clap/whole_audio_embeddings.npy` | No |
| CLAP window max | `tmp/phase3a_clap/window_audio_embeddings.npy` | No |
| AST-description BM25 | `tmp/phase3b_audio_text/audio_text_cache.jsonl` | No |
| AST-description MiniLM dense | `tmp/phase3b_audio_text/description_embeddings.npy` | No |

The script reconstructed full 100-item rankings from the cached arrays/tag
text so the registered RRD candidate budgets 20, 50, and 100 could be tested.
The reconstructed top 10 for every view/query matched the previously written
Phase 3A/3B ranking files. Cache audit time was 0.150 seconds; model inference
reruns: **0**.

## RRF policy

The predefined baseline is:

```text
RRF(q, a) = sum over views containing a of 1 / (60 + rank_view(q, a))
```

Ranks start at 1. The primary candidate budget is 50 per view and the primary
RRF constant is `k=60`, matching the registered RRD baseline. Additional
budgets 20 and 100 and constants 30 and 100 are reported only as
development-only sensitivity experiments; no setting is selected as a final
hyperparameter from these results.

- Missing list entries contribute zero.
- The fused candidate set is the union of the returned entries.
- Source ranking ties use descending source score, then ascending `audio_id`.
- Fused ties use descending RRF score, then ascending `audio_id`.
- The complete 100-candidate corpus is retained for evaluation; candidates
  absent from a depth-limited union receive no RRF contribution.

## Consolidated baseline comparison

Primary rows use `k=60` and budget 50 per view. All results use the same
development candidates and provisional qrels.

| Combination | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| CLAP whole | 0.360 | 0.680 | 0.727 | 0.481 | 0.366 | 0.365 |
| CLAP window | 0.367 | 0.553 | 0.657 | 0.456 | 0.310 | 0.332 |
| AST BM25 | 0.257 | 0.420 | 0.583 | 0.355 | 0.233 | 0.258 |
| AST MiniLM dense | 0.333 | 0.543 | 0.673 | 0.450 | 0.303 | 0.310 |
| CLAP whole + CLAP window | 0.380 | 0.637 | 0.720 | 0.489 | 0.355 | 0.363 |
| CLAP whole + AST BM25 | 0.350 | 0.590 | 0.733 | 0.466 | 0.341 | 0.375 |
| CLAP whole + AST dense | 0.377 | 0.657 | **0.763** | **0.491** | 0.341 | 0.369 |
| CLAP window + AST BM25 | 0.337 | 0.557 | 0.650 | 0.439 | 0.328 | 0.344 |
| CLAP window + AST dense | 0.347 | 0.590 | 0.730 | 0.457 | 0.340 | 0.346 |
| AST BM25 + AST dense | 0.323 | 0.513 | 0.610 | 0.433 | 0.301 | 0.322 |
| CLAP whole + window + AST BM25 | 0.360 | 0.573 | 0.733 | 0.461 | 0.337 | **0.377** |
| CLAP whole + window + AST dense | 0.340 | 0.637 | 0.740 | 0.468 | 0.336 | 0.370 |
| CLAP whole + AST BM25 + dense | **0.387** | 0.560 | 0.713 | 0.486 | 0.346 | **0.377** |
| CLAP window + AST BM25 + dense | 0.363 | 0.550 | 0.673 | 0.464 | 0.326 | 0.353 |
| CLAP whole + window + AST BM25 + dense | 0.360 | 0.570 | 0.733 | 0.463 | 0.350 | 0.373 |

The four-way fusion does not dominate every two- or three-way combination.
The whole-CLAP + dense pair has the best Recall@10 and MRR in this diagnostic
run. The whole-CLAP + BM25 + dense triple has the best Recall@1. The
whole-CLAP + window + BM25 triple has the highest nDCG@10, marginally above
the whole-CLAP + BM25 + dense triple. These are descriptive development
results, not model-selection claims.

## Four-way category analysis

The primary four-way row is `CLAP whole + CLAP window + AST BM25 + AST dense`.
The final column compares its nDCG@10 with the best individual cached view in
that category.

| Category | Queries | Recall@10 | MRR | Four-way nDCG@10 | Delta vs best individual |
|---|---:|---:|---:|---:|---:|
| Duration | 60 | 0.683 | 0.259 | 0.232 | +0.013 |
| Mixed binding | 63 | 1.000 | 0.921 | 0.796 | +0.051 |
| Negation | 54 | 0.704 | 0.450 | 0.347 | −0.033 |
| Order | 60 | 0.667 | 0.366 | 0.255 | −0.039 |
| Overlap | 63 | 0.603 | 0.303 | 0.221 | −0.039 |

Fusion helps duration and mixed-binding ranking relative to the best single
view, but regresses nDCG@10 for negation, order, and overlap. This is
consistent with RRF combining scores that still lack strict interval and
absence semantics; adding views cannot recover information absent from every
view.

## Ranking agreement and complementarity

Agreement was measured over all 300 full rankings. `Top10 Jaccard` measures
overlap of the top-10 sets; `Spearman` correlates full rank positions;
`union Recall@10` measures whether either view retrieves a relevant candidate
in its top 10.

| Pair | Top10 Jaccard | Full-rank Spearman | Union Recall@10 | Complement gain |
|---|---:|---:|---:|---:|
| CLAP whole / CLAP window | 0.520 | 0.864 | 0.727 | 0.000 |
| CLAP whole / AST BM25 | 0.186 | 0.279 | 0.777 | +0.050 |
| CLAP whole / AST dense | 0.238 | 0.513 | 0.793 | +0.067 |
| CLAP window / AST BM25 | 0.218 | 0.282 | 0.750 | +0.093 |
| CLAP window / AST dense | 0.269 | 0.500 | 0.770 | +0.097 |
| AST BM25 / AST dense | 0.370 | 0.485 | 0.673 | 0.000 |

The two CLAP views are highly aligned and provide no top-10 union gain over
whole-clip CLAP in this sample. The largest complementarity is between CLAP
window and dense tag retrieval, although RRF still does not turn this into
consistent improvements across all reasoning categories.

## Parameter sensitivity

These runs are labeled sensitivity diagnostics, not tuning. The four-way
fusion is held fixed while changing one registered parameter.

| Experiment | Budget | k | Recall@10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Four-way budget | 20 | 60 | 0.757 | 0.462 | 0.362 |
| Four-way budget | 50 | 60 | 0.733 | 0.463 | 0.373 |
| Four-way budget | 100 | 60 | 0.763 | 0.467 | 0.380 |
| Four-way k sensitivity | 50 | 30 | 0.763 | 0.471 | 0.380 |
| Four-way k sensitivity | 50 | 60 | 0.733 | 0.463 | 0.373 |
| Four-way k sensitivity | 50 | 100 | 0.723 | 0.461 | 0.372 |

The results are sensitive to candidate depth and k, which is why no final
value is selected from development-only evidence. The approved RRF k=60,
budget-50 row remains the registered baseline.

## Runtime and reproducibility

No model inference ran in Phase 3C. Measured work on cached files:

| Stage | Time |
|---|---:|
| Reconstruct and audit four source rankings | 0.150 s |
| Four-way RRF score construction, 300 queries, budget 50 | 0.00673 s |
| Four-way rank sorting, 300 queries | 0.00507 s total; 0.0169 ms mean/query |
| Four-way fusion end-to-end fusion loop | 0.0224 ms mean/query |

The reproducible command is:

```powershell
python scripts\phase3c_hybrid_rrf.py
python -m pytest -q
```

The script refuses to proceed if required caches are missing, dimensions do
not equal 100 × 300, a non-development record appears, or a reconstructed
top-10 differs from the previous cached ranking.

Machine-readable outputs are in the ignored directory
`tmp/phase3c_rrf/`:

- `phase3c_summary.json`
- `fusion_results.json`
- `parameter_sensitivity.json`
- `ranking_agreement.json`
- `source_cache_audit.json`
- `rankings_clap_whole_clap_window_bm25_dense_b50_k60.jsonl`
- `failure_examples_four_way_b50_k60.jsonl`

## Tests and limitations

The full automated suite passes: **24 passed**. New numerical tests cover
one-based ranks, exact k=60 scores, missing-result zero contribution, and
determinism.

Limitations:

1. RRF is a candidate-ranking baseline, not a temporal or compositional
   reasoner.
2. All metrics use provisional development qrels.
3. Development results do not select final candidate budgets, fusion constants,
   or ranking policies; calibration remains the appropriate selection gate.
4. Human verification is pending, and the benchmark is not frozen.

Phase 3C stops here. TCSP, SC-P-TSAG, SES, model training, and test evaluation
were not started.
