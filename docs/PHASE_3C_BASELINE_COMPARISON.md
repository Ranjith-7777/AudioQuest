# Phase 3C Consolidated Baseline Comparison

Development-only results (`k=60`, candidate budget 50 per view). Metrics use
100 development clips, 300 development queries, and provisional qrels.

| Combination | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| CLAP whole | 0.360 | 0.680 | 0.727 | 0.481 | 0.366 | 0.365 |
| CLAP window | 0.367 | 0.553 | 0.657 | 0.456 | 0.310 | 0.332 |
| AST BM25 | 0.257 | 0.420 | 0.583 | 0.355 | 0.233 | 0.258 |
| AST MiniLM dense | 0.333 | 0.543 | 0.673 | 0.450 | 0.303 | 0.310 |
| CLAP whole + CLAP window | 0.380 | 0.637 | 0.720 | 0.489 | 0.355 | 0.363 |
| CLAP whole + AST BM25 | 0.350 | 0.590 | 0.733 | 0.466 | 0.341 | 0.375 |
| CLAP whole + AST dense | 0.377 | 0.657 | 0.763 | 0.491 | 0.341 | 0.369 |
| CLAP window + AST BM25 | 0.337 | 0.557 | 0.650 | 0.439 | 0.328 | 0.344 |
| CLAP window + AST dense | 0.347 | 0.590 | 0.730 | 0.457 | 0.340 | 0.346 |
| AST BM25 + AST dense | 0.323 | 0.513 | 0.610 | 0.433 | 0.301 | 0.322 |
| CLAP whole + window + AST BM25 | 0.360 | 0.573 | 0.733 | 0.461 | 0.337 | 0.377 |
| CLAP whole + window + AST dense | 0.340 | 0.637 | 0.740 | 0.468 | 0.336 | 0.370 |
| CLAP whole + AST BM25 + dense | 0.387 | 0.560 | 0.713 | 0.486 | 0.346 | 0.377 |
| CLAP window + AST BM25 + dense | 0.363 | 0.550 | 0.673 | 0.464 | 0.326 | 0.353 |
| CLAP whole + window + AST BM25 + dense | 0.360 | 0.570 | 0.733 | 0.463 | 0.350 | 0.373 |

See [PHASE_3C_REPORT.md](PHASE_3C_REPORT.md) for category results, ranking
agreement, sensitivity diagnostics, runtime, and limitations.
