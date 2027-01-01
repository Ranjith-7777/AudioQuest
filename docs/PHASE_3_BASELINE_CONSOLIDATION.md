# AudioQuest Phase 3 Baseline Consolidation

These are development-only results on the same 100 clips, 300 queries, and
30,000 provisional query × candidate qrel pairs. They are not final research
results and did not access calibration, validation, or test data.

| Baseline | Phase | Recall@10 | MRR | nDCG@10 | Notes |
|---|---:|---:|---:|---:|---|
| CLAP whole clip | 3A | 0.727 | 0.481 | 0.365 | Frozen LAION-CLAP |
| CLAP window max | 3A | 0.657 | 0.456 | 0.332 | 5 s window, 2.5 s hop |
| AST tags + BM25 | 3B | 0.583 | 0.356 | 0.258 | AudioSet tag descriptions |
| AST tags + MiniLM dense | 3B | 0.673 | 0.450 | 0.310 | 384-dimensional text embeddings |
| Four-way RRF, k=60, budget 50 | 3C | 0.733 | 0.463 | 0.373 | Predefined fusion baseline |
| CLAP whole + MiniLM dense | 3C | **0.763** | **0.491** | 0.369 | Best development-only diagnostic; not selected |
| CLAP whole + window + BM25 | 3C | 0.733 | 0.461 | **0.377** | Highest development-only nDCG@10 |

Phase 3C did not promote a final fusion setting. Candidate budget and RRF-k
sensitivity were reported descriptively, with calibration remaining the proper
selection gate.
