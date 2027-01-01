# AudioQuest Phase 3A — CLAP Baseline Audio Retrieval

Status: `DEVELOPMENT_ONLY_BASELINE_COMPLETE`

This report records the approved Phase 3A development-only sequencing amendment. It does not overwrite `docs/RRD.pdf`, freeze the benchmark, begin Phase 3B, or claim final research results. Human verification remains pending and all qrels used here are provisional.

## Scope and leakage controls

The run used only:

- 100 development audio clips;
- 300 development natural-language queries; and
- the 30,000 development query × development candidate provisional-qrel pairs.

The model input records were stripped to audio paths, IDs, split labels and query text. Gold event annotations, generation recipes, logical forms, calibration data, validation data and test data were not model inputs. No model training, calibration, TCSP, SC-P-TSAG or SES was performed.

## Hardware and runtime

| Resource | Observed value |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 Laptop GPU |
| VRAM | 8,188 MiB total; approximately 2,019 MiB occupied at inspection |
| NVIDIA driver / CUDA capability | Driver 592.00; CUDA 13.1 reported by `nvidia-smi` |
| System RAM | 15.63 GiB total; approximately 2.67 GiB available at inspection |
| D: free space | 93,077,401,600 bytes (about 86.7 GiB) |
| Installed PyTorch | `2.13.0+cpu` |
| Effective device | CPU; `torch.cuda.is_available()` was false |

The GPU was not used because the installed PyTorch build has no CUDA runtime. The run used small CPU batches and completed without changing the local PyTorch installation.

## Model configuration and provenance

Selected checkpoint: [`laion/clap-htsat-unfused`](https://huggingface.co/laion/clap-htsat-unfused)

- Model family: LAION-CLAP with HTSAT audio encoder, matching the frozen LAION-CLAP HTSAT direction in RRD R02.
- Provenance: [Hugging Face model card](https://huggingface.co/laion/clap-htsat-unfused), [LAION-CLAP repository](https://github.com/LAION-AI/CLAP), [CLAP paper](https://arxiv.org/abs/2211.06687).
- Model-card license: Apache-2.0.
- Requested revision: `main`.
- Executed snapshot: `8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8`
- Local checkpoint: `pytorch_model.bin`, 614,525,833 bytes.
- Checkpoint hash manifest: `2447c9309e926509d50ee68dcfa13fef874489fd4cfde7328206677ee3ac87eb`.
- Parameters: 153,492,890.
- Embedding dimension: 512.
- Model sampling rate: 48 kHz; local 16 kHz WAVs were deterministically resampled for model input.

Weights are cached only under ignored `tmp/hf_cache/`. No checkpoint or embedding is committed to GitHub.

## Retrieval implementation

Text and audio embeddings were projected into the CLAP 512-dimensional space and L2-normalized. Ranking uses cosine similarity with deterministic audio-ID tie-breaking.

Two frozen-encoder baselines were evaluated:

1. `whole_clip`: one embedding for each ten-second clip.
2. `window_max`: three 5-second windows per clip with 2.5-second hop; the candidate score is the maximum window/query cosine similarity.

The window policy is a registered Phase 3A baseline choice, not an RRD amendment. Embeddings are cached with the model snapshot, checkpoint hash, input manifest hash, sampling rate and window configuration. A second execution confirmed a cache hit and zero repeated embedding extraction time.

## Development results

Metrics are binary-qrel, development-only measurements and are not final benchmark results.

| Baseline | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 | Mean query latency |
|---|---:|---:|---:|---:|---:|---:|
| Whole clip | 0.360 | 0.680 | 0.727 | 0.481 | 0.365 | 0.053 ms |
| Window max | 0.367 | 0.553 | 0.657 | 0.456 | 0.332 | 0.051 ms |

Whole-clip retrieval was stronger at Recall@5, Recall@10, MRR and nDCG@10. Window max slightly improved Recall@1 but reduced mid-rank retrieval on this pilot. Embedding extraction took 137.7 seconds on CPU; ranking latency excludes model embedding extraction.

## Category analysis

Development query counts were: order 60, overlap 63, duration 60, negation 54 and mixed/binding 63.

### Whole-clip baseline

| Category | MRR | Recall@1 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| Order | 0.373 | 0.233 | 0.667 | 0.294 |
| Overlap | 0.355 | 0.222 | 0.619 | 0.259 |
| Duration | 0.288 | 0.150 | 0.583 | 0.219 |
| Negation | 0.479 | 0.333 | 0.759 | 0.380 |
| Mixed/binding | 0.894 | 0.841 | 1.000 | 0.665 |

The mixed/binding scores are not evidence that CLAP has learned variable binding; they reflect this pilot’s acoustic/source regularities and provisional qrels. Duration, overlap and order are the weakest categories, consistent with whole-clip similarity not explicitly modeling strict temporal or duration relations.

The window baseline had MRR 0.301/0.307/0.248/0.521/0.894 for order/overlap/duration/negation/mixed respectively. Its Recall@10 was 0.500/0.556/0.500/0.722/1.000 in the same order.

## Failure examples

The run saved development-only examples under the ignored `tmp/phase3a_clap/` directory. Representative whole-clip failures include:

- Duration: “Find a clip in which blender lasts longer than cat.” The first relevant candidate was rank 12; top results were dominated by unrelated order and negation clips.
- Overlap: “Find audio where running water and speech happen together.” The first relevant candidate was rank 14.
- Order: “Find a recording where blender is before cat.” The first relevant candidate was rank 15.
- Negation/counterfactual: “Find a recording where frying is present, and speech is present.” No relevant candidate appeared in the top 10 for this development query.

No mixed/binding query failed the whole-clip Recall@10 check in this development subset, which is a pilot observation rather than a generalization claim.

## Reproducibility commands

From the project directory, with local Phase 2 data available:

```powershell
python -m pip install -r requirements.txt
python -m pytest -q tests
python scripts\phase3a_clap_baseline.py `
  --model-id laion/clap-htsat-unfused `
  --revision main `
  --output-root tmp\phase3a_clap `
  --hf-cache tmp\hf_cache `
  --batch-size 2
```

The command downloads the approved checkpoint into the ignored local cache on first execution, writes embeddings/rankings/metrics under ignored `tmp/phase3a_clap/`, and reuses the cache on matching reruns.

## Limitations and next gate

This is a frozen CLAP retrieval baseline, not a semantic reasoning system. It does not implement temporal logic, binding-aware evidence, acoustic event proposals, calibration or learned ranking. The metrics use provisional development qrels while human verification is pending. No calibration, validation or test result was produced, and the benchmark remains unfrozen.

Phase 3A stops here. Approval and completed human verification are required before any broader split evaluation, calibration, model comparison or Phase 3B work.
