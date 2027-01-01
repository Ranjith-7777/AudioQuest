# AudioQuest Phase 3B — Audio-Derived Text Retrieval Baselines

Status: `DEVELOPMENT_ONLY_BASELINES_COMPLETE_PENDING_HUMAN_REVIEW`

This report records the Phase 3B implementation and measured development-only
results. It does not freeze the benchmark, replace ground truth, fabricate
human judgments, access calibration/validation/test data, train a model, or
begin TCSP, SC-P-TSAG, SES, or hybrid fusion.

## Scope and RRD reconciliation

The complete `docs/RRD.pdf` was reviewed. The implementation follows the
relevant R02/R10/R11/R12 constraints:

- frozen encoders and exact candidate search;
- development-only execution on 100 clips, 300 queries, and 30,000 query ×
  candidate qrel pairs;
- nDCG@10 as the primary retrieval diagnostic, with Recall@K, MRR, latency,
  and category breakdowns;
- registered model revisions, hashes, preprocessing, hardware, timings, and
  raw local outputs;
- no test tuning, no access to non-development inputs, and no use of gold
  event intervals, recipes, or logical forms as model inputs.

RRD v1.0 names frozen CLAP as the primary audio representation and permits
caption/text comparisons as optional baselines. Phase 3B adds a controlled
audio-derived tag-to-text comparison requested for this phase; it does not
replace the Phase 3A CLAP baseline or alter the RRD.

## Method

### Audio-derived representation

Raw 16 kHz development waveforms are passed to the frozen
`MIT/ast-finetuned-audioset-10-10-0.4593` Audio Spectrogram Transformer. The
top 10 AudioSet class labels are joined into a deterministic description such
as `audio tags: dog, ...`. These are class tags, not free-form captions and not
verified event annotations. A fixed top-10 policy was used; no threshold,
calibration, annotation, recipe, or logical-form information was supplied to
the model.

Provenance: [AST model card](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593), BSD-3-Clause. The resolved snapshot is
`f826b80d28226b62986cc218e5cec390b1096902`; the binary-file SHA-256 manifest
is `cfdf893e2abaffd24c853d3338367c77da01704a1b95f15f813015d0441c3757`.
The snapshot contains 527 labels, 86,594,063 parameters, and 692,850,623
bytes across the recorded binary files.

### BM25

BM25 is implemented locally with no additional package: `k1=1.5`, `b=0.75`,
lowercase ASCII-alphanumeric tokenization, deterministic audio-ID tie breaks,
and the generated tag descriptions as documents. Query text is used verbatim
as the lexical query.

### Dense text retrieval

The generated tag descriptions and natural-language queries are encoded with
`sentence-transformers/all-MiniLM-L6-v2` through the existing Transformers
stack, without adding the `sentence-transformers` package. Attention-mask mean
pooling, 128-token truncation, L2 normalization, and dot-product cosine
similarity are used. Provenance: [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache-2.0. The resolved snapshot is
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; the binary-file SHA-256 manifest
is `7b3c8ec92252fffec397b917320a0e0b8ed9c89bab1eb5209883b625378bbb0f`.
The recorded binary-file total is 181,757,321 bytes, with 22,713,216
parameters and 384-dimensional embeddings.

## Development-only boundary

The shared loader returns only stripped development clip/query records. It
asserts 100 development clips and 300 development queries, rejects qrel rows
whose split is not `development`, and does not copy event arrays, composition
recipes, or logical forms into model inputs. Qrels are read only for reference
evaluation. Logical forms were read only by the separate development-scope
paraphrase audit and were marked `model_input_used: false`.

| Check | Result |
|---|---:|
| Development clips | 100 |
| Development queries | 300 |
| Query × candidate qrel pairs | 30,000 |
| Calibration/model input access | No |
| Validation/model input access | No |
| Test/model input access | No |
| Gold event/recipe/logical-form model input access | No |
| Benchmark frozen | No |

## Overall retrieval results

All values use the same 100 candidates and provisional development qrels.
These are development diagnostics, not final research results.

| System | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| BM25 over AST tags | 0.257 | 0.420 | 0.583 | 0.356 | 0.258 |
| MiniLM dense over AST tags | 0.333 | 0.543 | 0.673 | 0.450 | 0.310 |
| Phase 3A CLAP whole clip | 0.360 | 0.680 | 0.727 | 0.481 | 0.365 |
| Phase 3A CLAP max-window | 0.367 | 0.553 | 0.657 | 0.456 | 0.332 |

The dense tag-to-text baseline is stronger than BM25 on this development
sample but remains below whole-clip CLAP on all listed aggregate metrics. This
does not establish general superiority: the tag representation is lossy and
the qrels remain provisional.

## Category results

The following table reports `nDCG@10 / MRR` for the five RRD reasoning
categories. The CLAP column is the Phase 3A whole-clip baseline.

| Category | Queries | BM25 | MiniLM dense | CLAP whole clip |
|---|---:|---:|---:|---:|
| Duration | 60 | 0.115 / 0.180 | 0.191 / 0.258 | 0.219 / 0.288 |
| Mixed binding | 63 | 0.705 / 0.881 | 0.670 / 0.921 | 0.665 / 0.894 |
| Negation | 54 | 0.207 / 0.299 | 0.315 / 0.474 | 0.380 / 0.479 |
| Order | 60 | 0.126 / 0.201 | 0.191 / 0.334 | 0.294 / 0.373 |
| Overlap | 63 | 0.117 / 0.193 | 0.172 / 0.253 | 0.259 / 0.355 |

The tag systems perform best on mixed-binding queries, where the class names
carry much of the discriminative signal. They perform poorly on order,
overlap, and duration because unordered clip-level tags omit temporal
intervals, endpoint relationships, and event duration. Negation is also weak:
the presence of a positive tag cannot establish clip-wide absence.

## Timing and caching

Measured on the current laptop with CPU-only PyTorch. Model load time is not
included in the retrieval timings.

| Stage | Time |
|---|---:|
| AST tag generation, 100 clips, cache miss reference | 39.434 s |
| AST tag generation in final run | 0 s (cache hit) |
| BM25 document index | 0.00076 s |
| BM25 query scoring, 300 queries | 0.02466 s total; 0.082 ms mean/query |
| MiniLM document indexing, 100 descriptions | 0.40379 s |
| MiniLM query encoding, 300 queries | 0.81679 s |
| Dense matrix ranking, 300 queries | 0.05400 s total; 0.021 ms rank-only mean/query |

The cache artifacts are local and ignored by Git:

- `tmp/phase3b_audio_text/audio_text_cache.jsonl`
- `tmp/phase3b_audio_text/description_embeddings.npy`
- `tmp/phase3b_audio_text/query_embeddings.npy`
- `tmp/phase3b_audio_text/rankings_bm25.jsonl`
- `tmp/phase3b_audio_text/rankings_dense.jsonl`

Cache keys include the development audio manifest, query text, model snapshot,
top-tag count, and dense-tokenizer settings. The final run reused the AST tag
cache and regenerated the dense cache after the explicit 128-token setting was
registered.

## Failure analysis

The tag descriptions contain no ordering or interval information, so lexical
and dense systems often retrieve the correct sound vocabulary but rank clips
with the wrong temporal configuration. Representative automated failures are
preserved in the ignored `failure_examples_bm25.jsonl` and
`failure_examples_dense.jsonl` files:

- BM25 overlap example: `running water overlaps speech`; the first relevant
  clip was rank 11 while clips with generic event vocabulary ranked above it.
- BM25 negation example: `running water occurring without any speech`; the
  first relevant clip was rank 11, illustrating that positive tags cannot
  prove absence.
- Dense duration example: `vacuum cleaner lasts longer than speech`; the first
  relevant clip was rank 11, with no duration evidence in the tag text.
- Dense order/overlap examples similarly ranked clips with the right nouns but
  no verified `BEFORE` or `OVERLAP` relation in the top positions.

Repeated-event binding is not represented by a bag of tags. The systems can
match event names while ignoring whether one event instance witnesses all
relations. No claim is made that tag retrieval satisfies RRD R07 semantics.

## Flagged paraphrase audit and sensitivity

The full Phase 2C run flagged 40 paraphrases, but Phase 3B was restricted to
development data. The development-only audit found 21 flagged paraphrases. It
preserved every original query, query-family ID, logical-form hash, and qrel;
it did not replace any query or change ground truth.

All 21 development flags have the same surface pattern as the preserved query
`What recording has alarm bell ringing followed by dog?` while the logical
form also requires a Cat event. The deterministic surface check classified all
21 as `needs_human_semantic_review`, with zero valid implicit-reference
candidates. This is a machine triage result, not a human judgment. The
proposal is stored separately as an explicit missing-class suggestion and is
not applied.

| Evaluation slice | Queries | BM25 nDCG@10 | Dense nDCG@10 |
|---|---:|---:|---:|
| All development | 300 | 0.258 | 0.310 |
| Excluding flagged dev paraphrases | 279 | 0.221 | 0.282 |
| Flagged dev paraphrases only | 21 | 0.751 | 0.684 |

The sensitivity table is diagnostic only. The high flagged-only result reflects
their shared mixed-binding family and does not validate the paraphrases. Human
review is required before any correction or benchmark freeze.

## Hardware and CUDA compatibility

Observed hardware:

- NVIDIA GeForce RTX 4070 Laptop GPU, 8,188 MiB VRAM, driver 592.00;
- 16,779,792,384 bytes installed physical memory reported by Windows
  (approximately 16.8 GB; 15.63 GiB visible to the current Python process);
- approximately 4.53 GB free physical memory at report time;
- D: volume 262,143,995,904 bytes total and 91,126,226,944 bytes free;
- Python 3.14.5, `torch==2.13.0+cpu`, CUDA build `None`,
  `torch.cuda.is_available() == False`.

The GPU and driver are present, but the active wheel is CPU-only. No package
replacement was performed. PyTorch’s [official Windows installation guide](https://pytorch.org/get-started/locally/)
supports selecting a CUDA build through the Windows/Pip selector; the
compatible proposal is a separate virtual environment, verified before any
replacement of the working environment:

```powershell
python -m venv .venv-phase3b-cu
.\.venv-phase3b-cu\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Select the current stable Windows/Pip CUDA wheel from the official selector.
# A CUDA 12.8 wheel is a conservative RTX 4070 option when listed there:
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

This proposal is not an executed environment change. The verification gate is
`torch.cuda.is_available() == True`, a matching RTX 4070 device name, and a
small model-forward smoke test before using GPU timings in any later report.

## Artifacts and validation

Implementation:

- `scripts/phase3b_audio_text_baselines.py`
- `tests/test_phase3b_audio_text.py`
- ignored output/cache root: `tmp/phase3b_audio_text/`
- machine-readable run summary: `tmp/phase3b_audio_text/phase3b_summary.json`

Automated validation covers BM25 tokenization, ranking, timing shape, and the
development-only loader’s 100/300 boundary plus removal of gold fields from
model-input records. The complete project test suite passes: **21 passed**.

## Limitations and handoff

1. AST top-class tags are not timestamped captions and do not model event
   multiplicity, strict temporal operators, duration, or clip-wide absence.
2. The current PyTorch environment is CPU-only; GPU compatibility was inspected
   but not changed.
3. Provisional qrels and machine-generated tags are not human verification.
4. The 21 development flags are only the in-scope portion of the Phase 2C
   40-item audit; held-out flags were not read.
5. No calibration, validation, test evaluation, learned ranking, model
   training, TCSP, SC-P-TSAG, SES, or fusion was performed.

Phase 3B stops here. Human verification remains pending and the benchmark is
not frozen. Approval is required before any expansion beyond development data
or any Phase 3/4 research component.
