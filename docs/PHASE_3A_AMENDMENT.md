# Phase 3A Development-Only Amendment

This document records the approved sequencing exception for Phase 3A. It does not overwrite or revise `docs/RRD.pdf` (RRD v1.0).

## Scope

Phase 3A is limited to a frozen-encoder CLAP baseline over the 100 development clips, 300 associated development queries and development provisional qrels. Calibration, validation and test data are excluded from model inputs. Human verification continues independently, and the benchmark remains provisional and unfrozen.

## Authorized work

- Select and document one pretrained LAION-CLAP HTSAT checkpoint.
- Extract reproducible audio and text embeddings and cache them locally.
- Compare whole-clip cosine retrieval with a registered window-max retrieval baseline.
- Report development-only Recall@K, MRR, nDCG@K and retrieval latency.

## Explicit exclusions

This amendment does not authorize TCSP, SC-P-TSAG, SES, learned ranking, calibration, test evaluation, benchmark freezing or model training. Gold event annotations, generation recipes and human judgments are not retrieval inputs. Embeddings, model weights, audio and qrels remain local and are excluded from Git.

## Selected checkpoint

`laion/clap-htsat-unfused` is selected because it is the LAION HTSAT CLAP family required by RRD R02. Provenance is recorded from the [Hugging Face model card](https://huggingface.co/laion/clap-htsat-unfused), the [LAION-CLAP repository](https://github.com/LAION-AI/CLAP) and the [CLAP paper](https://arxiv.org/abs/2211.06687). The model card identifies the weights as Apache-2.0 licensed and reports a 618 MB repository size; the executed run records the exact local snapshot revision, checkpoint hash and parameter count.
