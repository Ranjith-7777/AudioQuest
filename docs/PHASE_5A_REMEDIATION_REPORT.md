# AudioQuest Phase 5A-R Report — Acoustic Grounding Failure Analysis and Detector Improvement

Status: `PHASE_5A_REMEDIATION_COMPLETE_DEVELOPMENT_ONLY_PENDING_MODEL_SELECTION_APPROVAL`

## Executive result

The original Phase 5A AST result is preserved as the immutable negative baseline:

| Detector configuration | Event precision | Event recall | Event F1 |
|---|---:|---:|---:|
| **Original Phase 5A AST, 5 s / 2.5 s, top-20 labels** | **0.0048** | **0.0042** | **0.0045** |

The failure is not caused by a WAV sample-rate or amplitude corruption. It is primarily a combination of AudioSet-to-DESED domain mismatch, coarse windows, weak temporal localization and overly permissive historical label mapping. A development-only 2 s / 1 s AST experiment with all relevant pilot-class scores evaluated before global top-k filtering improved event F1 to `0.1807`, but this is not a calibrated or final detector result.

No ground truth was modified. Missed detections were never interpreted as `ABSENT`.

## Scope and controls

The remediation used exactly the 100 development clips and the existing development source files. Calibration, validation and test data were not accessed. Reference event annotations were used only after inference for evaluation, source-isolation diagnostics and the separate oracle self-check.

The original Phase 5A graph cache and metrics were re-read and recomputed. The recomputed baseline F1 is exactly `0.004484304932735426`, matching the preserved report. The benchmark remains provisional and human verification is pending.

## 1. Independent pipeline audit

### Audio and preprocessing

All 100 development clips passed the raw-audio audit:

| Check | Result |
|---|---|
| Raw sample rate | 100/100 at 16 kHz |
| Raw length | 100/100 at 160,000 samples |
| Channels | 100/100 mono |
| Finite resampled waveforms | Passed at 16 kHz and 48 kHz |
| 16 kHz normalized length | 100/100 at 160,000 samples |
| 48 kHz normalized length | 100/100 at 480,000 samples |
| Raw peak range | 0.198–0.980; median 0.412 |
| Raw RMS range | 0.0157–0.0601; median 0.0352 |

The existing `phase2_common.read_audio` path performed deterministic mono conversion, finite-value cleanup, peak clipping and polyphase resampling. No amplitude collapse, sample-rate mismatch or malformed model input was found. AST received a float32 waveform of shape `[160000]`; the processor emitted `[1, 1024, 128]` float32 input features.

### Event matching

The one-to-one same-class matcher uses descending interval IoU with stable event IDs and IoU≥0.30. The oracle graph self-check gives event F1 `1.0` and mean IoU `1.0`, while recomputing the original predicted graphs gives F1 `0.0045`. Matching is therefore not the source of the failure.

### Ontology mapping

The historical Phase 5A mapper used substring matching. The audit found false lexical matches such as `Bellow`→bell, `Belly laugh`→bell, `Cattle`→cat and `Pizzicato`→cat. The original `legacy_substring_v1` path is retained unchanged so F1=`0.0045` remains reproducible. Remediation experiments use the separate `strict_token_v1` mapper:

| Mapping audit | Historical | Strict remediation |
|---|---:|---:|
| AudioSet labels | 527 | 527 |
| Heuristically mapped labels | 39 | 28 |
| Unmapped labels | 488 | 499 |
| Pilot classes without a mapping | 0 | 0 |

The strict mapper removes false matches but does not solve the detector’s AudioSet/DESED domain mismatch.

## 2. Clip recognition vs temporal localization

Class recognition was measured on 100 clips × 10 pilot classes using a provisional score threshold of 0.10. Temporal detection was evaluated separately using same-class event matching at IoU≥0.30.

| Detector view | Runtime | Clip-class P/R/F1 | Event P/R/F1 | Mean IoU | Mean onset error | Mean offset error |
|---|---:|---:|---:|---:|---:|---:|
| AST full 10 s, all target scores | 44.8 s | 0.680 / 0.311 / 0.427 | 0 / 0 / 0 | — | — | — |
| AST 2 s / 1 s overlapping, all target scores | 387.2 s | 0.551 / 0.406 / **0.467** | 0.142 / 0.248 / **0.181** | 0.483 | 0.624 s | 0.417 s |
| Original AST 5 s / 2.5 s top-20 baseline | 123.3 s | not measured before top-k filtering | 0.005 / 0.004 / **0.0045** | 0.440 | 1.50 s | 1.30 s |
| Zero-shot CLAP 5 s / 2.5 s prompts | 1.8 s scoring; audio cache reused | 0.253 / 0.981 / 0.402 | 0.004 / 0.038 / **0.0079** | 0.372 | 1.389 s | 1.751 s |

The AST result shows the central failure separation: full-clip classification can recognize some classes, but a single 10-second interval cannot localize short events. Short overlapping windows substantially improve event localization, although false positives remain high.

The CLAP experiment reused the existing Phase 3A raw-audio window embeddings and encoded only new ontology-aware text prompts. It is useful for class-level screening but is not a calibrated event detector; its high clip-level recall and very low event precision demonstrate that distinction.

### AST short-window category results

| Category | Event precision | Event recall | Event F1 | Mean IoU |
|---|---:|---:|---:|---:|
| Duration | 0.097 | 0.175 | 0.125 | 0.513 |
| Mixed binding | 0.137 | 0.213 | 0.167 | 0.386 |
| Negation | 0.169 | 0.407 | 0.239 | 0.545 |
| Order | 0.139 | 0.275 | 0.185 | 0.524 |
| Overlap | 0.180 | 0.262 | 0.214 | 0.529 |

These are descriptive development diagnostics. They do not justify threshold or model freezing.

## 3. Isolated source vs synthetic mixture audit

One eligible development source segment per pilot class was evaluated in memory, paired with the corresponding development synthetic mixture. The source labels selected the diagnostic comparison only; they were not model inputs.

| Diagnostic | Result |
|---|---:|
| Eligible classes tested | 10/10 |
| Isolated target class top-1 accuracy | 0.50 |
| Mixture target class top-1 accuracy | 0.30 |

For most classes the target score declined in the mixture. For example, the isolated-to-mixture score change was −0.261 for Dog, −0.203 for Frying, −0.246 for Running_water and −0.332 for Speech. The sample is diagnostic rather than a statistically independent benchmark, but it supports mixture interference as a contributor. It also shows that AST recognition is imperfect even on isolated short source intervals.

## 4. Pretrained checkpoint investigation

### Existing models

- **AST**: `MIT/ast-finetuned-audioset-10-10-0.4593`, 86.6M parameters, 692,850,623 bytes, BSD-3-Clause, already cached and reused. It is a clip/window classifier rather than a calibrated frame-level DESED detector.
- **CLAP**: `laion/clap-htsat-unfused`, 153.5M parameters, 614,525,833 bytes, Apache-2.0, already cached. It was used only for zero-shot sliding-window prompt scoring.

### Dedicated SED candidates

1. **PretrainedSED `frame_mn10` / `frame-mn10-sed-onnx`** is a promising frame-level candidate: 3.83M parameters, 447 AudioSet classes, 40 ms frame outputs, 16 kHz input and a reported 14.85 MB ONNX file. The public model card identifies an MIT-labelled ONNX mirror and says the model is trained on AudioSet strong labels; it also states that the audio originates from YouTube uploaders. See the [frame-mn10 model card](https://huggingface.co/Abhinavbilla/frame-mn10-sed-onnx) and the [PretrainedSED repository](https://github.com/fschmid56/PretrainedSED).
2. **DCASE 2024 DESED_task baseline** is directly relevant but not leakage-safe for this development-only comparison without explicit approval: it is a 133.3 MB checkpoint trained with a DESED/MAESTRO and AudioSet-strong baseline recipe, and its Zenodo record is CC BY 4.0. See the [DCASE baseline documentation](https://github.com/DCASE-REPO/DESED_task/blob/master/recipes/dcase2024_task4_baseline/README.md) and [Zenodo record 11280943](https://zenodo.org/records/11280943).

### Contamination and licensing decision

No new checkpoint was downloaded. `frame_mn10` is not DESED-specific, but DESED itself contains AudioSet-derived material, so source-level overlap cannot be assumed absent. The DCASE 2024 baseline has direct DESED-family training exposure and is excluded from the current leakage-safe evaluation. The ONNX mirror’s MIT label does not by itself settle upstream checkpoint redistribution terms; that requires explicit legal/provenance approval.

## 5. GPU environment

Hardware compatibility is present:

- NVIDIA GeForce RTX 4070 Laptop GPU;
- 8,188 MiB VRAM;
- driver 592.00;
- 16 GB host RAM;
- approximately 91 GB free disk.

The project environment remains unchanged at PyTorch `2.13.0+cpu`. A separate Python 3.12 environment was created outside the repository at `D:/Ranjith/Amrita/SEM_6/NLP/Project/AudioQuest_gpu_env`. Installing the 2.6 GB CUDA PyTorch wheel stalled before transfer and was stopped. Installing the 157.8 MB `onnxruntime-gpu` wheel also stalled and was stopped. Therefore hardware compatibility is verified, but GPU software execution is not yet verified. No model weights or runtime packages were committed.

## 6. Proposed supervised fallback — approval required

Pretrained approaches remain inadequate for calibrated DESED-ontology localization. A leakage-safe fallback could train a small frame-level detector only after approval:

- use development source groups only, with source-group-aware internal development folds;
- keep all original calibration/validation/test groups inaccessible;
- use only the approved 10-class ontology and provisional development intervals;
- report that labels remain provisional and human verification is pending;
- freeze no threshold and perform no test tuning;
- compare against the preserved AST and short-window baselines.

No supervised detector was trained in Phase 5A-R. Approval is requested before implementing this fallback.

## Reproducibility and tests

Run the remediation audit with:

```powershell
python scripts/phase5a_remediation.py --batch-size 32
```

The local ignored output is `tmp/phase5a_remediation/phase5a_remediation_summary.json` plus detector-specific graph and window files. The original Phase 5A output remains under `tmp/phase5a_acoustic_graph/` and is not overwritten by the remediation script.

Tests cover preprocessing/matching contracts, oracle self-checks, strict ontology mapping, class-vs-temporal metric separation, schema validation and deterministic graph construction. No human judgments were fabricated, and no annotations or qrels were changed.

## Final status

Phase 5A-R stops after failure analysis and development-only detector comparisons. Phase 5B, SC-P-TSAG, SES, supervised training and benchmark freezing were not started. Human review remains pending.
