# Phase 5A-R2 — Dedicated Sound Event Detection

Status: development-only evaluation complete; benchmark not frozen; Phase 5B not started.

## Scope and integrity boundary

This remediation evaluates a dedicated pretrained sound-event detector and a lightweight supervised fallback using only the 100 AudioQuest development clips and eligible development-source material. Calibration, validation and test splits were not read. Provisional annotations were loaded only after model inference for metrics; annotations, logical forms and generation recipes were never detector inputs. Missed detections are not treated as evidence of absence.

The original Phase 5A AST result remains preserved as a negative baseline: event precision 0.0048, recall 0.0042 and F1 0.0045 at the recorded matching setting.

## Candidate audit: frame_mn10

The evaluated checkpoint is the local ONNX mirror [Abhinavbilla/frame-mn10-sed-onnx](https://huggingface.co/Abhinavbilla/frame-mn10-sed-onnx), derived from [PretrainedSED](https://github.com/fschmid56/PretrainedSED). The model card describes a 3.8M-parameter frame-level SED model trained on AudioSet strong labels, with 447 output classes every 40 ms. It specifies mono 16-kHz float32 waveform input and `[1, frames, 447]` sigmoid-probability output; the 10-second input produces 250 frames. The local file is 14,850,718 bytes and matches the published SHA-256 `b81b1fe44bdffec6b39bfdae535cceb2164a14fc26acb788203b42b543598ab0`. The local MIT license file was verified.

The mirror/model-card licensing statement does not establish that the underlying YouTube audio is redistributable, nor does it provide a contamination-free guarantee. AudioSet-derived pretraining may overlap with source families or acoustic content in this pilot. The project therefore records the checkpoint provenance and risk but does not publish the weight, claim clean pretraining, or use it for final benchmark selection.

## Conservative ontology mapping

Predicted AudioSet labels were mapped to the approved ten-class pilot ontology only with strict token matching. Ambiguous, generic and non-matching labels were excluded. The candidate exposed 447 labels; 30 mapped label names were retained across the ten pilot classes and 417 remained unsupported by this mapping. The mapping is implemented in `scripts/phase5a_r2_frame_mn10.py` and uses the existing Phase 5A strict mapping helper.

## frame_mn10 results

Inference used ONNX Runtime's CPU provider. Total inference time was 0.824 seconds, or 0.0082 seconds per 10-second clip. All score thresholds and temporal IoU thresholds below are development-only sensitivity measurements; none is a final calibrated detector threshold.

At the 0.20 clip-presence score threshold, clip-level recognition was precision 0.789, recall 0.264 and F1 0.396. At the 0.10 event score threshold and temporal IoU 0.30, event precision was 0.481, recall 0.315 and F1 0.381. Interval IoU was 0.763, mean onset error 0.073 seconds and mean offset error 0.105 seconds for matched events. Increasing the score threshold traded recall for precision and reduced event F1.

| score threshold | F1 @ IoU .10 | F1 @ IoU .30 | F1 @ IoU .50 | F1 @ IoU .70 |
|---:|---:|---:|---:|---:|
| 0.10 | 0.396 | 0.381 | 0.335 | 0.289 |
| 0.20 | 0.324 | 0.308 | 0.281 | 0.211 |
| 0.30 | 0.311 | 0.292 | 0.235 | 0.197 |
| 0.50 | 0.191 | 0.172 | 0.145 | 0.099 |

At score 0.10 and IoU 0.30, category F1 was: duration 0.310, mixed-binding 0.446, negation 0.462, order 0.267 and overlap 0.371. Class performance was uneven: Speech 0.806, Dog 0.608 and Cat 0.582 were strongest; Alarm bell ringing, Blender, Running water and Vacuum cleaner had no matched events at this setting. These are provisional, annotation-dependent diagnostics, not final benchmark results.

## Comparison with Phase 5A-R results

| detector | event F1 @ IoU .30 | interval IoU | onset error (s) | offset error (s) | runtime |
|---|---:|---:|---:|---:|---:|
| original AST, 5 s windows | 0.0045 | not available | not available | not available | preserved negative baseline |
| AST, 2 s / 1 s overlap | 0.1807 | 0.483 | 0.624 | 0.417 | 387.15 s |
| zero-shot CLAP windows | 0.0079 | 0.372 | 1.389 | 1.751 | cached embedding scoring |
| frame_mn10, score .10 | 0.3807 | 0.763 | 0.073 | 0.105 | 0.824 s |

frame_mn10 is a substantial development-only improvement over the existing AST and CLAP grounding diagnostics, but its low recall and class imbalance are not sufficient to establish a reliable acoustic graph detector.

## Source-safe supervised fallback

The approved fallback is implemented in `scripts/phase5a_r2_supervised.py` as a 57,546-parameter log-Mel CNN-GRU. It creates additional 10-second strongly annotated mixtures from eligible development foreground recordings, with deterministic inserted intervals and synthetic Gaussian noise. The project found that all eligible development recorded-background groups were already represented in the 100 evaluation clips, so no recorded background was reused. This is a deliberate leakage-safe deviation, not an implicit substitution.

The source audit found 121 evaluation source groups and 177 eligible development training groups after exclusion. All 100 pilot clips form one transitive source-group component. Consequently, a conventional five-way clip OOF split is impossible without leakage. The supervised result is reported as one source-isolated outer development fold with all evaluation groups excluded; deterministic five-way inner assignments are recorded only for the remaining training groups. The script refuses to claim a five-way clip OOF result.

Training used 240 mixtures, six epochs and a fixed seed. Training loss decreased from 0.410 to 0.093 in 11.9 seconds. This learning curve is an optimization diagnostic only. On the held-out source-isolated pilot, the best explored score was 0.20, with event F1 0.043 at IoU 0.30 (precision 0.025, recall 0.143). At score 0.50 the model emitted no events. The supervised model therefore failed to generalize and is not a detector recommendation.

| supervised score | F1 @ IoU .10 | F1 @ IoU .30 | F1 @ IoU .50 | F1 @ IoU .70 |
|---:|---:|---:|---:|---:|
| 0.10 | 0.035 | 0.014 | 0.010 | 0.007 |
| 0.20 | 0.044 | 0.043 | 0.035 | 0.023 |
| 0.30 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.50 | 0.000 | 0.000 | 0.000 | 0.000 |

The supervised output is retained as a negative development experiment. No weights were saved to the repository.

## Leakage, resources and reproducibility

- Development-only access was enforced by `load_development_inputs`, `load_development_annotations` and the `split=development` source-manifest filter.
- No calibration, validation or test audio, annotations or qrels were accessed.
- The checkpoint, generated audio, local graphs, training mixtures, logs and model outputs are ignored by Git.
- The CPU environment was preserved. The RTX 4070 Laptop GPU is present, but the separate CUDA environment remains unverified because package transfers stalled; CPU execution was sufficient and was not blocked.
- Re-run the pretrained candidate with `python scripts/phase5a_r2_frame_mn10.py`.
- Re-run the source-safe supervised experiment with `python scripts/phase5a_r2_supervised.py`.
- Run focused tests with `python -m pytest -q tests/test_phase5a_r2_frame_mn10.py tests/test_phase5a_r2_supervised.py`.

## Limitations and next gate

Human verification is pending and the benchmark remains provisional. The frame_mn10 checkpoint's AudioSet/YouTube provenance creates an unresolved overlap risk. The supervised fallback is a single source-isolated outer result because the pilot source graph is connected; it must not be generalized to a five-fold estimate. Thresholds remain uncalibrated. No detector is frozen, no model weights or detailed benchmark labels are published, and Phase 5B has not begun. A future phase may revisit supervised training only after source-isolated folds can be created for a larger, independently grouped development pool and after the human-review gate is complete.
