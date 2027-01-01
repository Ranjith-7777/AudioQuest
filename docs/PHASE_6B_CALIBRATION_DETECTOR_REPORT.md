# Phase 6B — Calibration detector proposal run

Status: raw calibration proposals generated; human review remains pending. No calibration parameters were fit, no threshold was tuned, and the benchmark is not frozen.

## Scope

The existing local frame_mn10 ONNX checkpoint was run on exactly the 40 `split=calibration` clips. The script did not read validation or test audio, qrels, human-review records, or reference annotations as model inputs.

Command:

```powershell
python scripts\phase6b_calibration_detector.py
python scripts\phase6b_calibration.py prepare --detector-proposals datasets\metadata\phase6b_calibration\detector_proposals\frame_mn10_calibration_raw_proposals.jsonl
```

## Fixed configuration and provenance

| Field | Value |
|---|---|
| Model | frame_mn10 |
| Checkpoint SHA-256 | `b81b1fe44bdffec6b39bfdae535cceb2164a14fc26acb788203b42b543598ab0` |
| Checkpoint size | 14,850,718 bytes |
| Distributed checkpoint license | MIT (local license file verified) |
| Model card | [Abhinavbilla/frame-mn10-sed-onnx](https://huggingface.co/Abhinavbilla/frame-mn10-sed-onnx) |
| Upstream | [PretrainedSED](https://github.com/fschmid56/PretrainedSED) |
| Runtime | ONNX Runtime `CPUExecutionProvider` |
| Frame size | 40 ms |
| Ontology mapping | strict token mapping to the approved ten-class pilot ontology |
| Score threshold | 0.20, inherited fixed development configuration |
| Threshold tuning | not performed |
| Calibration fit | not performed |

AudioSet pretraining overlap remains unverifiable. No contamination-free pretraining claim is made.

## Observed output

- Clips processed: 40/40 calibration clips.
- Raw proposals: 35.
- Inference time: 0.592 seconds; approximately 14.79 ms per clip.
- All proposal intervals were bounded and all proposal IDs were unique.
- Every score is marked `uncalibrated_detector_score`; no score is treated as a probability.

Raw proposal counts by mapped class:

| Class | Proposals |
|---|---:|
| Alarm_bell_ringing | 5 |
| Blender | 0 |
| Cat | 3 |
| Dishes | 0 |
| Dog | 5 |
| Electric_shaver_toothbrush | 13 |
| Frying | 0 |
| Running_water | 0 |
| Speech | 9 |
| Vacuum_cleaner | 0 |

Zero proposals are retained as zero proposals. They are not evidence that the class is absent, consistent with D01.

## Separation from human review

Predictions are stored only in the ignored local path:

```text
datasets/metadata/phase6b_calibration/detector_proposals/
```

The calibration queue now records these proposals as machine-only fields for later adjudicator comparison. The Streamlit `calibration reviewer` mode does not display them, does not overlay them on the waveform and does not insert them into the human-review database. The `calibration adjudicator` mode may expose them only after two independent submissions exist for the same clip.

Current calibration review database state:

- submitted reviewer rows: 0;
- event observations: 0;
- adjudications: 0.

## Limitations

- Raw detector confidence is not calibrated probability.
- The fixed threshold is not a final detector threshold.
- Machine proposals cannot certify event identity, existence, boundaries or absence.
- Human review is required for missed events, incorrect proposals, incidental sounds, timestamp residuals and coherent presence states.
- D01/D05 calibration metrics remain null until two independent reviews and adjudication are complete.

See [PHASE_6B_CALIBRATION_READINESS.md](PHASE_6B_CALIBRATION_READINESS.md) for the exact human-review tasks and coverage gates.
