# AudioQuest Phase 5A Report — Acoustic Event Detection and Temporal Graph Construction

Status: `PHASE_5A_DEVELOPMENT_ONLY_COMPLETE_PENDING_CALIBRATION_AND_HUMAN_REVIEW`

## Scope and RRD reconciliation

RRD v1.0 was read completely: `docs/RRD.pdf` contains 25 pages. Phase 5A implements the R03 acoustic-grounding and `build_audio_graph(audio_id, waveform)` boundary while preserving the development-only restrictions.

The run used exactly the 100 development clips. Calibration, validation and test audio were not accessed. Provisional annotations were loaded only after predicted graph construction for evaluation and for a separate oracle diagnostic graph. No event annotation, logical form, qrel or composition recipe was supplied to the detector or predicted graph builder.

The implementation follows the relevant RRD requirements:

- predicted event nodes have stable IDs, supported class labels, estimated start/end/duration, scores and provenance;
- multiple detections of one class remain separate nodes;
- temporal proposals come from raw waveform windows;
- identity and boundary uncertainty are retained explicitly;
- graph ordering and serialization are deterministic;
- invalid intervals are rejected;
- detector failure is never converted into `ABSENT`;
- the oracle graph is diagnostic-only and clearly separated from predicted graphs;
- D01 coherent presence-state integration and D05 detector/calibration thresholds remain deferred.

## Implementation and schema

The main implementation is [`scripts/phase5a_acoustic_graph.py`](../scripts/phase5a_acoustic_graph.py). The versioned contract is [`schemas/audioquest_acoustic_graph_v1.schema.json`](../schemas/audioquest_acoustic_graph_v1.schema.json).

Public interfaces include:

```python
build_audio_graph(
    audio_id,
    waveform,
    sample_rate,
    window_predictions=...,  # detector output, never reference events
    split="development",
    model=...,
    configuration=...,
)
```

`infer_window_predictions` runs the cached detector on raw windows. `build_audio_graph` converts only those predictions into graph nodes. `build_oracle_graph` is a separate function and emits `graph_kind: oracle_diagnostic_graph`; it is never passed to the detector or predicted graph path.

Each predicted node preserves:

- event ID and canonical 10-class pilot ontology class;
- source AudioSet label and mapped-label candidates;
- estimated onset, offset and duration in seconds;
- raw sigmoid detector score as an uncalibrated confidence signal;
- supporting window spans;
- identity, boundary and existence uncertainty status;
- source and model/configuration provenance.

The schema represents existence probability as `null` for this run because raw AST scores are not calibrated probabilities. Boundary uncertainty is also `null` rather than fabricated. The enclosing graph states `deferred_D01` and `detector_failure_is_not_absence: true`.

## Detector selection and reproducibility

No new checkpoint or dependency was downloaded. The existing Phase 3B AST checkpoint was reused locally:

| Field | Value |
|---|---|
| Model | `MIT/ast-finetuned-audioset-10-10-0.4593` |
| Role | Windowed AudioSet classifier used as a provisional event-proposal detector |
| License | BSD-3-Clause |
| Snapshot | `f826b80d28226b62986cc218e5cec390b1096902` |
| Checkpoint size | 692,850,623 bytes |
| Parameters | 86,594,063 |
| Input rate | 16 kHz |
| Runtime | PyTorch 2.13.0+cpu; CUDA unavailable |
| Phase 5A download | None |

This is a windowed classifier, not a calibrated frame-level SED model. It is the technically available pretrained acoustic model in the existing environment. The report therefore treats its output as a provisional localization baseline, not as a final acoustic-grounding model.

Development-only settings were registered for this run:

| Setting | Value | Status |
|---|---:|---|
| Window / hop | 5.0 s / 2.5 s | provisional localization resolution |
| Top AudioSet labels per window | 20 | fixed diagnostic setting |
| Heuristic proposal score threshold | 0.10 | not calibrated; not frozen |
| Same-class NMS IoU | 0.50 | deterministic proposal de-duplication |
| Maximum proposals per class | 8 | deterministic cap |
| Evaluation matching IoU | 0.30 | development diagnostic only |
| Batch size | 32 | runtime setting on CPU |

The AudioSet-to-DESED mapping is conservative. Generic labels such as `Water` are not silently mapped to `Running_water`; mapped labels retain their source surface form and heuristic status.

Reproduce the run with the already cached Phase 3B checkpoint:

```powershell
python scripts/phase5a_acoustic_graph.py --batch-size 32
```

The script refuses to proceed if the local Phase 3B AST snapshot is missing, rather than downloading or substituting another model.

## Development evaluation

The measured run processed 300 raw windows from 100 clips in 123.30 seconds on CPU. It generated 208 predicted event nodes and the separate oracle diagnostic contained 238 provisional event nodes.

Evaluation used one-to-one, same-class greedy matching with IoU≥0.30. This matching threshold is a registered development diagnostic setting, not a final D05 decision.

### Aggregate event detection

| Metric | Result |
|---|---:|
| Provisional gold events | 238 |
| Predicted events | 208 |
| Matched events | 1 |
| Precision | 0.0048 |
| Recall | 0.0042 |
| F1 | 0.0045 |
| Mean matched interval IoU | 0.4400 |
| Mean onset error | 1.50 s |
| Mean offset error | 1.30 s |
| Mean duration error | 2.80 s |
| Onset within 0.5 s | 0.000 |
| Offset within 0.5 s | 0.000 |

### Category breakdown

| Category | Gold events | Predicted events | Matched | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Duration | 40 | 31 | 1 | 0.0323 | 0.0250 | 0.0282 |
| Mixed binding | 89 | 73 | 0 | 0.0000 | 0.0000 | 0.0000 |
| Negation | 27 | 38 | 0 | 0.0000 | 0.0000 | 0.0000 |
| Order | 40 | 35 | 0 | 0.0000 | 0.0000 | 0.0000 |
| Overlap | 42 | 31 | 0 | 0.0000 | 0.0000 | 0.0000 |

The category totals reflect the number of event instances in the 100 development clips, not the number of queries.

## Failure analysis

The detector result is a valid negative finding, not a reason to alter annotations or claim absence. The dominant failures are:

1. Synthetic mixtures are out of distribution for the AudioSet AST classifier. The model frequently assigns generic background or machinery labels instead of the 10-class DESED event.
2. The model omitted several target classes from the top-20 labels in many windows. In the aggregate, it produced no `Blender` or `Dishes` nodes and only one `Alarm_bell_ringing` node, while provisional references contain 14, 15 and 38 instances respectively.
3. Five-second windows are too coarse for short foreground events. Even a correct class may receive a large interval with poor onset/offset overlap.
4. A raw sigmoid score is not an existence probability. No calibrated `p` or missed-event residual was invented.
5. Heuristic label mapping can preserve a supported label only when the AudioSet surface form is sufficiently specific. Unmapped generic labels remain excluded rather than being silently assigned to a pilot class.

The single matched event had IoU 0.44 but onset and offset errors of 1.5 s and 1.3 s, illustrating that a class hit is not equivalent to accurate temporal localization.

## D01 and D05 decisions

### D01 — coherent presence state

The development-only setting is explicitly deferred. Predicted graphs contain event proposals and `presence_state.status: deferred_D01`; they do not assert clip-level `PRESENT` or `ABSENT`. A detector miss produces no node, not an `ABSENT` state. Residual missed-event modeling, class-state complementarity and calibration require the approved calibration split and a later gate.

### D05 — detector and ontology decision

The approved 10-class DESED ontology is retained. AST labels are mapped conservatively to those classes using a versioned heuristic mapping. Proposal threshold, matching threshold, calibration feasibility and any checkpoint revision remain provisional. No final detector threshold is frozen, and no claim of exact DCASE20 reproduction is made.

## Oracle diagnostic separation

`oracle_diagnostic_graphs.jsonl` is generated only after prediction and is marked `graph_kind: oracle_diagnostic_graph` with `source: provisional_annotation_oracle`. It exists solely to isolate future downstream reasoning errors from acoustic detection errors. It is not a predicted graph, not a model input, and not a production artifact. The current phase does not execute SC-P-TSAG, probabilistic constraint reasoning or SES.

## Validation and tests

[`tests/test_phase5a_acoustic_graph.py`](../tests/test_phase5a_acoustic_graph.py) covers:

- JSON Schema validation and serialization round-trip;
- valid interval enforcement;
- deterministic graph construction;
- distinct IDs for repeated same-class events;
- deferred D01 presence behavior;
- conservative label mapping;
- deterministic window boundaries and IoU;
- separate oracle graph construction and event matching metrics.

The Phase 5A tests passed 7/7. The complete repository suite was run after implementation and is reported with the final commit.

## Artifacts and limitations

Ignored local outputs are written under `tmp/phase5a_acoustic_graph/`:

- `predicted_acoustic_graphs.jsonl`;
- `oracle_diagnostic_graphs.jsonl`;
- `window_predictions.jsonl`;
- `phase5a_summary.json`.

No raw audio, generated graph cache, model checkpoint, provisional qrels or review database is committed. Human verification remains pending. The benchmark is provisional and not frozen. Calibration, validation and test splits remain protected. Phase 5A stops here; SC-P-TSAG, SES and later phases were not implemented.
