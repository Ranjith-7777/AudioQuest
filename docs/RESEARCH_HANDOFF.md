# AudioQuest Research Handoff

## Product sequencing amendment

Product engineering continues while human verification and final acoustic calibration are pending. This does not modify RRD v1.0 and does not freeze the benchmark.

## Pending research gates

- Complete two independent human reviews and adjudication for the calibration queue.
- Fit and audit D01 coherent presence-state calibration only on verified calibration records.
- Fit D05 detector identity and boundary calibration only after class coverage is assessed.
- Complete remaining Phase 6C ablations and approved held-out evaluation.
- Freeze qrels and benchmark manifests only after review acceptance.
- Select any final alpha, candidate budget and ranking policy only under the approved evaluation gates.

## Product constraints

The product API uses uploaded audio only. It leaves `combined_score` null when comparable calibrated evidence is unavailable, preserves ambiguity and unsupported-query status, and does not expose held-out data or detailed research qrels.
