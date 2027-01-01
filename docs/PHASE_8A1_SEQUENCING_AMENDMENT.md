# Phase 8A.1 sequencing amendment

Phase 8A.1 product engineering is approved to continue while human review and final D01/D05 calibration remain pending. This is a sequencing decision only; it does not overwrite RRD v1.0, waive any research gate, or authorize calibrated evidence claims.

Preserved research constraints:

- TCSP, SC-P-TSAG, SES and existing retrieval implementations remain unchanged.
- Human review and final calibration remain required before benchmark freezing.
- The backend does not run live model inference in Phase 8A.1.
- Unknown, ambiguous, unsupported and calibration-unavailable states remain explicit.
- Research datasets, held-out records, review databases and generated predictions are isolated from product uploads and backend state.

The backend foundation is therefore an application boundary and storage/job API, not a replacement for the research pipeline and not evidence of retrieval performance.
