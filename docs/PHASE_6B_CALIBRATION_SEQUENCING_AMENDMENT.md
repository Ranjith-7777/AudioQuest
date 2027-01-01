# Limited sequencing amendment — calibration readiness

Date: 2027-01-01
Scope: AudioQuest Phase 6B / D01–D05 preparation only

Phase 6C is paused while human verification of the 40 calibration-split clips is prioritized. This is a limited sequencing amendment and does not overwrite or modify RRD v1.0, does not change the approved SES equation, and does not authorize benchmark freezing or model training.

Approved scope:

- configure the existing local Streamlit dashboard with a calibration-only queue;
- keep the 40 calibration clips in a separate SQLite review database;
- require two independent reviewer submissions and adjudication;
- prepare D01 event-existence/coherent-presence and D05 class-identity/boundary diagnostics;
- protect validation and test splits;
- preserve all Phase 6B cached rankings, reports and fallback results unchanged.

Not authorized by this amendment:

- fabricating or pre-populating human annotations;
- fitting calibration parameters from provisional recipe metadata or unverified records;
- exposing machine recommendations before both independent reviews are submitted;
- treating detector misses as ABSENT;
- freezing SES, the benchmark or any final detector threshold;
- beginning Phase 6C or claiming successful SES retrieval.
