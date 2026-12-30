# Repository Artifact and License Policy

This public repository contains reproducible code and research documentation, not redistributed source audio or human-review state.

## Shareable contents

- Original source code, schemas, configuration, tests and Streamlit review application.
- Phase reports, dataset card, RRD specification and aggregated validation summaries.
- High-level dataset manifests containing provenance, counts, checksums and license summaries.

## Excluded contents

- ESC-50 and DESED archives, extracted audio, generated pilot WAVs and JAMS files.
- Detailed annotations, query-family files, qrels, held-out test queries and source-level restricted manifests.
- Human-review SQLite databases, review records, adjudications and machine-validation databases.
- Model checkpoints, credentials, virtual environments, caches and local scratch files.

## License audit

The Phase 2 source audit admitted only DESED sources with approved CC0 or CC BY 3.0 file-level permissions and approved CC0 MUSAN backgrounds. CC BY-NC 3.0, CC Sampling+ 1.0, YouTube and unmapped sources were excluded. ESC-50 is CC BY-NC 3.0 as a whole and remains local; it was not used in the generated Comp pilot because clip-level labels do not establish exact audible event intervals.

The DESED Zenodo record is CC BY 4.0 at the record level, while its extracted files retain source-specific attribution and license requirements. Redistribution of any local dataset material must follow the official source terms and attribution requirements.

The repository therefore publishes provenance summaries and reproduction instructions, not the underlying dataset-derived audio or restricted evaluation records.
