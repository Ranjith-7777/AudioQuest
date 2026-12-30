# AudioQuest Phase 1 Report

## Outcome

Phase 1 dataset acquisition and validation is complete against RRD v1.0. ESC-50 passed all requested checks. The DESED soundbank was resumed from the existing partial archive, completed, checksum-verified, extracted, and inspected. Required DESED metadata was downloaded, checksum-verified, and extracted.

No models, TCSP, SC-P-TSAG, SES, or RRD changes were executed.

## Workspace inspection

Project located at:

`D:\Ranjith\Amrita\SEM_6\NLP\Project\AudioQuest`

Initial dataset assets found:

- `datasets/raw/ESC-50.zip` — 645,695,005 bytes.
- `datasets/raw/ESC-50-master/` — already extracted ESC-50 tree.
- `datasets/raw/DESED_synth_soundbank.tar.gz` — exact incomplete filename, initially 443,687,885 bytes.
- Empty `datasets/annotations/`, `datasets/metadata/`, and `datasets/processed/` directories.

Available disk space was sufficient throughout. D: had approximately 87.26 GB free after extraction and validation.

## ESC-50 validation

All 2,000 WAV files are present and readable. The metadata CSV has 2,000 rows, 50 categories, and five predefined folds with 400 clips per fold and 40 clips per category. Every clip is mono 16-bit PCM at 44.1 kHz and exactly five seconds long. There are no missing files, extra files, duplicate CSV names, malformed metadata rows, or category/fold inconsistencies. The existing ZIP also passed its integrity test, so re-extraction was unnecessary.

## DESED acquisition and validation

Zenodo returned `206 Partial Content` and advertised byte ranges. The existing partial file matched the official archive at byte 0 and at a 1 MiB slice beginning at byte 400,000,000. The archive was resumed using range requests, assembled without replacing the partial until validation, and passed:

- Size: 2,422,047,310 bytes.
- MD5: `03b51e3506ae28157a26101748045e90`.

The three additional required files also matched their official MD5 values:

- `DESED_synth_dcase20_train_val_jams.tar.gz`: `01f2ba4e33c82006d8e407b75f103fe7`.
- `meta_infos_2021.tar.gz`: `0311edb13757e1e26112c62588ba9aec`.
- `soundbank_validation.tsv`: `2eba5a6fe230baecc1803dab526a77a5`.

The extracted soundbank has 1,896 readable WAV files and no audio parser errors. The extracted JAMS set has 2,836 parseable files and no JSON/JAMS errors. The metadata archives were extracted under `datasets/annotations/` and `datasets/metadata/`.

## Blockers and scope limitations

The official, checksum-verified soundbank package contains train foreground and eval assets but not the training background or validation soundbank directories referenced by the supplied validation TSV and DCASE20 JAMS. Specifically:

- `soundbank_validation.tsv`: 398 non-header paths; 0 literal validation paths exist in the extracted archive. Mapping `validation` to `train` finds 100 foreground files and 298 absent background files.
- JAMS: 11,583 source references, 2,838 unique; 3,577 event references (1,935 unique files) cannot be resolved against the extracted soundbank. The missing set is 1,839 unique background sources and 96 unique validation foreground sources.

This is not an archive corruption finding: the archive size and MD5 are correct, and every extracted WAV and JAMS file is readable/parseable. It is a source-availability limitation for exact regeneration of the archived DCASE20 mixtures. The DESED repository also notes that source datasets carry separate file-level licenses, so missing licensed source material must be obtained through the official DESED process rather than substituted silently.

## Pilot readiness assessment

Status: **READY_WITH_SCOPE**.

AudioQuest can proceed to a 200-clip pilot using the validated ESC-50 clips and/or newly synthesized clips built from the available DESED foreground and evaluation assets. The current workspace is not ready for bit-for-bit reproduction of every DESED DCASE20 train/validation mixture until the missing licensed background and validation source audio is separately obtained and approved.

## Artifacts produced

- [`DATASET_INVENTORY.md`](DATASET_INVENTORY.md)
- [`dataset_manifest.json`](../datasets/metadata/dataset_manifest.json)
- [`.gitignore`](../.gitignore) with raw/extracted dataset exclusions

The four temporary range-download parts remain under `datasets/raw/.desed_parts/` as duplicate staging data; they are not required dataset content and are Git-ignored with the rest of `datasets/raw/`.

Phase 1 stops here. Approval is requested before any Phase 2 work.
