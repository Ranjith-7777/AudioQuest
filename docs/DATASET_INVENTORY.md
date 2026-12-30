# AudioQuest Dataset Inventory

Generated during Phase 1 against RRD v1.0. Project root: `D:\Ranjith\Amrita\SEM_6\NLP\Project\AudioQuest`.

## Sources and licenses

| Dataset | Official source/version | License | Local status |
|---|---|---|---|
| ESC-50 | [ESC-50 repository](https://github.com/karoldvl/ESC-50/), DOI [10.7910/DVN/YDEPUT](https://dx.doi.org/10.7910/DVN/YDEPUT) | CC BY-NC 3.0 for the whole dataset; ESC-10 subset CC BY 3.0 | Validated |
| DESED synthetic | [Zenodo record 6026841](https://zenodo.org/records/6026841), v4.0, DOI [10.5281/zenodo.6026841](https://doi.org/10.5281/zenodo.6026841) | Record CC BY 4.0; individual files retain their source attribution/license information | Archive verified; source-availability limitation documented |

## ESC-50

| Item | Result |
|---|---:|
| Raw archive | `datasets/raw/ESC-50.zip` |
| Archive size | 645,695,005 bytes |
| Archive MD5 | `629e8e9ebc1592bcceb06da6bec40275` |
| ZIP integrity | Passed; 2,017 entries, 2,000 WAV entries |
| Extracted WAV files | 2,000 |
| Metadata | `datasets/raw/ESC-50-master/meta/esc50.csv`, 2,000 rows |
| Categories | 50, 40 clips/category |
| Predefined folds | 5, 400 clips/fold |
| Audio readability | 2,000/2,000 readable; 0 errors |
| Audio format | Mono, 16-bit PCM, 44.1 kHz |
| Duration | 5.0 seconds for every clip |
| Metadata consistency | Passed; no missing, extra, duplicate, or malformed entries |

The archive was already extracted, so no re-extraction was needed.

## DESED synthetic

### Raw files

| File | Bytes | MD5 | Result |
|---|---:|---|---|
| `DESED_synth_soundbank.tar.gz` | 2,422,047,310 | `03b51e3506ae28157a26101748045e90` | Resumed and verified |
| `DESED_synth_dcase20_train_val_jams.tar.gz` | 1,154,751 | `01f2ba4e33c82006d8e407b75f103fe7` | Verified |
| `meta_infos_2021.tar.gz` | 26,923 | `0311edb13757e1e26112c62588ba9aec` | Verified |
| `soundbank_validation.tsv` | 25,859 | `2eba5a6fe230baecc1803dab526a77a5` | Verified |

The soundbank began as the existing 443,687,885-byte partial file. Zenodo accepted byte ranges (`206 Partial Content`, `Accept-Ranges: bytes`) and the existing prefix matched the server at byte 0 and at byte 400,000,000. The final assembled file is exactly the official size and checksum.

### Extracted content

- Soundbank: `datasets/raw/DESED_synth_soundbank/`; 1,896 WAV files, 4,145,899,202 WAV bytes, 0 readability errors.
- Audio formats: 1,879 mono 16-bit/44.1 kHz; 12 mono 16-bit/16 kHz; 5 stereo 16-bit/44.1 kHz.
- Source duration range: 0.054853–4,122.842268 seconds; median 1.049456 seconds.
- Included split counts: 1,009 train foreground; 17 eval background; 42 eval background-long; 314 eval foreground; 306 eval foreground-on/off; 208 eval foreground-short.
- `license_training.tsv` and `license_eval.tsv` are present in the extracted soundbank.
- JAMS: `datasets/annotations/DESED_synth_dcase20_train_val_jams/`; 2,836 valid JSON/JAMS files (2,576 train, 260 validation), all parseable, all declaring 10-second soundscapes.
- JAMS metadata TSVs: 6,929 train event rows and 643 validation event rows.
- `meta_infos_2021`: four extracted TSVs; `target_nb.tsv` lists the 10 target event classes.

### Missing/source-layout findings

The checksum-verified Zenodo soundbank contains no `audio/train/soundbank/background` directory and no `audio/validation` directory. The supplied `soundbank_validation.tsv` has 398 non-header entries; none exist at the literal `audio/validation/...` paths. If `validation` is mapped to `train`, 100 foreground entries are present and 298 background entries are absent.

The JAMS files contain 11,583 source references (2,838 unique). After mapping their `../synthetic/` prefix to the extracted soundbank root, 3,577 event references (1,935 unique source files) are unavailable: 1,839 unique background sources and 96 unique validation foreground sources. No extracted WAV was corrupt; these are missing source assets/layout entries required for exact DCASE20 mixture regeneration.

## Storage and Git policy

- D: free space after validation: approximately 87.26 GB.
- Dataset archives plus the required downloaded metadata total 3,068,949,848 bytes before extraction.
- The four range-download staging parts remain at `datasets/raw/.desed_parts/` (1,836,781,185 duplicate bytes); they are not part of the dataset and are covered by the raw-data exclusion.
- [`.gitignore`](../.gitignore) excludes `datasets/raw/`, `datasets/processed/`, `datasets/annotations/`, and metadata files other than `dataset_manifest.json`.

