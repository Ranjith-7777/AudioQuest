# AudioQuest Phase 4A — TCSP Foundation

Status: `DEVELOPMENT_ONLY_TCSP_FOUNDATION_COMPLETE`

Phase 4A implements the deterministic text-only foundation required by RRD
R04. It stops before Phase 4B and does not implement SC-P-TSAG, SES, acoustic
grounding, learned parsing, training, or benchmark freezing.

## RRD reconciliation

The complete 25-page `docs/RRD.pdf` was read before implementation. The
foundation follows the normative R04 requirements:

- approved ontology-aware deterministic parsing;
- canonical logical forms with typed event variables, source spans, and
  explicit default distinctness;
- preservation of negation and temporal cues;
- AFTER canonicalized to reversed BEFORE;
- explicit ambiguity, disjunction, unknown-event, and unsupported-query flags;
- no learned parser or consistency training;
- logical-form compatibility with `audioquest.logical_form.v1`.

No conflict with the user-approved Phase 4A scope was found. The parser uses
only query text and `configs/tcsp_ontology.json`. Reference logical forms are
loaded only by the separate development evaluator after inference, as labels
for entity precision/recall/F1.

## Implementation

### Ontology and entity recognition

The parser uses the accepted 10-class DESED ontology:

`Alarm_bell_ringing`, `Blender`, `Cat`, `Dishes`, `Dog`,
`Electric_shaver_toothbrush`, `Frying`, `Running_water`, `Speech`, and
`Vacuum_cleaner`.

Recognition uses longest non-overlapping aliases, including multi-word event
names. Every mention records its canonical class, matched surface text, alias,
and original `[start_char, end_char)` span. Unsupported ESC-50 semantic merges
are not introduced.

### Normalization and intermediate representation

The deterministic grammar recognizes PRESENT, ABSENT, BEFORE, AFTER, OVERLAP,
and LONGER. Negation is retained as clip-wide ABSENT scope. AFTER is stored in
the canonical logical form as reversed BEFORE. Repeated mentions of the same
canonical class reuse one typed event variable, preserving shared-event
binding; different variables receive explicit `distinct_from` lists.

Each prediction contains:

- `entities` with source spans;
- `typed_variables` with event type, class, mention IDs, spans, and distinctness;
- `logical_form` compatible with `audioquest.logical_form.v1`, when supported;
- surface and canonical operator records;
- ambiguity and unsupported-concept lists;
- parser provenance and a `reference_logical_form_used_as_input: false` marker.

The versioned contract is [audioquest_tcsp_v1.schema.json](../schemas/audioquest_tcsp_v1.schema.json).

### Keyword baseline

The comparison baseline performs exact ontology-alias matching only. It does
not parse operators, canonicalize AFTER, create variables, track spans beyond
the entity set, or flag grammar ambiguity.

## Development-only evaluation

The evaluator processes exactly 300 development queries. It passes only
`query_text` to both the TCSP parser and keyword baseline. Gold logical forms
are read afterward in a separate label-evaluation function.

| Method | Micro precision | Micro recall | Micro F1 | Macro F1 | Exact entity-set accuracy |
|---|---:|---:|---:|---:|---:|
| Deterministic TCSP foundation | 1.000 | 0.968 | **0.984** | 0.986 | 0.930 |
| Keyword entity baseline | 1.000 | 0.968 | **0.984** | 0.986 | 0.930 |

The equal entity scores are expected for this controlled pilot: the generated
development queries mostly spell event names explicitly, so the structural
TCSP improvements are visible in logical-form output and diagnostics rather
than this entity-only metric.

| Category | Queries | TCSP precision | TCSP recall | TCSP F1 |
|---|---:|---:|---:|---:|
| Duration | 60 | 1.000 | 1.000 | 1.000 |
| Mixed binding | 63 | 1.000 | 0.889 | 0.941 |
| Negation | 54 | 1.000 | 1.000 | 1.000 |
| Order | 60 | 1.000 | 1.000 | 1.000 |
| Overlap | 63 | 1.000 | 1.000 | 1.000 |

Parser status counts were 296 `SUPPORTED` and 4 `AMBIGUOUS`; no query was
silently marked unsupported. The four ambiguous queries explicitly require
both PRESENT(Speech) and ABSENT(Speech), so the parser reports
`same_class_present_and_absent_in_one_query`.

## Failure cases

Twenty-one development mixed-binding paraphrases omit the Cat mention while
their reference label contains Alarm_bell_ringing, Dog, and Cat. The parser
returns the audible surface entities only and does not fabricate Cat or repair
the query. This is the previously documented paraphrase defect, not a parser
failure to recognize a present surface span.

Example preserved query:

```text
What recording has alarm bell ringing followed by dog?
```

The corresponding logical form requires an additional Dog-before-Cat
constraint. The machine output remains marked as a supported surface parse;
semantic omission review is separate and human review is still pending.

Other limitations:

- repeated same-class mentions are conservatively coreferred by class;
  explicit “another/different” coreference requires a future grammar decision;
- unknown-event detection is conservative and reports unsupported content
  rather than guessing an ontology mapping;
- this phase does not evaluate relation exact match, transformation
  consistency, binding accuracy, or held-out paraphrases.

## Consolidated Phase 3 results

| Baseline | Recall@10 | MRR | nDCG@10 |
|---|---:|---:|---:|
| CLAP whole clip | 0.727 | 0.481 | 0.365 |
| CLAP window max | 0.657 | 0.456 | 0.332 |
| AST tags + BM25 | 0.583 | 0.356 | 0.258 |
| AST tags + MiniLM dense | 0.673 | 0.450 | 0.310 |
| Four-way RRF, k=60, budget 50 | 0.733 | 0.463 | 0.373 |

See [PHASE_3_BASELINE_CONSOLIDATION.md](PHASE_3_BASELINE_CONSOLIDATION.md) and
[PHASE_3C_REPORT.md](PHASE_3C_REPORT.md) for the complete combination and
sensitivity results.

## Reproducibility and validation

Implementation and tests:

- [phase4a_tcsp.py](../scripts/phase4a_tcsp.py)
- [test_phase4a_tcsp.py](../tests/test_phase4a_tcsp.py)
- [tcsp_ontology.json](../configs/tcsp_ontology.json)
- ignored development outputs: `tmp/phase4a_tcsp/`

Commands:

```powershell
python scripts\phase4a_tcsp.py
python -m pytest -q
```

The Phase 4A unit tests cover multi-word entity spans, AFTER normalization,
clip-wide negation, shared-variable binding, schema validation, ontology size,
and explicit disjunction/unknown-event rejection. The complete project suite
passed after implementation: **31 tests passed**.

## Restrictions and handoff

- Only development queries were evaluated.
- Calibration, validation, and test data were not accessed.
- No audio, generation recipe, detector output, or qrel was used as parser
  input.
- No held-out artifact, local database, model checkpoint, generated audio, or
  cache is included in the repository changes.
- Human verification remains pending and the benchmark is not frozen.

Phase 4A stops here. Approval is required before Phase 4B or any
SC-P-TSAG/SES implementation.
