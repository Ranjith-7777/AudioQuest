# AudioQuest Phase 2 Pilot Dataset Card

Status: **Generated; automated checks passed; final validation pending mandatory human review**
Schema: `audioquest.phase2.schema.v1`
Normative specification: [RRD v1.0](RRD.pdf)

## Purpose and scope

This is a 200-clip controlled pilot for AudioQuest-Comp and a 600-query
AudioQuest-Sem pilot. It is designed to test compositional ground-truth
annotations, strict temporal semantics, negation, duration comparison, repeated
event binding and counterfactual relevance. It is not a trained-model
benchmark result and it does not reproduce DCASE20 exactly.

## Contents

| Item | Count / size | Status |
|---|---:|---|
| AudioQuest-Comp clips | 200 ten-second mono PCM16 WAVs | generated |
| Order / overlap / duration / negation / mixed-binding | 40 each | generated |
| Clip split | 100 development, 40 calibration, 20 validation, 40 test | source-group safe |
| AudioQuest-Sem query families | 200 | grouped with clip split |
| Sem queries | 600 | 3 variants per family |
| Provisional qrels | 120,000 query/audio pairs | automated, not final |
| Generated audio storage | approximately 64.01 MB | local and Git-excluded |

The final 3,000-query Sem target and 2,000-clip Comp target remain future
scaling targets.

## Source provenance and licensing

The pilot uses only the available DESED synthetic soundbank sources permitted
by the approved Phase 2 policy:

- 1,482 DESED Freesound foreground rows with CC0 or CC BY 3.0 licenses;
- 37 DESED Freesound background rows with CC0 or CC BY 3.0 licenses;
- 12 MUSAN background rows recorded as CC0;
- 365 DESED license rows excluded because they were CC BY-NC 3.0, CC Sampling+
  1.0, YouTube, or otherwise outside the approved policy.

Creator, source ID, license URL, license code and attribution text are stored
per source event in the annotations and source manifest. Raw source archives
remain local and are excluded from Git. Redistribution requires respecting the
original source licenses.

ESC-50 is not mixed into this pilot. Its clip-level labels do not establish
exact audible event intervals, and no interval-level mapping was completed
before synthesis. The validated ESC-50 inventory remains available as a
separate supplementary source for a future human-audited expansion.

## Ontology

The canonical event ontology has the ten DESED classes:

`Alarm_bell_ringing`, `Blender`, `Cat`, `Dishes`, `Dog`,
`Electric_shaver_toothbrush`, `Frying`, `Running_water`, `Speech`, and
`Vacuum_cleaner`.

Source variants are retained in provenance. Unsupported, ambiguous and
unmapped labels are not silently converted into ontology classes.

## Annotation and relevance semantics

Each audio annotation stores a unique audio ID, split, checksum, deterministic
recipe, source groups, background/noise conditions, event-instance IDs,
canonical class, rendered interval, source interval, license and verification
status. Logical forms use typed variables, explicit distinctness and the RRD
operators `PRESENT`, `ABSENT`, `BEFORE`, `AFTER`, `OVERLAP` and `LONGER`.

`BEFORE` and `AFTER` are strict; touching endpoints satisfy neither strict
ordering nor overlap. `OVERLAP` requires positive intersection. `LONGER` is a
strict duration comparison. A conjunction is relevant only when one assignment
of event IDs satisfies all constraints. Multiple witnesses are retained, and
counterfactual relevance is evaluated rather than assumed negative.

## Validation and limitations

Automated validation passed for all 200 readable, ten-second files, the
[versioned JSON Schema](../schemas/audioquest_phase2_v1.schema.json), round-trip
checks, exact category/split counts, source-group leakage, qrel recomputation,
strict endpoint/equal-duration edge cases, repeated-event fixtures and license
fields. The targeted regression suite passed 5 tests.

The human-review queue is complete, but it contains zero fabricated review
records. Two independent reviewers must audit audible event identity, interval
boundaries, incidentals, temporal relations, duration, negation, binding,
ambiguity and qrel correctness, with adjudication for disagreements. Until
that audit is complete, annotations and qrels are provisional and the dataset
must not be called fully validated.

Known source limitations from Phase 1 remain: missing DESED source audio is not
fabricated, missing DCASE20 material is not silently substituted, and exact
DCASE20 reproduction is not claimed.
