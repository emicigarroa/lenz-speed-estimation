# Team LENZ poster workspace

This workspace consolidates the planning, source references, and asset inventory for the Team LENZ capstone poster.

No final poster assets have been produced yet. This folder is for controlled asset planning and later versioned poster production.

## Final poster format

- Size: 36 × 48 inches
- Orientation: portrait
- Concept: Integrated Product-to-Validation Story
- Style: authentic-product-first technical/product hybrid
- Body text target: approximately 250–350 words
- Architecture: one unified system pipeline

## Frozen architecture

The poster uses nine frozen visual groups:

1. Hero product composition
2. Unified end-to-end system architecture
3. Temple sensing and coordinate-frame diagram
4. Signal-to-metric illustration
5. Cadence-alone-is-insufficient comparison
6. Impact morphology illustration
7. Model validation figure
8. Headline metric cluster
9. Footer with future path, team, sponsor, acknowledgements, and QR

Do not add separate BLE, ML-workflow, v1→v4, or full feature-importance blocks.

## Current project status

- Live cadence/UI functionality exists in the UI repository.
- The inspected UI repository estimates live speed from cadence and estimated distance per step unless live ML integration is later confirmed.
- The validated benchmark ML model is the frozen Subject 1 held-out benchmark artifact.
- The deployment ML model is prepared for future live deployment, but its performance should not be described using the independent held-out benchmark metric.

## ML wording states

Use State A unless live model integration and hardware testing are confirmed:

- State A: “Validated personalized ML speed estimator prepared for live deployment.”
- State B: “Personalized ML speed estimation integrated into the live coaching UI.”

## Step-length terminology

Use “Step Length Estimate” on the poster. Cadence is measured in total steps per minute, so speed divided by cadence corresponds to distance per step, not full stride length.

If a UI screenshot still says “Stride Length,” the poster caption should clarify: “The current UI label represents estimated distance per step.”

## Directory structure

```text
poster/
  README.md
  planning/
    poster_brief.md
    poster_architecture.md
    asset_production_plan.md
    asset_manifest.csv
    asset_manifest.xlsx
  assets/
    photos/
    screenshots/
    generated/
    vector/
    logos/
    qr/
  source/
  exports/
```

## Naming convention

Use versioned snake_case names:

- `photo_real_glasses_prototype_v01.jpg`
- `screenshot_live_workout_ui_v01.png`
- `graphic_validation_actual_vs_predicted_v01.svg`
- `graphic_cadence_insufficient_subj3_subj4_v01.svg`
- `graphic_impact_morphology_sharpness_v01.svg`
- `graphic_system_pipeline_v01.svg`
- `headline_metric_cluster_v01.svg`

## Current production phase

Planning workspace created. Asset production has not started.

## Contributor workflow

1. Add raw manual captures to the appropriate `raw/` folder.
2. Move reviewed candidates to `selected/`.
3. Put edited poster-ready versions in `edited/`, `generated/`, or `vector/`.
4. Version asset names with `_v01`, `_v02`, etc.
5. Update `planning/asset_manifest.csv` before considering an asset approved.
6. Regenerate `planning/asset_manifest.xlsx` from the CSV when the manifest changes.
7. Do not add final claims without a confirmed source path or manual review note.

## Authoritative files

- `planning/asset_manifest.csv` is the authoritative structured asset list.
- `planning/asset_manifest.xlsx` is a generated convenience copy.
- Markdown planning documents contain design rationale.
- No final claim should be added without a confirmed source.

## Repository references

- ML repository: `/Users/emismacbookpro/lenz-speed-clean`
- ML commit at workspace creation: `92036cab4c47e55086c0a116e9fb4d8a01e50c2a`
- UI reference repository: `/Users/emismacbookpro/lenz-ui-github`
- UI commit at workspace creation: `efd64dafb498617d9c76cdf0f209bad242388029`
- Planning workspace created: 2026-07-19
