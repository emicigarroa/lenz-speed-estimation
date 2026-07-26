# Frozen poster architecture

## Format

- Size: 36 × 48 inches
- Orientation: portrait
- Concept: Integrated Product-to-Validation Story
- Style: authentic-product-first technical/product hybrid

## Horizontal grid

- Left margin: 1.0 in
- Right margin: 1.0 in
- Usable content width: 34.0 in

Primary three-column grid:

| Element | Width |
|---|---:|
| Left column | 10.8 in |
| Gutter | 0.5 in |
| Center column | 11.4 in |
| Gutter | 0.5 in |
| Right column | 10.8 in |
| Total content width | 34.0 in |

## Vertical grid

| Vertical element | Height |
|---|---:|
| Top margin | 0.75 in |
| Header | 4.50 in |
| Gap | 0.35 in |
| Hero product composition | 8.25 in |
| Gap | 0.35 in |
| Headline metric cluster | 3.00 in |
| Gap | 0.35 in |
| Unified architecture band | 5.50 in |
| Gap | 0.45 in |
| Technical middle row | 9.25 in |
| Gap | 0.45 in |
| Validation row | 8.75 in |
| Gap | 0.40 in |
| Footer | 5.00 in |
| Bottom margin | 0.70 in |
| Total | 48.00 in |

Arithmetic:

0.75 + 4.50 + 0.35 + 8.25 + 0.35 + 3.00 + 0.35 + 5.50 + 0.45 + 9.25 + 0.45 + 8.75 + 0.40 + 5.00 + 0.70 = 48.00 in

## ASCII wireframe

```text
36 in wide × 48 in tall portrait

┌────────────────────────────────────────────────────────────┐
│ 0.75" top margin                                           │
├────────────────────────────────────────────────────────────┤
│ HEADER — 4.50"                                             │
│ Smart Glasses for Real-Time Run Coaching        SFU | FORM │
│ Subtitle + one-line value proposition                      │
├────────────────────────────────────────────────────────────┤
│ 0.35" gap                                                  │
├────────────────────────────────────────────────────────────┤
│ HERO PRODUCT COMPOSITION — 8.25"                           │
│ [real prototype photo]      [live workout UI screenshot]   │
│ optional subtle runner/treadmill context                    │
├────────────────────────────────────────────────────────────┤
│ 0.35" gap                                                  │
├────────────────────────────────────────────────────────────┤
│ HEADLINE METRIC CLUSTER — 3.00"                            │
│ [0.163 mph MAE] [200 Hz] [5 s window] [2.5 s update] [19]  │
├────────────────────────────────────────────────────────────┤
│ 0.35" gap                                                  │
├────────────────────────────────────────────────────────────┤
│ UNIFIED END-TO-END ARCHITECTURE — 5.50"                    │
│ Temple IMU → BLE Stream → Motion Analysis → Metrics → UI   │
├────────────────────────────────────────────────────────────┤
│ 0.45" gap                                                  │
├───────────────┬────────────────────┬───────────────────────┤
│ TECHNICAL MIDDLE ROW — 9.25"                               │
│ Temple sensing│ Signal-to-metric   │ Cadence alone is       │
│ + coordinate  │ raw az → filtered  │ insufficient           │
│ frame         │ waveform → metrics │ Subject 3 vs Subject 4 │
├───────────────┴────────────────────┴───────────────────────┤
│ 0.45" gap                                                  │
├──────────────────────┬─────────────────────────────────────┤
│ VALIDATION ROW — 8.75"                                     │
│ Beyond Cadence:      │ Treadmill Speed Validation           │
│ Reading the Shape    │ simplified actual-vs-predicted trace │
│ of Head Motion       │ RMSE and R² placed here              │
├──────────────────────┴─────────────────────────────────────┤
│ 0.40" gap                                                  │
├────────────────────────────────────────────────────────────┤
│ FOOTER — 5.00"                                             │
│ Future path | Team | Supervisors | FORM | SFU | QR code    │
├────────────────────────────────────────────────────────────┤
│ 0.70" bottom margin                                        │
└────────────────────────────────────────────────────────────┘
```

## Nine visual groups

1. Hero product composition
2. Unified end-to-end system architecture
3. Temple sensing and coordinate-frame diagram
4. Signal-to-metric illustration
5. Cadence-alone-is-insufficient comparison
6. Impact morphology illustration
7. Model validation figure
8. Headline metric cluster
9. Footer with future path, team, sponsor, acknowledgements, and QR

## Section titles

- Smart Glasses for Real-Time Run Coaching
- A Working Smart-Glasses Running Platform
- System Pipeline
- Temple-Mounted Motion Sensing
- From Signal to Running Metrics
- Cadence Alone Is Not Enough
- Beyond Cadence: Reading the Shape of Head Motion
- Treadmill Speed Validation
- Future Path

## Word-count limits

| Section | Max body words |
|---|---:|
| Value proposition / intro | 35 |
| Hero caption | 20 |
| Architecture caption | 30 |
| Temple sensing caption | 30 |
| Signal-to-metric caption | 35 |
| Cadence comparison caption | 30 |
| Morphology caption | 35 |
| Validation caption | 35 |
| Future path | 50 |
| Limitation statement | 30 |
| Target body-word total | 250–350 |

Caption limits:

- Standard figure captions: 12–20 words
- Technical captions: 20–35 words
- Metric badge sublabels: 3–7 words
- No paragraph longer than 45 words

## Visibility hierarchy

From 4–5 metres:

- Main title
- Real glasses/prototype photo
- Live UI screenshot
- `0.163 mph MAE` badge with `Subject 1 held-out benchmark`
- System pipeline arrows
- Actual-vs-predicted validation shape

From 2 metres:

- Subtitle
- Metric badge qualifiers
- Architecture labels
- Section titles
- Cadence comparison message
- Morphology waveform callout
- RMSE/R² in validation panel

Close range:

- Coordinate-frame details
- Signal-processing explanation
- Step-length clarification
- ML integration status statement
- Limitation statement
- Future work
- QR/repository/demo information
- Team/sponsor/supervisor acknowledgements

## Metric hierarchy

Primary benchmark badge:

- `0.163 mph MAE`
- `Subject 1 held-out benchmark`

Secondary smaller badges:

- `200 Hz IMU stream`
- `5 s analysis window`
- `2.5 s update interval`
- `19 engineered IMU features`

Validation-panel metrics:

- `RMSE = 0.192 mph`
- `R² = 0.991`

## Architecture stages

Use five conceptual stages:

Temple IMU → BLE Stream → Motion Analysis → Running Metrics → Live Coaching UI

Small secondary labels may mention parsing/buffering, filtering/windows, feature extraction, cadence, speed, and step length.

## Coordinate-frame wording

Prioritize concise labels:

- X = lateral
- Y = forward
- Z = vertical

If rotational labels are included:

- Gyro X = pitch / nodding rate
- Gyro Y = roll / side-tilt rate
- Gyro Z = yaw / turning rate

## Footer structure

Footer must accommodate:

- Future path
- Team/member information
- Supervisors and acknowledgements
- FORM sponsor acknowledgement
- SFU branding
- QR code

Do not force a workflow screenshot into the footer.

## Final asset placeholders

- `PHOTO_REAL_GLASSES_PROTOTYPE`
- `PHOTO_GLASSES_WORN_OR_TREADMILL_CONTEXT`
- `SCREENSHOT_LIVE_WORKOUT_UI`
- `SCREENSHOT_WORKOUT_SUMMARY_OPTIONAL`
- `GRAPHIC_SYSTEM_PIPELINE`
- `GRAPHIC_TEMPLE_IMU_COORDINATE_FRAME`
- `GRAPHIC_SIGNAL_TO_METRIC_WAVEFORM`
- `GRAPHIC_CADENCE_INSUFFICIENT_SUBJ3_SUBJ4`
- `GRAPHIC_IMPACT_MORPHOLOGY_SHARPNESS`
- `GRAPHIC_VALIDATION_ACTUAL_VS_PREDICTED`
- `BADGE_SUBJECT1_BENCHMARK_MAE`
- `BADGE_200HZ`
- `BADGE_WINDOW`
- `BADGE_UPDATE_INTERVAL`
- `BADGE_19_FEATURES`
- `LOGO_SFU`
- `LOGO_FORM`
- `QR_PROJECT_OR_DEMO`
- `FOOTER_TEAM_AND_ACKNOWLEDGEMENTS`
