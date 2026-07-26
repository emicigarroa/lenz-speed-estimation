# Asset production plan

This plan follows the frozen Concept 1 poster architecture. Do not create final assets until the workspace is reviewed.

## Ranked production order

| Order | Asset | Reason |
|---:|---|---|
| 1 | `PHOTO_REAL_GLASSES_PROTOTYPE` | The hero depends on authentic prototype photography. |
| 2 | `SCREENSHOT_LIVE_WORKOUT_UI` | The hero depends on a clean, real UI screenshot and terminology check. |
| 3 | `BADGE_SUBJECT1_BENCHMARK_MAE` and secondary badges | Locks quantitative hierarchy. |
| 4 | `GRAPHIC_VALIDATION_ACTUAL_VS_PREDICTED` | Primary technical proof. |
| 5 | `GRAPHIC_SYSTEM_PIPELINE` | Central explanatory spine. |
| 6 | `GRAPHIC_SIGNAL_TO_METRIC_WAVEFORM` | Explains raw signal to metrics. |
| 7 | `GRAPHIC_IMPACT_MORPHOLOGY_SHARPNESS` | Explains the key beyond-cadence insight. |
| 8 | `GRAPHIC_CADENCE_INSUFFICIENT_SUBJ3_SUBJ4` | Supports why cadence alone is insufficient. |
| 9 | `GRAPHIC_TEMPLE_IMU_COORDINATE_FRAME` | Compact sensing explanation. |
| 10 | `SCREENSHOT_WORKOUT_SUMMARY_OPTIONAL` | Include only if visually strong. |
| 11 | Footer assets | Needs final team, sponsor, supervisor, and QR details. |

## Asset plans

### `PHOTO_REAL_GLASSES_PROTOTYPE`

- Purpose: prove the platform is physically real.
- Message: “We built real smart glasses, not just an offline algorithm.”
- Source: manual photography.
- Production method: photograph the actual prototype; optionally remove background.
- Target placement: hero product composition.
- Target dimensions: approximately 14–16 in wide × 6–7 in tall.
- Export: high-resolution JPEG/PNG; transparent PNG optional.
- Resolution: at least 3000 px wide, preferably 4500+ px.
- Labels: “Temple-mounted IMU prototype.”
- Caveat: do not use a fictional render as the main hero.
- Difficulty: medium.
- Human review: required.
- Acceptance: glasses sharp, sensor/temple area visible, clean background, authentic.

### `PHOTO_GLASSES_WORN_OR_TREADMILL_CONTEXT`

- Purpose: optional human/running context for the hero.
- Message: “The prototype is intended for running.”
- Source: manual photography.
- Production method: photograph real glasses worn or placed in treadmill context.
- Target placement: optional hero background or small inset.
- Target dimensions: flexible; should not compete with main prototype/UI.
- Export: high-resolution JPEG/PNG.
- Resolution: at least 3000 px wide if used prominently.
- Caveat: exclude if the photo is not genuinely strong.
- Difficulty: medium.
- Human review: required.
- Acceptance: adds context without looking staged or generic.

### `SCREENSHOT_LIVE_WORKOUT_UI`

- Purpose: show the working product-facing coaching interface.
- Message: “The system produces live running metrics in a usable workout UI.”
- Source: UI reference repository.
- Production method: screenshot from controlled demo or live state.
- Target placement: hero product composition.
- Target dimensions: approximately 11–13 in wide × 6–7 in tall.
- Export: PNG.
- Resolution: 1800 px tall minimum; 2500+ px preferred.
- Labels: cadence, speed, step length estimate, distance, elapsed time, recording state.
- Caveat: inspected UI uses cadence × estimated distance per step for live speed unless ML integration is confirmed.
- Difficulty: medium.
- Human review: required.
- Acceptance: clean, readable, credible metrics, no misleading live-ML claim.

### `SCREENSHOT_WORKOUT_SUMMARY_OPTIONAL`

- Purpose: show workout persistence/history if it improves the hero.
- Message: “The prototype can record and summarize sessions.”
- Source: UI reference repository.
- Production method: screenshot from a saved workout summary state.
- Target placement: optional hero/UI inset.
- Export: PNG.
- Resolution: 1200 px wide minimum.
- Caveat: exclude if cluttered or redundant.
- Difficulty: low/medium.
- Human review: required.
- Acceptance: strengthens product story without crowding the hero.

### `GRAPHIC_SYSTEM_PIPELINE`

- Purpose: explain the entire system in one glance.
- Message: “Motion from the glasses flows through BLE and analysis into live coaching metrics.”
- Source: ML and UI repositories.
- Production method: editable vector graphic.
- Target placement: unified architecture band.
- Target dimensions: 34 × 5.5 in.
- Export: SVG/PDF plus editable source.
- Labels: Temple IMU → BLE Stream → Motion Analysis → Running Metrics → Live Coaching UI.
- Secondary labels: parsing/buffering, filtering/windows, feature extraction, cadence/speed/step length.
- Caveat: use State A unless live ML integration is confirmed.
- Difficulty: medium.
- Human review: required.
- Acceptance: understandable in 5 seconds, no source-code-level detail.

### `GRAPHIC_TEMPLE_IMU_COORDINATE_FRAME`

- Purpose: explain sensor placement and worn-device axes.
- Message: “The glasses measure head motion along lateral, forward, and vertical axes.”
- Source: ML docs and prototype photo/silhouette.
- Production method: editable vector over a real photo crop or clean glasses silhouette.
- Target placement: technical middle row, left panel.
- Target dimensions: 10.8 × 9.25 in including caption.
- Export: SVG/PDF.
- Labels: X = lateral, Y = forward, Z = vertical.
- Optional rotation labels: Gyro X = nodding, Gyro Y = side-tilt, Gyro Z = turning.
- Caveat: gyroscope measures rotation about each axis.
- Difficulty: medium.
- Human review: required.
- Acceptance: axis directions are obvious and match the worn-device frame.

### `GRAPHIC_SIGNAL_TO_METRIC_WAVEFORM`

- Purpose: show how raw IMU signal becomes useful metrics.
- Message: “Vertical head acceleration is filtered into gait waveforms used for cadence and features.”
- Source: ML repository.
- Production method: regenerate from representative approved window, then simplify.
- Target placement: technical middle row, center panel.
- Target dimensions: 11.4 × 9.25 in including caption.
- Export: SVG/PDF preferred; high-resolution PNG acceptable.
- Resolution: 300 dpi at print size if raster.
- Labels: raw vertical acceleration, filtered gait waveform, cadence frequency, impact events, engineered metrics.
- Caveat: representative window, not universal waveform.
- Difficulty: medium.
- Human review: required.
- Acceptance: non-ML viewer understands raw signal → metrics.

### `GRAPHIC_CADENCE_INSUFFICIENT_SUBJ3_SUBJ4`

- Purpose: show why cadence-only speed estimation is limited.
- Message: “Subject 4 increased treadmill speed while cadence stayed nearly constant.”
- Source: ML repository.
- Production method: regenerate simplified comparison from existing data/figure.
- Target placement: technical middle row, right panel.
- Target dimensions: 10.8 × 9.25 in including caption.
- Export: SVG/PDF.
- Labels: Subject 3 cadence rises with speed; Subject 4 cadence plateaus around 165–168 spm.
- Caveat: subject-specific observation, not a universal physiology claim.
- Difficulty: medium.
- Human review: required.
- Acceptance: viewer immediately sees “cadence alone is insufficient.”

### `GRAPHIC_IMPACT_MORPHOLOGY_SHARPNESS`

- Purpose: explain the key morphology insight.
- Message: “The shape of the vertical head-motion pulse changes with speed.”
- Source: ML repository.
- Production method: regenerate lower/higher speed vertical waveform comparison and simplify.
- Target placement: validation row, left block.
- Target dimensions: approximately 11.3 × 8.75 in.
- Export: SVG/PDF.
- Labels: lower speed broader pulse, higher speed sharper pulse, Vertical Peak Sharpness.
- Caveat: do not claim universal model improvement.
- Difficulty: medium/high.
- Human review: required.
- Acceptance: viewer understands “shape matters” without knowing Random Forests.

### `GRAPHIC_VALIDATION_ACTUAL_VS_PREDICTED`

- Purpose: primary proof that speed estimation works.
- Message: “Predicted speed closely tracks held-out treadmill speed.”
- Source: ML repository.
- Production method: regenerate simplified benchmark trace.
- Target placement: validation row, right block.
- Target dimensions: approximately 22.2 × 8.75 in.
- Export: SVG/PDF preferred.
- Resolution: 300 dpi at print size if raster.
- Labels: actual treadmill speed, Random Forest prediction, speed in mph, held-out Subject 1 benchmark.
- Annotations: MAE 0.163 mph, RMSE 0.192 mph, R² 0.991.
- Caveat: must say “Subject 1 held-out benchmark.”
- Difficulty: medium.
- Human review: required.
- Acceptance: clean single validation story with benchmark-matched values.

### Headline metric badges

- Purpose: give instant quantitative credibility.
- Message: “The system is real-time and benchmarked.”
- Source: ML benchmark report/metadata and project pipeline.
- Production method: editable vector badge cluster.
- Target placement: headline metric cluster.
- Target dimensions: 34 × 3 in.
- Export: SVG/PDF.
- Primary badge: `0.163 mph MAE` / `Subject 1 held-out benchmark`.
- Secondary badges: `200 Hz IMU stream`, `5 s analysis window`, `2.5 s update interval`, `19 engineered IMU features`.
- Caveat: RMSE and R² belong in the validation panel, not as equal headline badges.
- Difficulty: low.
- Human review: required.
- Acceptance: primary badge and qualifier readable from 4–5 metres.

### Footer assets

- Purpose: close with credibility, acknowledgement, and next path.
- Message: “This is a sponsored SFU capstone project with a clear roadmap.”
- Source: manual information and official branding.
- Production method: editable vector/text block plus QR.
- Target placement: footer.
- Target dimensions: 34 × 5 in.
- Export: SVG/PDF; QR as SVG preferred.
- Labels: future path, team, supervisors, FORM acknowledgement, SFU branding, QR destination.
- Caveat: do not cram screenshots into footer.
- Difficulty: low/medium.
- Human review: required.
- Acceptance: QR scans reliably; sponsor/SFU info legible and professional.

## Blocked assets

- `SCREENSHOT_LIVE_WORKOUT_UI`: partially blocked if the poster must claim State B.
- `GRAPHIC_SYSTEM_PIPELINE`: wording depends on State A versus State B.
- `SCREENSHOT_WORKOUT_SUMMARY_OPTIONAL`: blocked until a visually strong summary state exists.
- `LOGO_SFU`, `LOGO_FORM`, `QR_PROJECT_OR_DEMO`, and `FOOTER_TEAM_AND_ACKNOWLEDGEMENTS`: require final official sources/details.

## Immediately producible assets

- Prototype photography
- Metric badges
- Benchmark validation graphic
- System pipeline using State A
- Coordinate-frame graphic
- Signal-to-metric waveform
- Cadence-insufficient comparison
- Impact morphology graphic

## Photography checklist

- Use real prototype, not a render.
- Use clean neutral background.
- Use soft side lighting.
- Capture 3/4 front, side temple, and worn/treadmill-context angles.
- Keep temple sensor/electronics visible.
- Leave negative space for annotations.
- Capture at highest available resolution.
- Avoid clutter unless intentionally showing prototype authenticity.
- Review before editing.

## UI screenshot checklist

- Capture the main live workout screen.
- Use a controlled demo state if live data is unavailable.
- Prefer mobile/tall viewport.
- Show cadence, speed, step length estimate, distance, elapsed time, and recording state.
- Use mph if supported cleanly.
- Correct “Stride Length” to “Step Length” before capture if possible.
- If not corrected, caption the screenshot as estimated distance per step.
- Do not show browser chrome or debug panels in the hero screenshot.

## Repository-derived graphics checklist

ML repository source areas:

- Benchmark report and metadata
- Benchmark predictions and metrics
- Existing validation figures for reference
- Subject 3 vs Subject 4 cadence comparison
- Feature extraction and windowing code
- Coordinate-frame docs

UI repository source areas:

- Live UI components
- Workout summary components
- Backend API/state
- BLE parser/client/buffer
- Cadence estimation

## Final acceptance gate before layout

- Real prototype photo selected and approved.
- Live UI screenshot selected and terminology checked.
- ML integration wording selected as State A or State B.
- Benchmark badge visibly qualified.
- RMSE/R² placed with validation.
- System pipeline simplified to five stages.
- Coordinate-frame graphic uses X lateral, Y forward, Z vertical.
- Step-length terminology resolved.
- Validation plot regenerated as a simplified single poster-native figure.
- Cadence comparison simplified and qualified.
- Morphology illustration explains shape without overclaiming.
- Footer has final team/sponsor/supervisor/QR details.
- No separate BLE diagram, ML workflow, v1→v4 block, or full feature-importance chart has returned.
