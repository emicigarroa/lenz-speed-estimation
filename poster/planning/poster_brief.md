# Poster brief

## Selected concept

Concept 1, Integrated Product-to-Validation Story, is selected. Concepts 2 and 3 are discontinued.

## Title

Smart Glasses for Real-Time Run Coaching

## Subtitle

A temple-mounted IMU platform for estimating cadence, speed, and gait metrics during treadmill running

## Value proposition

Team LENZ built a working smart-glasses prototype that streams head-mounted motion data, extracts gait features in real time, and validates machine-learning speed estimation for live run coaching.

## Audience

- Engineering students
- Professors
- Industry sponsors
- Non-ML viewers
- Passersby spending 20–60 seconds at the poster

## Desired viewer reaction

The viewer should immediately understand that Team LENZ built a real smart-glasses platform capable of estimating running metrics in real time, then discover the technical signal-processing and ML work on closer inspection.

## Design philosophy

The poster is a technical-product hybrid: authentic prototype and UI first, engineering proof second. It should feel polished and physical, not like a collection of notebook plots.

## 20-second takeaway

These glasses sense how you run, estimate key running metrics, and display coaching feedback through a real-time workout interface.

## Technical takeaway

Cadence alone does not fully explain running speed; vertical acceleration intensity and impact-pulse morphology provide additional speed information.

## Honest limitation

Validated primarily under controlled treadmill conditions; broader live integration testing, more subjects, and outdoor running validation are needed before deployment.

## Body-word target

Approximately 250–350 body words, excluding titles, short labels, badge text, captions, team names, and QR labels.

## Design principles

- Use authentic prototype photography and real UI screenshots.
- Use one unified system pipeline.
- Prioritize one benchmark badge and one validation plot.
- Keep captions short and readable.
- Regenerate dense repository figures into poster-native simplified graphics.
- Preserve benchmark qualifications visibly.

## Content that should not appear

- Separate large BLE diagram
- Separate large ML workflow diagram
- Dedicated v1→v4 history graphic
- Full feature-importance chart
- Trim diagnostics
- Raw manifest tables
- Terminal/test output
- Source-code screenshots
- Oracle-regime exploratory plots

## Benchmark versus deployment distinction

The Subject 1 benchmark artifact preserves the held-out validation result and may be cited with the benchmark qualifier. The deployment artifact is prepared for future live use but should not inherit the independent held-out benchmark claim because it may include recordings used for validation in the benchmark setting.

## ML wording states

- State A: “Validated personalized ML speed estimator prepared for live deployment.”
- State B: “Personalized ML speed estimation integrated into the live coaching UI.”

Use State A unless live ML integration and hardware testing are confirmed.

## Step-length terminology

Use “Step Length Estimate.” Because cadence is measured in total steps per minute, the distance term used with cadence is distance per step. If a UI screenshot still says “Stride Length,” clarify that it represents estimated distance per step.

## Authentic-image policy

The hero visual must prioritize a real photograph of the actual prototype and a real UI screenshot. Do not depend on an AI-generated or generic glasses render.
