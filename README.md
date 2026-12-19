# Stark Protocol — Reality Under Threat

A hackathon proof of concept for monitoring simulated universes, detecting anomalies, estimating collision risk, and supporting prevention.

## Shared technical contract

- 30 universes.
- Five telemetry fields: energy, flux, curvature, entropy, boundary.
- Neighbour radius: 3.0 simulation units.
- Severity tiers: Normal, Watch, Warning, Critical.
- Simulator: \`next_tick() -> list[dict]\`.
- ML: \`score_tick(readings) -> {uid: {stability, anomaly}}\`.
- Collision module: \`assess_risk(scores)\` and \`apply_stabilizer(uid)\`.

Keep these shared interfaces stable so the four team workstreams integrate cleanly.

## ML implementation

The current teammate implementation provides:

- Robust median/MAD scaling for the five telemetry signals.
- Fifteen model features: five per-signal z-scores, five rolling-mean z-scores, and five one-step differences.
- One shared \`FeatureBuilder\` implementation for both training and live scoring.
- Isolation Forest trained without using labels as fitting targets.
- A separate calibration step maps anomaly scores into the 0–1 range.
- An exponential moving average smooths stability scores.
- The model is automatically trained from \`data.csv\` and saved to \`models/iforest.joblib\`.

## Setup

Python 3.10 or newer is recommended.

Activate the project's Python environment, then install dependencies:

\`\`\`powershell
python -m pip install -r requirements.txt
\`\`\`

Place the team's supplied \`data.csv\` in the repository root (next to \`models.py\`). The CSV contains 18,000 labelled rows: 30 universes x 600 ticks. It is kept out of Git by \`.gitignore\`.

If \`data.csv\` is absent, \`models.py\` calls the simulator's \`generate_csv()\` function to create a fallback dataset. For the team's intended run, keep the original CSV in the repository root.

## Collision early warning

The collision module combines the existing two-universe risk score with a
short-horizon propagation warning. The additional warning activates when one
universe's instability rises sharply while a connected neighbour remains
materially more stable. It uses current and previous telemetry scores, not
simulator labels or future event information. Predictive warnings are capped
at **Warning**; **Critical** still requires the original pair-risk calculation.

## Tests

\`\`\`powershell
python -m unittest discover -s tests -v
\`\`\`

## Run model evaluation

\`\`\`powershell
python evaluate.py
\`\`\`

The evaluation reports threshold-sweep precision, recall and F1; ROC-AUC and average precision; collision warning lead time; and false alarms versus recovery-lag alerts.

## Team ownership

- A: \`simulator.py\` and synthetic telemetry.
- B: \`features.py\`, \`models.py\`, \`evaluate.py\`.
- C: \`collision.py\`.
- D: \`main.py\`, \`static/index.html\`.

The shared files in \`schemas.py\` define the interface contract. Announce changes before modifying them.
