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
- Eighteen model features: five per-signal z-scores, five rolling-mean z-scores, five one-step differences, and three cross-sensor summary scores.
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

**Do not copy the committed `data/data.csv` into the repository root.** That file was generated with an older seed and does not match the live simulator's per-universe positions and baselines.

The model reads only the root-level `data.csv` (which is ignored by Git). On a fresh setup, leave that file absent: when `models.py` first trains, it calls `simulator.generate_csv()` to generate 18,000 rows (30 universes x 600 ticks) using the same universe layout and baselines as the live simulator. The random noise uses a separate seed.

If you previously trained from the old root-level CSV, delete both `data.csv` and `models/iforest.joblib` before restarting, so the model is retrained from matching data.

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

## Conflicting and corrupted telemetry adaptation

The live pipeline now creates three independent monitoring-feed observations
around each simulator reading. It uses per-sensor median fusion before ML
scoring, so one extreme feed cannot dominate the fused value. A feed is marked
unreliable when its largest standardized deviation from the cross-feed median
exceeds 3.5 normal sensor scales. The dashboard shows source agreement,
highlights affected universes, and raises Telemetry Integrity alerts separately
from genuine anomaly and collision alerts.

Use the **Corrupt Feed** control (or press F) to inject an eight-sigma fault
into FEED-C for the selected universe for 15 ticks. The other two feeds retain
the underlying signal; median fusion rejects the outlier and the alert reports
the disagreement. Use **Inject Anomaly** to demonstrate a genuine change that
is shared by all feeds: agreement stays high while the fused telemetry becomes
abnormal. This makes the distinction between unreliable measurement and
genuine system instability visible in the same demo.

## Automatic and manual unreliable-feed handling

Each universe is observed through three simulated telemetry feeds. The fusion
layer uses per-sensor median fusion and flags a feed when its disagreement with
the cross-feed median exceeds 3.5 normal sensor-standard units.

Automatic single-feed faults are enabled by default and occur at randomized
intervals of 20–30 simulation ticks. Once detected, a faulty feed remains
flagged and its outlier reading is rejected until an operator repairs it.
Set `STARK_AUTO_CORRUPTION=0` to disable automatic fault injection for
deterministic tests or a quiet run.

The dashboard's **Possible Unreliable Readings** panel lists affected universes.
Select a listed universe and choose **Repair Feed** (or press R) to clear only
the faulty telemetry source. The separate **Stabilize** action remains for
physical simulated instability. **Corrupt Feed** (F) is retained for deliberate
manual demonstrations.
