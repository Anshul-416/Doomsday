# Stark Protocol — Reality Under Threat

A hackathon proof of concept for monitoring simulated universes, detecting anomalies, estimating collision risk, and supporting prevention.

## Shared technical contract

The repository follows the interface supplied for the team:

- 30 simulated universes.
- Telemetry fields: energy, flux, curvature, entropy, and boundary.
- Neighbour radius: 3.0 simulation units.
- Severity tiers: Normal, Watch, Warning, Critical.
- Simulator: next_tick() -> list of readings.
- ML: score_tick(readings) -> per-universe stability and anomaly scores.
- Collision module: assess_risk(scores) and apply_stabilizer(uid).

Keep these names and signatures stable so the four team workstreams integrate cleanly.

## Current implementation stage

The shared schemas and simulator have been restored to the supplied contract. The ML workstream now includes:

- Rolling mean and standard deviation over five ticks.
- Per-universe z-scores against its healthy baseline.
- One-step differences for all five telemetry signals.
- Incremental per-universe feature history using deques.
- Isolation Forest trained on uncontaminated healthy rolling-feature rows.
- Normalised anomaly score from 0 to 1.
- Exponential moving average for stability to reduce dashboard flicker.
- Automatic model training and saving when no compatible model artifact exists.

The collision, backend, dashboard, and end-to-end evaluation modules are the next integration stages. Do not use the earlier scaffold's main.py until those modules have been aligned to this contract.

## Setup

Python 3.10 or newer is recommended.

Create and activate a virtual environment:

\`\`\`powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
\`\`\`

Install dependencies:

\`\`\`powershell
python -m pip install -r requirements.txt
\`\`\`

## Training dataset

Use the team's supplied `data.csv` (18,000 labelled rows; 30 universes x 600 ticks). Place it in the repository root, beside `models.py`.

The model deliberately fails with a clear error if this CSV is missing. It will not silently train on a replacement dataset. The trained Joblib model is saved locally under `models/isolation_forest.joblib`; dataset and model files are ignored by Git.

## Test the current ML stage

\`\`\`powershell
python -m unittest discover -s tests -v
\`\`\`

To generate one live tick and score it:

\`\`\`powershell
python -c "from simulator import next_tick; from models import score_tick; print(score_tick(next_tick()))"
\`\`\`

## Team ownership

- A: simulator.py and synthetic telemetry.
- B: features.py, models.py, and evaluate.py.
- C: collision.py.
- D: main.py and static/index.html.

The shared files in schemas.py define the contract. Announce any changes before modifying it.
