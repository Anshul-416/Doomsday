# Stark Protocol — Multiverse Stability Monitor

A hackathon proof of concept for monitoring simulated universes, detecting unstable behaviour, estimating collision risk between nearby universes, and raising alerts.

## What is implemented

- Deterministic simulator for 50 universes with five telemetry signals.
- A transparent 0–100 stability score.
- An Isolation Forest anomaly detector trained on simulated baseline telemetry.
- A proximity-based collision-risk model.
- FastAPI endpoints and a WebSocket stream.
- A browser dashboard with a live universe map, stability trend, alert feed, and anomaly-injection control.
- An evaluation script that compares model predictions with known synthetic anomalies.

**Important:** this is a synthetic simulation. The collision score is a proof-of-concept risk heuristic, not a validated physical prediction of real universes.

## Project structure

\`\`\`text
Doomsday/
├── schemas.py
├── simulator.py
├── features.py
├── models.py
├── collision.py
├── main.py
├── evaluate.py
├── requirements.txt
├── static/
│   └── index.html
├── data/
│   └── .gitkeep
└── tests/
    └── test_core.py
\`\`\`

## Setup

Python 3.10 or newer is recommended.

Create and activate a virtual environment, then install dependencies:

\`\`\`bash
python -m venv .venv
\`\`\`

Windows PowerShell:

\`\`\`powershell
.\\.venv\\Scripts\\Activate.ps1
\`\`\`

macOS / Linux:

\`\`\`bash
source .venv/bin/activate
\`\`\`

Install the requirements:

\`\`\`bash
python -m pip install -r requirements.txt
\`\`\`

## Run the application

From the repository root:

\`\`\`bash
uvicorn main:app --reload
\`\`\`

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

The dashboard connects to the WebSocket stream automatically. Use **Inject anomaly** to introduce a controlled disturbance into a selected universe and observe the stability, anomaly, and collision indicators respond.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | \`/api/health\` | Service health |
| GET | \`/api/snapshot\` | Latest full monitoring snapshot |
| GET | \`/api/universes\` | Latest universe readings and scores |
| GET | \`/api/alerts\` | Latest alert list |
| POST | \`/api/simulate/tick\` | Advance the simulation by one tick |
| POST | \`/api/simulate/inject/{universe_id}\` | Inject an anomaly for a few ticks |
| WS | \`/ws\` | Live snapshot stream |

## Evaluate the prototype

\`\`\`bash
python evaluate.py
\`\`\`

This creates \`data/generated_data.csv\` and prints precision, recall, and F1 for synthetic anomaly detection. The generated CSV is intentionally not committed.

## Run tests

\`\`\`bash
python -m unittest discover -s tests -v
\`\`\`

## Team workflow

Use one branch per contributor and merge through pull requests. Keep the field names in \`schemas.py\` stable; coordinate before changing the shared telemetry contract.
