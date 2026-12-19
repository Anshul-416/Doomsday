# Stark Protocol: multiverse stability monitor

Part D (web): FastAPI backend + single-page dashboard.

## Run

    python -m venv venv
    venv\Scripts\activate          # Windows;  source venv/bin/activate on Linux/Mac
    pip install -r requirements.txt
    uvicorn main:app --reload

Open http://localhost:8000. `TICK_SECONDS=0.5 uvicorn main:app` speeds up the stream.

## How it plugs into the others

Every tick `main.py` calls, in order:

    readings = simulator.next_tick()          # A
    scores   = models.score_tick(readings)    # B
    alerts   = collision.assess_risk(scores)  # C

Shapes are in `schemas.py`. On startup it tries to import `simulator`, `models` and
`collision` from this folder. If a module is missing, lacks a required function, or throws
3 times in a row, the matching stand-in from `stubs/` is used instead, so the dashboard
never goes blank. `GET /status` (and the bottom-right panel) shows which side is live.

Functions the web layer expects:

| who | module        | needed                                            | optional                         |
|-----|---------------|---------------------------------------------------|----------------------------------|
| A   | simulator.py  | `next_tick()`, `trigger_collision(uid)`           | `stabilize(uid)`, `reset()`      |
| B   | models.py     | `score_tick(readings)`                            | `reset()`                        |
| C   | collision.py  | `assess_risk(scores)`, `apply_stabilizer(uid)`    | `reset()`                        |
| B   | evaluate.py   | -                                                 | `get_metrics() -> dict` for the metrics panel |

The metrics panel only shows what `get_metrics()` returns (precision, recall, lead time...).
Nothing is made up when it isn't there.

## Endpoints

    GET  /universes             latest per-universe scores, readings, pair risks
    GET  /alerts                active pair alerts + recent events
    GET  /topology              ids, positions, edges
    GET  /status  /metrics
    POST /simulate/collision    {"universe_id": "U-08"}  (body optional, random if empty)
    POST /stabilize/{uid}
    POST /reset
    WS   /ws                    init message, then one tick message per tick

## Demo script

1. Dashboard is green, ticks running.
2. Pick a universe (click a node), press **trigger collision** (key: `c`).
3. Score drops, neighbours turn amber/orange, edges light up, Warning then Critical in the feed.
4. Press **stabilize** (key: `s`). Risk falls, nodes recover.
5. Show the evaluation numbers from B.

## Layout

    main.py          backend, tick loop, websocket
    schemas.py       shared contract
    topology.py      fixed positions + neighbour graph (30 universes)
    briefing.py      alert text. swap compose() for an LLM call if there's time
    stubs/           stand-ins for A, B, C
    static/          index.html, style.css, app.js, vendor/vis-network.min.js (local, works offline)
