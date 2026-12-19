"""D: FastAPI backend. Runs the tick loop, calls A -> B -> C each tick, pushes the result over /ws.

Start:  uvicorn main:app --reload
If simulator.py / models.py / collision.py aren't there yet (or crash), the stand-ins in stubs/ are used.
"""
import asyncio
import importlib
import logging
import os
import random
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import briefing
from schemas import FEATURES, CollisionRequest, rank, severity_for
from stubs import ml as stub_ml
from stubs import risk as stub_risk
from stubs import sim as stub_sim
from topology import TOPOLOGY

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("stark")

BASE = Path(__file__).parent
TICK_SECONDS = float(os.getenv("TICK_SECONDS", "1.0"))
HISTORY = 120
RESOLVE_AFTER = 3        # ticks a pair has to stay quiet before we call it resolved
MAX_ERRORS = 3           # consecutive failures before a live module is swapped for its stub


# ---------------------------------------------------------------- pipeline stages

class Stage:
    """One teammate's module. Uses the real one when it imports cleanly, otherwise the stub."""

    def __init__(self, label, module, stub, required):
        self.label, self.module_name, self.stub = label, module, stub
        self.mod, self.source, self.note, self.errors = stub, "stub", "", 0
        try:
            m = importlib.import_module(module)
        except ModuleNotFoundError as e:
            self.note = "not found" if e.name == module else f"import failed: {e!r}"
            return
        except Exception as e:
            self.note = f"import failed: {e!r}"
            return
        missing = [r for r in required if not hasattr(m, r)]
        if missing:
            self.note = "missing " + ", ".join(missing)
            return
        self.mod, self.source = m, "live"

    def call(self, fn, *args):
        try:
            out = getattr(self.mod, fn)(*args)
            self.errors = 0
            return out
        except Exception as e:
            if self.mod is self.stub:
                raise
            self.errors += 1
            log.warning("%s.%s failed (%d/%d): %r", self.module_name, fn, self.errors, MAX_ERRORS, e)
            if self.errors >= MAX_ERRORS:
                self.mod, self.source = self.stub, "stub"
                self.note = f"dropped to stub after errors: {e!r}"
                log.error("%s replaced by stub", self.module_name)
            return getattr(self.stub, fn)(*args)

    def maybe(self, fn, *args):
        f = getattr(self.mod, fn, None)
        return f(*args) if f else None

    def info(self):
        return {"stage": self.label, "module": self.module_name, "source": self.source, "note": self.note}


sim = Stage("simulator", "simulator", stub_sim, ["next_tick", "trigger_collision"])
ml = Stage("anomaly", "models", stub_ml, ["score_tick"])
risk = Stage("collision", "collision", stub_risk, ["assess_risk", "apply_stabilizer"])
for s in (sim, ml, risk):
    log.info("%-9s -> %s %s", s.label, s.source, f"({s.note})" if s.note else "")


# ---------------------------------------------------------------- state

class State:
    def __init__(self):
        self.t = 0
        self.frame = None
        self.events = deque(maxlen=200)
        self.hist = {u: deque(maxlen=HISTORY) for u in TOPOLOGY.ids}
        self.series = deque(maxlen=HISTORY)
        self.known = {}          # pair key -> {"sev": str, "quiet": int}
        self.event_id = 0

    def add_event(self, **kw):
        self.event_id += 1
        ev = {"id": self.event_id, "t": self.t, "wall": time.strftime("%H:%M:%S"), **kw}
        self.events.append(ev)
        return ev


state = State()
started = time.time()


class Hub:
    def __init__(self):
        self.clients = set()

    async def broadcast(self, payload):
        dead = []
        for ws in list(self.clients):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)


hub = Hub()


def step():
    st = state
    st.t += 1
    readings = sim.call("next_tick")
    scores = ml.call("score_tick", readings)
    alerts = risk.call("assess_risk", scores).get("alerts", [])

    pairs, per_uid = [], {u: {} for u in TOPOLOGY.ids}
    for al in alerts:
        a, b = al["pair"]
        r = float(al["risk"])
        sev = al.get("severity") or severity_for(r)
        msg = briefing.compose({"pair": [a, b], "risk": r, "severity": sev}, scores)
        pairs.append({"a": a, "b": b, "risk": round(r, 3), "severity": sev, "message": msg})
        if a in per_uid:
            per_uid[a][b] = round(r, 3)
        if b in per_uid:
            per_uid[b][a] = round(r, 3)
    pairs.sort(key=lambda p: -p["risk"])

    # a Watch next to a universe that is already Warning/Critical is just fallout, keep it out of the feed
    hot = {u for p in pairs if rank(p["severity"]) >= 2 for u in (p["a"], p["b"])}

    new_events = []
    seen = set()
    for p in pairs:
        key = f"{p['a']}|{p['b']}"
        seen.add(key)
        prev = st.known.get(key)
        fallout = p["severity"] == "Watch" and (p["a"] in hot or p["b"] in hot)
        announced = bool(prev and prev["announced"])
        if not fallout and (prev is None or not announced or rank(p["severity"]) > rank(prev["sev"])):
            new_events.append(st.add_event(kind="alert", severity=p["severity"], pair=[p["a"], p["b"]],
                                           risk=p["risk"], message=p["message"]))
            announced = True
        # keep the current level, so if it falls and climbs again it alerts again
        st.known[key] = {"sev": p["severity"], "quiet": 0, "announced": announced}
    resolved = []
    for key in list(st.known):
        if key in seen:
            continue
        st.known[key]["quiet"] += 1
        if st.known[key]["quiet"] >= RESOLVE_AFTER:
            was_announced = st.known.pop(key)["announced"]
            if was_announced:
                resolved.append(key.split("|"))
    if resolved:
        # one line per tick, not one per link
        if len(resolved) == 1:
            a, b = resolved[0]
            text = f"{a} / {b} link is back inside tolerance."
        else:
            names = sorted({u for pair in resolved for u in pair})
            text = f"{len(resolved)} links back inside tolerance ({', '.join(names)})."
        new_events.append(st.add_event(kind="resolved", severity="Clear", pair=resolved[0] if len(resolved) == 1 else names,
                                       risk=0, message=text))

    by_id = {r["universe_id"]: r for r in readings}
    universes = []
    for u in TOPOLOGY.ids:
        sc = scores.get(u, {"stability": 100.0, "anomaly": 0.0})
        worst = max((p["severity"] for p in pairs if u in (p["a"], p["b"])), key=rank, default="Nominal")
        row = by_id.get(u, {})
        universes.append({
            "universe_id": u,
            "stability_score": round(sc["stability"], 1),
            "anomaly_score": round(sc["anomaly"], 3),
            "collision_risk": per_uid[u],
            "severity": worst,
            "readings": {f: row.get(f) for f in FEATURES},
        })
        st.hist[u].append(round(sc["stability"], 1))

    mean_stab = round(sum(x["stability_score"] for x in universes) / len(universes), 1)
    peak = pairs[0]["risk"] if pairs else 0.0
    st.series.append({"t": st.t, "mean": mean_stab, "risk": peak})

    st.frame = {"type": "tick", "t": st.t, "universes": universes, "pairs": pairs,
                "mean_stability": mean_stab, "peak_risk": peak, "events": new_events}
    return st.frame


async def ticker():
    while True:
        t0 = time.monotonic()
        try:
            await hub.broadcast(step())
        except Exception:
            log.exception("tick failed")
        await asyncio.sleep(max(0.0, TICK_SECONDS - (time.monotonic() - t0)))


@asynccontextmanager
async def lifespan(_app):
    task = asyncio.create_task(ticker())
    yield
    task.cancel()


app = FastAPI(title="Stark Protocol monitor", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


# ---------------------------------------------------------------- helpers

def status():
    return {
        "uptime": int(time.time() - started),
        "tick_seconds": TICK_SECONDS,
        "clients": len(hub.clients),
        "stages": [s.info() for s in (sim, ml, risk)],
    }


_eval = None


def metrics():
    """B's evaluate.py can expose get_metrics() -> dict. Nothing is invented here."""
    global _eval
    try:
        if _eval is None:
            _eval = importlib.import_module("evaluate")
        fn = getattr(_eval, "get_metrics", None)
        return fn() if fn else None
    except ModuleNotFoundError:
        return None
    except Exception as e:
        log.warning("evaluate.get_metrics failed: %r", e)
        return None


def check_uid(uid: str):
    if uid not in TOPOLOGY.neighbors:
        raise HTTPException(404, f"unknown universe {uid}")


# ---------------------------------------------------------------- http

@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/universes")
def universes():
    return state.frame["universes"] if state.frame else []


@app.get("/alerts")
def alerts():
    return {
        "active": state.frame["pairs"] if state.frame else [],
        "recent": [e for e in reversed(state.events) if e["kind"] != "action"][:50],
    }


@app.get("/topology")
def topology():
    return {"ids": TOPOLOGY.ids, "pos": TOPOLOGY.pos, "edges": TOPOLOGY.edges}


@app.get("/status")
def get_status():
    return status()


@app.get("/metrics")
def get_metrics():
    return {"metrics": metrics()}


@app.post("/simulate/collision")
async def simulate_collision(body: CollisionRequest | None = None):
    uid = body.universe_id if body else None
    if uid is None:
        calm = [u["universe_id"] for u in (state.frame or {}).get("universes", []) if u["stability_score"] > 80]
        uid = random.choice(calm or TOPOLOGY.ids)
    check_uid(uid)
    sim.call("trigger_collision", uid)
    ev = state.add_event(kind="action", severity="Action", action="collision", pair=[uid], risk=0,
                         message=f"Collision injected on {uid}.")
    await hub.broadcast({"type": "events", "events": [ev]})
    return {"ok": True, "universe_id": uid}


@app.post("/stabilize/{uid}")
async def stabilize(uid: str):
    check_uid(uid)
    risk.call("apply_stabilizer", uid)
    sim.maybe("stabilize", uid)
    ev = state.add_event(kind="action", severity="Action", action="stabilize", pair=[uid], risk=0,
                         message=f"Stabilizer deployed on {uid}.")
    await hub.broadcast({"type": "events", "events": [ev]})
    return {"ok": True, "universe_id": uid}


@app.post("/reset")
async def reset():
    for s in (sim, ml, risk):
        s.maybe("reset")
    global state
    state = State()
    await hub.broadcast({"type": "reset"})
    await hub.broadcast(await _init_payload())
    return {"ok": True}


# ---------------------------------------------------------------- websocket

async def _init_payload():
    return {
        "type": "init",
        "topology": {"ids": TOPOLOGY.ids, "pos": TOPOLOGY.pos, "edges": TOPOLOGY.edges},
        "frame": state.frame,
        "hist": {u: list(v) for u, v in state.hist.items()},
        "series": list(state.series),
        "events": list(state.events),
        "status": status(),
    }


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    hub.clients.add(ws)
    try:
        await ws.send_json(await _init_payload())
        while True:
            await ws.receive_text()      # nothing expected from the client, this just notices disconnects
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        hub.clients.discard(ws)
