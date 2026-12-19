"""
evaluate.py - B owns this.
Runs a fresh simulation with scripted collisions, scores every tick with the real
models.score_tick and collision.assess_risk, and prints metrics for the slide.

Usage:  python evaluate.py                      (uses collision.py)
        python evaluate.py collision_merged     (uses another file, name without .py)
"""
import sys
import importlib
import numpy as np
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score)
from simulator import Simulator
import models

collision = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "collision")

EVAL_SEED = 123        # different noise and random events from the training data
N_TICKS = 600
WARMUP = 10            # ignore the first ticks while the rolling windows fill up
N_COLLISIONS = 5
SPREAD_DELAY = 3       # simulator spreads a collision to neighbours 3 ticks after the trigger
WINDOW_AFTER = 10      # an alert counts for a collision if it appears within this many ticks
THRESHOLD = 0.5        # anomaly score above this = "flagged"
WARNING_PLUS = ("Warning", "Critical")
GRACE = 5              # = feature window: the scorer needs ~5 ticks to "forget" a finished anomaly


def run_simulation():
    # Simulator(seed=42) has the same universe positions as the one collision.py builds
    # its graph from; only the noise and random events are re-seeded.
    sim = Simulator(seed=42, random_events=True)
    sim.rng = np.random.default_rng(EVAL_SEED)

    pick = np.random.default_rng(EVAL_SEED)
    candidates = [u for u in sim.ids if len(sim.get_neighbors(u)) >= 3]
    targets = [str(u) for u in pick.choice(candidates, N_COLLISIONS, replace=False)]
    schedule = {100 * (i + 1): targets[i] for i in range(N_COLLISIONS)}   # tick -> universe

    log = []   # one entry per tick
    for _ in range(N_TICKS):
        if sim.t in schedule:
            sim.trigger_collision(schedule[sim.t])
        readings = sim.next_tick()
        scores = models.score_tick(readings)
        alerts = collision.assess_risk(scores)["alerts"]
        log.append({"t": sim.t, "scores": scores, "alerts": alerts, "labels": sim.get_labels()})
    return sim, log


def detection_metrics(log):
    y_true, y_score = [], []
    for entry in log:
        if entry["t"] <= WARMUP:
            continue
        for uid, s in entry["scores"].items():
            y_true.append(entry["labels"][uid])
            y_score.append(s["anomaly"])
    y_true, y_score = np.array(y_true), np.array(y_score)

    sweep = []
    for th in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        pred = (y_score > th).astype(int)
        sweep.append((th, precision_score(y_true, pred, zero_division=0),
                      recall_score(y_true, pred, zero_division=0),
                      f1_score(y_true, pred, zero_division=0)))
    return {
        "sweep": sweep,
        "auc": roc_auc_score(y_true, y_score),
        "ap": average_precision_score(y_true, y_score),
        "n_rows": len(y_true), "n_pos": int(y_true.sum()),
    }


def collision_metrics(sim, log):
    by_tick = {e["t"]: e for e in log}
    rows = []
    for uid, T in sim.collisions:
        spread_tick = T + SPREAD_DELAY            # tick the neighbours really turn anomalous
        window = range(T + 1, T + 1 + WINDOW_AFTER)

        first_alert = None       # first Warning+ alert that involves the epicentre
        first_any = None         # first alert of any severity (Watch+) involving it
        for t in window:
            for a in by_tick[t]["alerts"]:
                if uid in a["pair"]:
                    first_any = t if first_any is None else first_any
                    if a["severity"] in WARNING_PLUS and first_alert is None:
                        first_alert = t
        epicentre = next((t for t in window if by_tick[t]["scores"][uid]["anomaly"] > THRESHOLD), None)
        rows.append({
            "uid": uid, "T": T,
            "caught": first_alert is not None,
            "lead": spread_tick - first_alert if first_alert is not None else None,
            "watch_delay": first_any - T if first_any is not None else None,
            "epicentre_delay": epicentre - T if epicentre is not None else None,
        })
    return rows


def false_alarms(log):
    """Warning+ alerts where neither universe in the pair is truly anomalous.
    Split into recovery lag (an anomaly ended within the last GRACE ticks, so the
    rolling window and smoothing are still catching up) and real false alarms."""
    last_anomalous = {}   # universe -> last tick it was truly anomalous
    false_alarm = lag = 0
    ticks = 0
    for e in log:
        for u, label in e["labels"].items():
            if label:
                last_anomalous[u] = e["t"]
        if e["t"] <= WARMUP:
            continue
        ticks += 1
        for a in e["alerts"]:
            if a["severity"] in WARNING_PLUS and not any(e["labels"][u] for u in a["pair"]):
                since = min(e["t"] - last_anomalous.get(u, -999) for u in a["pair"])
                if since <= GRACE:
                    lag += 1
                else:
                    false_alarm += 1
    return false_alarm, lag, ticks


def mean_or_na(values):
    values = [v for v in values if v is not None]
    return f"{np.mean(values):.1f}" if values else "n/a"


if __name__ == "__main__":
    sim, log = run_simulation()
    det = detection_metrics(log)
    col = collision_metrics(sim, log)
    fa, lag, n_ticks = false_alarms(log)

    print(f"\nEvaluation: {N_TICKS} ticks, 30 universes, {len(col)} scripted collisions, "
          f"{det['n_pos']} anomalous readings out of {det['n_rows']} "
          f"({100 * det['n_pos'] / det['n_rows']:.1f}%)\n")

    print("ANOMALY DETECTION (per reading, against simulator ground truth)")
    print("| Threshold | Precision | Recall | F1   |")
    print("|-----------|-----------|--------|------|")
    for th, p, r, f in det["sweep"]:
        mark = "  <- default" if th == THRESHOLD else ""
        print(f"| {th:<9.1f} | {p:<9.2f} | {r:<6.2f} | {f:<4.2f} |{mark}")
    print(f"\nROC-AUC = {det['auc']:.3f}   Average precision = {det['ap']:.3f}\n")

    print("COLLISION EARLY WARNING (alerts involving the epicentre universe)")
    print("| Collision | Warning+ alert | Lead time (ticks) | First Watch+ (ticks after) | Epicentre flagged (ticks after) |")
    print("|-----------|----------------|-------------------|----------------------------|---------------------------------|")
    for r in col:
        lead = "-" if r["lead"] is None else f"{r['lead']:+d}"
        wd = "-" if r["watch_delay"] is None else r["watch_delay"]
        ed = "-" if r["epicentre_delay"] is None else r["epicentre_delay"]
        print(f"| {r['uid']} @t={r['T']:<4} | {'yes' if r['caught'] else 'NO':<14} | {lead:<17} | {wd!s:<26} | {ed!s:<31} |")
    caught = sum(r["caught"] for r in col)
    print(f"\nCollisions caught (Warning+ within {WINDOW_AFTER} ticks): {caught}/{len(col)}")
    print(f"Mean lead time: {mean_or_na([r['lead'] for r in col])} ticks "
          f"(positive = warned before the neighbours turned anomalous)")
    print(f"Mean epicentre detection delay: {mean_or_na([r['epicentre_delay'] for r in col])} ticks")
    print(f"False-alarm Warning+ alerts (no anomaly in the last {GRACE} ticks): {fa} over {n_ticks} ticks "
          f"({100 * fa / n_ticks:.1f} per 100 ticks)")
    print(f"Recovery-lag Warning+ alerts (anomaly ended <= {GRACE} ticks earlier): {lag}\n")
