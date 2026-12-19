"""Turns a pair alert into the line shown on the dashboard.
Template based for now. If there's time, compose() is the one function to swap for an LLM call."""


def compose(alert: dict, scores: dict) -> str:
    a, b = alert["pair"]
    risk = f"{alert['risk']:.0%}"
    sev = alert["severity"]
    # point at whichever side is worse off
    worse = a if scores[a]["stability"] <= scores[b]["stability"] else b

    if sev == "Critical":
        return (f"Boundary breach between {a} and {b} is imminent, collision risk {risk}. "
                f"Deploy a stabilizer on {worse} now.")
    if sev == "Warning":
        return (f"{worse} is losing coherence and sits inside the collision radius of "
                f"{b if worse == a else a}. Risk {risk}. Stabilizer recommended.")
    return f"Minor drift on the {a} / {b} link, risk {risk}. Keeping watch."
