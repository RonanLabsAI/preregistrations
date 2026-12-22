"""Frozen decision rule. Usage: analyze.py A|B results.json

results.json: {"prose": [[champion, candidate], ...], "csv": [...],
"ttft": [champion_median_s, candidate_median_s], "queue": [26, 26, 26]}
Throughputs are output tok/s for one server start, listed in run order.
"""

import json
import math
import statistics as st
import sys

T975_DF5 = 2.570582


def ratio(pairs):
    if len(pairs) != 6:
        raise ValueError("Expected six pairs")
    logs = [math.log(b / a) for a, b in pairs]
    mean, half = st.mean(logs), T975_DF5 * st.stdev(logs) / math.sqrt(6)
    champion = [a for a, _ in pairs]
    return {
        "ratio": math.exp(mean),
        "low": math.exp(mean - half),
        "high": math.exp(mean + half),
        "champion_cv": st.stdev(champion) / st.mean(champion),
    }


def decide(kind, data):
    work = {name: ratio(data[name]) for name in ("prose", "csv")}
    guards = (
        all(w["champion_cv"] <= 0.015 for w in work.values())
        and data["ttft"][1] <= 1.10 * data["ttft"][0]
        and len(data["queue"]) == 3
        and all(score == 26 for score in data["queue"])
    )
    real = guards and all(w["low"] > 1.0 for w in work.values())
    large = real and all(w["ratio"] >= 1.05 for w in work.values())
    if kind == "A":
        verdict = "promote" if large else "real-below-bar" if real else "null"
    elif kind == "B":
        verdict = "advance-to-quality-study" if large else "null"
    else:
        raise ValueError("Class must be A or B")
    return {"class": kind, "verdict": verdict, "guards_pass": guards, **work}


if __name__ == "__main__":
    with open(sys.argv[2]) as f:
        print(json.dumps(decide(sys.argv[1], json.load(f)), indent=2))
