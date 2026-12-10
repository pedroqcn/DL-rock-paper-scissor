
# Summarize the live webcam trials, run with: python -m eval.live_trials results/live_trials.csv

import sys

import numpy as np
import pandas as pd


def summarize_trials(path):
    df = pd.read_csv(path)
    rows = []
    for cond, g in df.groupby("condition", sort=False):
        rows.append({
            "condition": cond,
            "trials": len(g),
            "accuracy": g["correct"].mean(),
            "median_ms": float(np.median(g["latency_ms"])),
            "p95_ms": float(np.percentile(g["latency_ms"], 95)),
        })
    rows.append({
        "condition": "all",
        "trials": len(df),
        "accuracy": df["correct"].mean(),
        "median_ms": float(np.median(df["latency_ms"])),
        "p95_ms": float(np.percentile(df["latency_ms"], 95)),
    })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    table = summarize_trials(sys.argv[1] if len(sys.argv) > 1 else "results/live_trials.csv")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
