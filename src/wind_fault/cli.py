"""CLI: generate data, train/evaluate models, save metrics + plots.

Usage: python -m wind_fault.cli --n 20000 --out results/
"""
from __future__ import annotations
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from .simulator import simulate_scada, power_curve
from .models import train_evaluate
import numpy as np

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    df = simulate_scada(n=args.n, seed=args.seed)
    df.to_csv(os.path.join(args.out, "scada_sample.csv"), index=False)
    res = train_evaluate(df, seed=args.seed)
    scores = res.pop("_test_scores")
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=2)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ok, bad = df[df.fault == 0], df[df.fault == 1]
    axes[0].scatter(ok.wind_speed_ms, ok.power_kw, s=3, alpha=.35, label="healthy")
    axes[0].scatter(bad.wind_speed_ms, bad.power_kw, s=3, alpha=.5, label="fault")
    ws = np.linspace(0, 26, 200)
    axes[0].plot(ws, power_curve(ws), "k--", lw=1.2, label="ideal curve")
    axes[0].set_xlabel("Wind speed (m/s)"); axes[0].set_ylabel("Power (kW)")
    axes[0].set_title("Simulated SCADA power curve"); axes[0].legend()
    fpr, tpr, _ = roc_curve(scores["y"], scores["mlp"])
    axes[1].plot(fpr, tpr, label=f"MLP AUC={res['mlp_classifier']['roc_auc']:.3f}")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set_xlabel("False positive rate"); axes[1].set_ylabel("True positive rate")
    axes[1].set_title("Fault detection ROC (test split)"); axes[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "results.png"), dpi=150)
    print(json.dumps(res, indent=2))
    return res

if __name__ == "__main__":
    main()
