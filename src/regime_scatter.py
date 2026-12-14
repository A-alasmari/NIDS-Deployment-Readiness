"""Scatter of in-distribution vs joint-stress values of C2 and C3 for every run (results/extra/regimes.png)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from .protocol import RUNS, THRESHOLDS

COL = {"cic_bot": ("#2a78d6", "Pair 1, Bot"), "cic_ddos": ("#eb6834", "Pair 1, DDoS"), "nf_ddos": ("#1baf7a", "Pair 2, DDoS")}


def main():
    plt.rcParams.update({"font.family": "Arial", "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    seen = set()
    for p in sorted(RUNS.glob("*/metrics.json")):
        r = json.load(open(p))
        key = next((k for k in COL if r["tag"].startswith(k + "_s") and "dstport" not in r["tag"] and "split" not in r["tag"]), None)
        if key is None:
            continue
        v = r["criteria"]["tpr95"]
        lab = COL[key][1] if key not in seen else None
        seen.add(key)
        for ax, c in zip(axes, ("C2", "C3")):
            ax.scatter(v["in-distribution"][c], v["joint stress"][c], s=55, color=COL[key][0], label=lab,
                       edgecolor="white", linewidth=1.5)
    for ax, c, name in zip(axes, ("C2", "C3"), ("C2 rejection", "C3 ECE")):
        t = THRESHOLDS["moderate"][c]
        ax.axhline(t, color="#52514e", ls="--", lw=1); ax.axvline(t, color="#52514e", ls="--", lw=1)
        lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, lim], [0, lim], color="#c3c2b7", lw=1)
        ax.set_xlabel(f"{name}, in-distribution"); ax.set_ylabel(f"{name}, joint stress")
        ax.grid(True, color="#e4e3df"); ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.tight_layout(); fig.savefig(C.RESULTS / "extra" / "regimes.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
