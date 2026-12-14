"""Additional analysis figures (no new experiments; frozen models of results/runs are reused).

1. Energy-score distributions (setting A and B) and reliability diagrams (S0 and S3) for one DDoS-withheld run of
   pair 1 (seed 43, the run with the highest in-distribution rejection) and for pair 2 (seed 42).
2. Validation macro-F1 per epoch of every training run (from the run logs).
3. Family distribution of the four datasets.

Output: results/extra/*.png and results/extra/extra.json
Run: python -m src.extra_analysis
"""
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from scipy.special import logsumexp

from . import config as C
from . import protocol as P
from .metrics import softmax
from .model import MLP, Preprocessor

OUT = C.RESULTS / "extra"
BLUE, ORANGE, GREEN, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "Arial", "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def load_run(tag):
    d = P.RUNS / tag
    meta = json.load(open(d / "meta.json"))
    prep = Preprocessor.load(d / "preprocessor.json")
    m = MLP(len(prep.features), len(meta["classes"]), meta["hidden"], meta["dropout"])
    m.load_state_dict(torch.load(d / "model.pt"))
    return m, prep, meta, json.load(open(d / "metrics.json"))


def rel_bins(conf, correct, nb=15):
    edges = np.linspace(0, 1, nb + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (conf > lo) & (conf <= hi)
        if k.any():
            rows.append((float(conf[k].mean()), float(correct[k].mean()), int(k.sum())))
    return rows


def analyse(tag, title, fname):
    m, prep, meta, r = load_run(tag)
    pair = P.PAIRS[r["pair"]]
    classes, T, unknown = meta["classes"], meta["temperature"], r["unknown"]
    cidx = {c: i for i, c in enumerate(classes)}
    src, tgt = P.load(pair["source"], pair["families"]), P.load(pair["target"], pair["families"])
    _, _, test = P.split_source(src, classes, r["split_seed"])
    src_unk = src[src["family"].isin(unknown)]
    L = {"test": P.logits_of(m, prep, test), "src_unk": P.logits_of(m, prep, src_unk), "tgt": P.logits_of(m, prep, tgt)}
    Fm = {"test": test["family"].to_numpy(), "src_unk": src_unk["family"].to_numpy(), "tgt": tgt["family"].to_numpy()}
    energy = {k: T * logsumexp(np.asarray(v, np.float64) / T, axis=1) for k, v in L.items()}
    thr = r["rejection_thresholds"]["0.95"]["energy"]
    unk_t = np.isin(Fm["tgt"], unknown)
    out = {"threshold": thr}

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    lo = np.percentile(np.concatenate([energy["test"], energy["tgt"]]), 0.5)
    hi = np.percentile(np.concatenate([energy["test"], energy["tgt"]]), 99.5)
    bins = np.linspace(lo, hi, 70)
    for ax, kn, un, name in [(axes[0], energy["test"], energy["src_unk"], "A: source network"),
                             (axes[1], energy["tgt"][~unk_t], energy["tgt"][unk_t], "B: target network")]:
        ax.hist(np.clip(kn, lo, hi), bins=bins, density=True, color=BLUE, alpha=0.75, label="known families")
        ax.hist(np.clip(un, lo, hi), bins=bins, density=True, color=ORANGE, alpha=0.7, label=f"{unknown[0]} (withheld)")
        ax.axvline(thr, color=INK, ls="--", lw=1.1)
        ax.set_title(name, loc="left", fontsize=10); ax.set_xlabel("energy score (higher = more familiar)")
        ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
        out[name[:1]] = {"known_median": float(np.median(kn)), "unknown_median": float(np.median(un))}
    axes[0].set_ylabel("density"); axes[1].legend(frameon=False, fontsize=8.5)
    fig.suptitle(f"{title}: energy scores; dashed line = rejection threshold (95% known acceptance)", x=0.01, ha="left",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / f"{fname}_energy.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot([0, 1], [0, 1], "--", color=MUTED, lw=1)
    for key, lab, col in (("S0", "S0 source test", BLUE), ("S3", "S3 target + withheld", ORANGE)):
        if key == "S0":
            logits, fam = L["test"], Fm["test"]
        else:
            logits, fam = L["tgt"], Fm["tgt"]
        y = pd.Series(fam).map(cidx).fillna(-1).astype(int).to_numpy()
        p = softmax(logits, T)
        conf, pred = p.max(1), p.argmax(1)
        correct = (pred == y) & ~np.isin(fam, unknown)
        rb = rel_bins(conf, correct)
        out[key] = rb
        ax.plot([b[0] for b in rb], [b[1] for b in rb], "o-", color=col, lw=2, ms=5, label=lab)
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.set_xlim(0.2, 1.01); ax.set_ylim(0, 1.02)
    ax.set_title(f"{title}: reliability", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5); ax.grid(True, color=GRID); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(OUT / f"{fname}_reliability.png", dpi=160); plt.close(fig)
    P._cache.clear()
    return out


def training_curves():
    groups = {"Pair 1, Bot withheld": r"^cic_bot_s\d+$", "Pair 1, DDoS withheld": r"^cic_ddos_s\d+$",
              "Pair 2, DDoS withheld": r"^nf_ddos_s\d+$"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    summary = {}
    for ax, (g, pat) in zip(axes, groups.items()):
        for d in sorted(P.RUNS.iterdir()):
            if not re.match(pat, d.name) or not (d / "run.log").exists():
                continue
            vals = [float(x) for x in re.findall(r"val macro-F1 ([0-9.]+)", (d / "run.log").read_text(encoding="utf-8"))]
            ax.plot(range(1, len(vals) + 1), vals, "o-", ms=3, lw=1.5, label=d.name.split("_")[-1])
            summary[d.name] = vals
        ax.set_title(g, loc="left", fontsize=10); ax.set_xlabel("epoch")
        ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=7.5, ncol=2)
    axes[0].set_ylabel("validation macro-F1")
    fig.tight_layout(); fig.savefig(OUT / "training_curves.png", dpi=160); plt.close(fig)
    return summary


def family_distribution():
    names = {"cic2017": "CIC-IDS2017", "cic2018": "CSE-CIC-IDS2018", "nf_toniot_v3": "NF-ToN-IoT-v3",
             "nf_cic2018_v3": "NF-CSE-CIC-IDS2018-v3"}
    fams = ["Benign", "DoS", "DDoS", "BruteForce", "WebAttack", "PortScan", "Bot", "Infiltration", "Backdoor", "MITM",
            "Ransomware"]
    data = {}
    for k in names:
        s = pq.read_table(C.PROCESSED / f"{k}.parquet", columns=["family"]).column(0).to_pandas().value_counts()
        data[k] = s.to_dict()
    fig, ax = plt.subplots(figsize=(11, 3.8))
    x = np.arange(len(fams)); w = 0.2
    for i, (k, col) in enumerate(zip(names, (BLUE, ORANGE, GREEN, "#7a5cc4"))):
        ax.bar(x + (i - 1.5) * w, [data[k].get(f, 0) for f in fams], w * 0.95, color=col, label=names[k])
    ax.set_yscale("log"); ax.set_xticks(x, fams, fontsize=8.5); ax.set_ylabel("flows (log scale)")
    ax.legend(frameon=False, fontsize=8.5, ncol=4); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(OUT / "families.png", dpi=160); plt.close(fig)
    return data


def main():
    OUT.mkdir(exist_ok=True)
    res = {"families": family_distribution(), "curves": training_curves()}
    res["ddos_s43"] = analyse("cic_ddos_s43", "Pair 1, DDoS withheld (seed 43)", "ddos_s43")
    res["nf_s42"] = analyse("nf_ddos_s42", "Pair 2, DDoS withheld (seed 42)", "nf_s42")
    json.dump(res, open(OUT / "extra.json", "w"), indent=1)
    print({k: v for k, v in res.items() if k in ("ddos_s43", "nf_s42")})


if __name__ == "__main__":
    main()
