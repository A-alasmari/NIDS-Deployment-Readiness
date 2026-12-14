"""Summary of all runs: mean +/- std over seeds for every experiment group, Joint Pass counts, figures.

Groups (tag prefix):  cic_bot_s4X (5 seeds) | cic_ddos_s4X (5 seeds) | cic_bot_s42_dstport (ablation)
                      cic_bot_ensemble5 (deep ensemble) | nf_ddos_s4X (second pair)
Reads results/runs/*/metrics.json only.
Output: results/summary.json, results/summary_table.csv, results/summary_criteria.png
Run: python -m src.aggregate
"""
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .protocol import REGIMES, RUNS, THRESHOLDS

GROUPS = {
    "Pair 1, Bot withheld": r"^cic_bot_s\d+$",
    "Pair 1, DDoS withheld": r"^cic_ddos_s\d+$",
    "Pair 1, Bot, Dst Port kept": r"^cic_bot_s42_dstport$",
    "Pair 1, Bot, deep ensemble (5)": r"^cic_bot_ensemble5$",
    "Pair 2, DDoS withheld": r"^nf_ddos_s\d+$",
}


def interp(r):
    """Interpretation-only numbers + the components behind each criterion."""
    A, B, S = r["open_set"]["A"], r["open_set"]["B"], r["stress"]
    return {
        "source_macro_f1": r["source_test"]["macro_f1"],
        "target_macro_f1": r["target_known"]["macro_f1"],
        "target_accuracy": r["target_known"]["accuracy"],
        "target_detection_rate": r["target_known"]["binary_detection_rate"],
        "target_fpr": r["target_known"]["binary_false_positive_rate"],
        "target_binary_auroc": r["target_known"].get("binary_auroc", np.nan),
        "rej_A_energy95": A["energy"]["tpr95"]["unknown_rejection_rate"],
        "rej_B_energy95": B["energy"]["tpr95"]["unknown_rejection_rate"],
        "rej_A_energy90": A["energy"]["tpr90"]["unknown_rejection_rate"],
        "rej_B_energy90": B["energy"]["tpr90"]["unknown_rejection_rate"],
        "rej_B_msp95": B["msp"]["tpr95"]["unknown_rejection_rate"],
        "auroc_A_energy": A["energy"]["auroc_known_vs_unknown"],
        "auroc_B_energy": B["energy"]["auroc_known_vs_unknown"],
        "auroc_A_msp": A["msp"]["auroc_known_vs_unknown"],
        "auroc_B_msp": B["msp"]["auroc_known_vs_unknown"],
        "unk_B_as_benign": B["energy"]["tpr95"]["unknown_accepted_as_benign"],
        "known_false_rej_B": B["energy"]["tpr95"]["known_false_rejection_rate"],
        "ece_S0": S["S0"]["ece"], "ece_S1": S["S1"]["ece"], "ece_S2": S["S2"]["ece"], "ece_S3": S["S3"]["ece"],
        "brier_S3": S["S3"]["brier"], "aurc_S3": S["S3"]["aurc"],
        "conf_err_S0": S["S0"]["confident_error_share"], "conf_err_S3": S["S3"]["confident_error_share"],
        "mean_conf_S3": S["S3"]["mean_confidence"], "acc_S3": S["S3"]["accuracy"],
        "temperature": r.get("temperature", np.nan),
        "oracle_T": r.get("diagnostic_oracle_T", {}).get("T", np.nan),
        "oracle_ece_S3": r.get("diagnostic_oracle_T", {}).get("S3", {}).get("ece", np.nan),
    }


def summarise(runs):
    out = {"n_runs": len(runs), "tags": [r["tag"] for r in runs], "criteria": {}, "interpretation": {},
           "verdicts": {}}
    for tpr in ("tpr95", "tpr90"):
        out["criteria"][tpr] = {reg: {c: {"mean": float(np.mean([r["criteria"][tpr][reg][c] for r in runs])),
                                          "std": float(np.std([r["criteria"][tpr][reg][c] for r in runs], ddof=1))
                                          if len(runs) > 1 else 0.0,
                                          "values": [r["criteria"][tpr][reg][c] for r in runs]}
                                      for c in ("C1", "C2", "C3")} for reg in REGIMES}
        out["verdicts"][tpr] = {f"{t}|{reg}": {
            "joint_pass_runs": int(sum(r["verdicts"][tpr][f"{t}|{reg}"]["joint_pass"] for r in runs)),
            "passed_per_run": [r["verdicts"][tpr][f"{t}|{reg}"]["passed"] for r in runs],
            "pass_counts": {c: int(sum(r["verdicts"][tpr][f"{t}|{reg}"]["pass"][c] for r in runs))
                            for c in ("C1", "C2", "C3")}}
            for t in THRESHOLDS for reg in REGIMES}
    vals = pd.DataFrame([interp(r) for r in runs])
    out["interpretation"] = {k: {"mean": float(vals[k].mean()),
                                 "std": float(vals[k].std(ddof=1)) if len(runs) > 1 else 0.0,
                                 "min": float(vals[k].min()), "max": float(vals[k].max())} for k in vals}
    return out


def plot(summary, path):
    groups = [g for g in ("Pair 1, Bot withheld", "Pair 1, DDoS withheld", "Pair 2, DDoS withheld") if g in summary]
    colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    names = {"C1": "C1 macro-F1 (higher is better)", "C2": "C2 rejection of withheld family",
             "C3": "C3 ECE (lower is better)"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    x = np.arange(len(REGIMES))
    w = 0.8 / max(1, len(groups))
    for ax, c in zip(axes, ("C1", "C2", "C3")):
        for i, (g, col) in enumerate(zip(groups, colors)):
            cr = summary[g]["criteria"]["tpr95"]
            m = [cr[reg][c]["mean"] for reg in REGIMES]
            s = [cr[reg][c]["std"] for reg in REGIMES]
            err = [[min(mm, ss) for mm, ss in zip(m, s)], s]  # never below zero
            ax.bar(x + (i - (len(groups) - 1) / 2) * w, m, w * 0.92, yerr=err, color=col, label=g, capsize=3)
        thr = THRESHOLDS["moderate"][c]
        ax.axhline(thr, color="#52514e", ls="--", lw=1)
        ax.text(len(REGIMES) - 0.5, thr, " moderate", va="bottom", ha="right", fontsize=8, color="#52514e")
        ax.set_xticks(x, ["in-distribution", "single stress", "joint stress"], fontsize=9)
        ax.set_title(names[c], loc="left", fontsize=10.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, axis="y", color="#e4e3df"); ax.set_axisbelow(True)
    axes[0].set_ylim(0, 1.05); axes[1].set_ylim(0, 1.05)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)


def main():
    runs = {}
    for f in sorted(RUNS.glob("*/metrics.json")):
        r = json.load(open(f))
        runs[r["tag"]] = r
    summary = {}
    for g, pat in GROUPS.items():
        members = [r for t, r in runs.items() if re.match(pat, t)]
        if members:
            summary[g] = summarise(members)
    json.dump(summary, open(C.RESULTS / "summary.json", "w"), indent=1)

    rows = []
    for g, s in summary.items():
        for reg in REGIMES:
            cr = s["criteria"]["tpr95"][reg]
            v = s["verdicts"]["tpr95"]
            rows.append({"group": g, "runs": s["n_runs"], "regime": reg,
                         **{c: f"{cr[c]['mean']:.4f} ± {cr[c]['std']:.4f}" for c in ("C1", "C2", "C3")},
                         **{f"joint pass ({t})": f"{v[f'{t}|{reg}']['joint_pass_runs']}/{s['n_runs']}"
                            for t in THRESHOLDS}})
    table = pd.DataFrame(rows)
    table.to_csv(C.RESULTS / "summary_table.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(table.to_string(index=False))
    plot(summary, C.RESULTS / "summary_criteria.png")


if __name__ == "__main__":
    main()
