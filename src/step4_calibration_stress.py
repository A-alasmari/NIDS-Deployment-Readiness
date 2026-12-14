"""Protocol Step 4: calibration under stress (Steps 2 + 3 combined).

Evaluation sets (same model, same source temperature T):
  S0  2017 test (known)            reference, in-distribution
  S1  2018 known                   domain shift            (Step 2)
  S2  2017 test + 2017 Bot         unknown attack          (Step 3A)
  S3  2018 known + 2018 Bot        domain shift + unknown  (Steps 2+3)

Any prediction on an unknown (Bot) flow is wrong by definition, so its ideal
confidence is 0: top-label correctness = 0 and the Brier target is the zero vector.

Diagnostic only (not part of the protocol): an "oracle" temperature fitted on the
target labels shows whether a better T could fix the problem, or whether the
confidence ranking itself is broken (AURC barely moves under the oracle T).

Run: python -m src.step4_calibration_stress
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .metrics import aurc, msp_log_score, risk_coverage, selective_risk, softmax
from .model import fit_temperature, predict_logits
from .step1_baseline import split_source
from .step2_cross_dataset import load_model

CONFIDENT = 0.99  # "confident error" cut-off


def stress_report(logits, family, classes, T, msp_threshold):
    cidx = {c: i for i, c in enumerate(classes)}
    unk = np.isin(family, C.UNKNOWN_FAMILIES)
    y = pd.Series(family).map(cidx).fillna(-1).astype(int).to_numpy()  # -1 = unknown
    p = softmax(logits, T)
    conf, pred = p.max(1), p.argmax(1)
    correct = (pred == y) & ~unk
    errors = ~correct

    # ECE with unknowns counted as always-wrong
    edges = np.linspace(0, 1, C.ECE_BINS + 1)
    ece = sum(((conf > lo) & (conf <= hi)).mean() * abs(correct[(conf > lo) & (conf <= hi)].mean()
                                                        - conf[(conf > lo) & (conf <= hi)].mean())
              for lo, hi in zip(edges[:-1], edges[1:]) if ((conf > lo) & (conf <= hi)).any())
    target = np.zeros_like(p)
    target[~unk, y[~unk]] = 1.0
    brier = np.mean(np.sum((p - target) ** 2, axis=1))
    rank = msp_log_score(logits, T)  # tie-free ordering for selective metrics

    accepted = conf >= msp_threshold  # Step-3 deployment threshold
    return {
        "n": int(len(y)), "n_unknown": int(unk.sum()),
        "accuracy": float(correct.mean()),
        "mean_confidence": float(conf.mean()),
        "overconfidence_gap": float(conf.mean() - correct.mean()),
        "ece": float(ece), "brier": float(brier),
        "aurc": float(aurc(rank, errors)),
        "risk@1cov": float(selective_risk(rank, errors, 0.01)),
        "risk@5cov": float(selective_risk(rank, errors, 0.05)),
        "risk@90cov": float(selective_risk(rank, errors, 0.90)),
        "risk@95cov": float(selective_risk(rank, errors, 0.95)),
        "confident_error_share": float((conf[errors] >= CONFIDENT).mean()) if errors.any() else 0.0,
        "deploy_coverage": float(accepted.mean()),
        "deploy_selective_risk": float(errors[accepted].mean()) if accepted.any() else 0.0,
    }, (p, correct, conf, rank, errors)


def main():
    model, prep, meta = load_model()
    classes, T = meta["classes"], meta["temperature"]
    thr = json.load(open(C.RESULTS / "step3_metrics.json"))["thresholds"]["msp"]
    cidx = {c: i for i, c in enumerate(classes)}

    _, _, test = split_source()
    src = pd.read_parquet(C.PROCESSED / "cic2017.parquet")
    bot17 = src[src["family"].isin(C.UNKNOWN_FAMILIES)]
    l_test, l_bot17 = predict_logits(model, prep.transform(test)), predict_logits(model, prep.transform(bot17))
    f_test, f_bot17 = test["family"].to_numpy(), bot17["family"].to_numpy()
    z = np.load(C.ARTIFACTS / "target_logits_cic2018.npz", allow_pickle=True)
    l18, f18 = z["logits"], z["family"]
    k18 = np.isin(f18, C.KNOWN_FAMILIES)

    sets = {
        "S0: 2017 test": (l_test, f_test),
        "S1: 2018 known": (l18[k18], f18[k18]),
        "S2: 2017 test + Bot": (np.concatenate([l_test, l_bot17]), np.concatenate([f_test, f_bot17])),
        "S3: 2018 known + Bot": (l18, f18),
    }
    # Oracle T on 2018 known labels (diagnostic; uses target labels -> not deployable)
    rng = np.random.default_rng(C.SEED)
    idx = rng.choice(np.flatnonzero(k18), 500_000, replace=False)
    T_oracle = fit_temperature(l18[idx], pd.Series(f18[idx]).map(cidx).to_numpy())
    print(f"source T = {T:.4f} | oracle T on 2018 = {T_oracle:.4f}")

    results, curves, diag = {}, {}, {}
    for name, (l, f) in sets.items():
        results[name], (p, correct, conf, rank, errors) = stress_report(l, f, classes, T, thr)
        curves[name] = (risk_coverage(rank, errors), reliability_bins_binary(conf, correct))
        if name.startswith(("S1", "S3")):
            diag[name + " (oracle T)"] = stress_report(l, f, classes, T_oracle, thr)[0]

    table = pd.DataFrame(results)
    print(table.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\nDiagnostic (oracle T):\n", pd.DataFrame(diag).to_string(float_format=lambda v: f"{v:.4f}"))
    table.to_csv(C.RESULTS / "step4_summary.csv")
    json.dump({"temperature_source": T, "temperature_oracle_2018": T_oracle, "msp_threshold": thr,
               "confident_cutoff": CONFIDENT, "sets": results, "diagnostic_oracle_T": diag},
              open(C.RESULTS / "step4_metrics.json", "w"), indent=1)
    plot(curves, C.RESULTS / "step4_curves.png")


def reliability_bins_binary(conf, correct, n_bins=C.ECE_BINS):
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rows.append((conf[m].mean(), correct[m].mean(), m.sum()))
    return np.array(rows)


def plot(curves, path):
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for (name, ((cov, risk), rel)), c in zip(curves.items(), colors):
        keep = cov >= 0.005  # first handful of flows is pure noise
        step = max(1, keep.sum() // 2000)
        axes[0].plot(cov[keep][::step], risk[keep][::step], color=c, lw=2, label=name)
        axes[1].plot(rel[:, 0], rel[:, 1], "o-", color=c, lw=2, ms=5, label=name)
    axes[0].set_xlabel("Coverage (share of flows accepted)"); axes[0].set_ylabel("Selective risk (error rate)")
    axes[0].set_title("Risk-coverage", loc="left", fontsize=11)
    axes[1].plot([0, 1], [0, 1], "--", color="#52514e", lw=1)
    axes[1].set_xlabel("Confidence"); axes[1].set_ylabel("Accuracy"); axes[1].set_xlim(0.3, 1.01)
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Reliability (unknown = always wrong)", loc="left", fontsize=11)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False); ax.grid(True, color="#e4e3df"); ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
