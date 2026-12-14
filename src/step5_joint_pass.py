"""Protocol Step 5: Joint Pass table.

Combines Steps 1-4 into one pass/fail verdict per criterion and a Joint Pass
(all three at once). Reads only results/*.json - no model inference.

Criteria (primary metric, direction):
  C1 cross-dataset generalization : macro-F1 on the target, higher is better
  C2 open-set recognition         : unknown rejection rate at 95% known acceptance
                                    (best of MSP / energy), higher is better
  C3 calibration                  : ECE, lower is better

Each criterion is evaluated under three regimes, to contrast with prior work
that tests one criterion at a time:
  in-distribution : 2017 test | 2017 Bot           | S0 (2017)
  single stress   : 2018      | 2017 Bot           | worst of S1 (shift) / S2 (unknown)
  joint stress    : 2018      | 2018 Bot           | S3 (2018 + Bot)

The thresholds are a stated choice, not values taken from the literature; three
sets are reported so the verdict's sensitivity to the choice is visible.

Run: python -m src.step5_joint_pass
"""
import json

import pandas as pd

from . import config as C

THRESHOLDS = {
    "lenient":  {"C1": 0.70, "C2": 0.30, "C3": 0.10},
    "moderate": {"C1": 0.80, "C2": 0.50, "C3": 0.05},
    "strict":   {"C1": 0.90, "C2": 0.80, "C3": 0.02},
}
HIGHER_IS_BETTER = {"C1": True, "C2": True, "C3": False}
NAMES = {"C1": "Cross-dataset (macro-F1)", "C2": "Open-set (unknown rejection)", "C3": "Calibration (ECE)"}
REGIMES = ["in-distribution", "single stress", "joint stress"]


def load_values():
    s1 = json.load(open(C.RESULTS / "step1_metrics.json"))["source_test_calibrated"]
    s2 = json.load(open(C.RESULTS / "step2_metrics.json"))["metrics"]
    s3 = json.load(open(C.RESULTS / "step3_metrics.json"))
    S = json.load(open(C.RESULTS / "step4_metrics.json"))["sets"]
    S0, S1, S2, S3 = (S[k] for k in S)
    rej = lambda r: max(r["msp"]["unknown_rejection_rate"], r["energy"]["unknown_rejection_rate"])
    A, B = s3["A_in_distribution_2017"], s3["B_cross_dataset_2018"]
    return {
        "in-distribution": {"C1": s1["macro_f1"], "C2": rej(A), "C3": S0["ece"]},
        "single stress":   {"C1": s2["macro_f1"], "C2": rej(A), "C3": max(S1["ece"], S2["ece"])},
        "joint stress":    {"C1": s2["macro_f1"], "C2": rej(B), "C3": S3["ece"]},
    }


def passes(c, value, thr):
    return value >= thr if HIGHER_IS_BETTER[c] else value <= thr


def main():
    values = load_values()
    rows, verdicts = [], {}
    for tset, thr in THRESHOLDS.items():
        for regime in REGIMES:
            ok = {c: passes(c, values[regime][c], thr[c]) for c in NAMES}
            n = sum(ok.values())
            verdicts[(tset, regime)] = {"passed": n, "joint_pass": n == 3}
            rows.append({"thresholds": tset, "regime": regime,
                         **{c: f"{values[regime][c]:.4f} ({'PASS' if ok[c] else 'FAIL'})" for c in NAMES},
                         "criteria passed": f"{n}/3", "JOINT PASS": "YES" if n == 3 else "NO"})
    table = pd.DataFrame(rows)

    # Break-even: the threshold at which each criterion would flip to PASS under joint stress
    breakeven = {c: values["joint stress"][c] for c in NAMES}

    print("Values per regime:\n", pd.DataFrame(values).T.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\nThreshold sets:\n", pd.DataFrame(THRESHOLDS).T.to_string())
    print("\n", table.to_string(index=False))
    print("\nBreak-even thresholds under joint stress (model passes only if the bar is set here or looser):")
    for c, v in breakeven.items():
        print(f"  {NAMES[c]}: {'>=' if HIGHER_IS_BETTER[c] else '<='} {v:.4f}")

    table.to_csv(C.RESULTS / "step5_joint_pass.csv", index=False)
    json.dump({"thresholds": THRESHOLDS, "higher_is_better": HIGHER_IS_BETTER, "names": NAMES,
               "values": values, "breakeven_joint": breakeven,
               "verdicts": {f"{t}|{r}": v for (t, r), v in verdicts.items()}},
              open(C.RESULTS / "step5_metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
