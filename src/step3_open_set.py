"""Protocol Step 3: open-set recognition of a withheld attack family (Bot).

Post-hoc rejection on the unchanged Step-1 model (no retraining):
  - MSP:    max calibrated softmax probability (Hendrycks & Gimpel, 2017)
  - Energy: T * logsumexp(logits / T)            (Liu et al., 2020)
Higher score = "known". A flow is rejected as "unknown" if its score is below a
threshold fixed on the SOURCE validation split so that 95% of known flows are
accepted. The same threshold is applied unchanged to every test setting.

Settings:
  A. in-distribution: 2017 test (known) + 2017 Bot   -> open-set alone
  B. cross-dataset:   2018 (known)      + 2018 Bot   -> open-set under domain shift

Run: python -m src.step3_open_set
"""
import json

import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp
from sklearn.metrics import f1_score, roc_auc_score

from . import config as C
from .metrics import softmax
from .model import predict_logits
from .step1_baseline import split_source
from .step2_cross_dataset import load_model

TPR_KNOWN = 0.95


def scores(logits, T):
    return {"msp": softmax(logits, T).max(1),
            "energy": T * logsumexp(np.asarray(logits, np.float64) / T, axis=1)}


def fpr_at_tpr(s_known, s_unknown, tpr=0.95):
    thr = np.quantile(s_known, 1 - tpr)
    return float((s_unknown >= thr).mean())


def evaluate(logits, family, T, thresholds, classes):
    """logits/family for a mixed known+unknown test set."""
    cidx = {c: i for i, c in enumerate(classes)}
    is_unk = np.isin(family, C.UNKNOWN_FAMILIES)
    pred = logits.argmax(1)
    out = {"n_known": int((~is_unk).sum()), "n_unknown": int(is_unk.sum())}
    for name, s in scores(logits, T).items():
        thr = thresholds[name]
        rejected = s < thr
        # K+1 open-set labels: known classes 0..K-1, unknown = K
        K = len(classes)
        y_open = np.where(is_unk, K, pd.Series(family).map(cidx).fillna(K).astype(int).to_numpy())
        p_open = np.where(rejected, K, pred)
        present = sorted(set(np.unique(y_open)))
        unk_pred = pd.Series(pred[is_unk & ~rejected]).map(dict(enumerate(classes)))
        out[name] = {
            "auroc_known_vs_unknown": float(roc_auc_score(~is_unk, s)),
            "fpr@95tpr": fpr_at_tpr(s[~is_unk], s[is_unk], TPR_KNOWN),
            "unknown_rejection_rate": float(rejected[is_unk].mean()),
            "unknown_misclassified_as_known": float((~rejected[is_unk]).mean()),
            "unknown_accepted_as_benign": float((pred[is_unk & ~rejected] == cidx["Benign"]).sum() / is_unk.sum()),
            "unknown_accepted_as_attack": float((pred[is_unk & ~rejected] != cidx["Benign"]).sum() / is_unk.sum()),
            "known_false_rejection_rate": float(rejected[~is_unk].mean()),
            "open_set_macro_f1": float(f1_score(y_open, p_open, labels=present, average="macro")),
            "unknown_accepted_breakdown": unk_pred.value_counts(normalize=False).to_dict(),
        }
    return out


def main():
    model, prep, meta = load_model()
    classes, T = meta["classes"], meta["temperature"]

    # Source: threshold from validation (known only); test = 2017 test + 2017 Bot
    _, val, test = split_source()
    src = pd.read_parquet(C.PROCESSED / "cic2017.parquet")
    bot17 = src[src["family"].isin(C.UNKNOWN_FAMILIES)]
    val_scores = scores(predict_logits(model, prep.transform(val)), T)
    thresholds = {k: float(np.quantile(v, 1 - TPR_KNOWN)) for k, v in val_scores.items()}
    print("thresholds (95% of source-val known accepted):", thresholds)

    lA = np.concatenate([predict_logits(model, prep.transform(test)), predict_logits(model, prep.transform(bot17))])
    fA = np.concatenate([test["family"].to_numpy(), bot17["family"].to_numpy()])
    A = evaluate(lA, fA, T, thresholds, classes)

    # Target: reuse Step-2 logits (2018 known + 2018 Bot)
    z = np.load(C.ARTIFACTS / "target_logits_cic2018.npz", allow_pickle=True)
    B = evaluate(z["logits"], z["family"], T, thresholds, classes)

    res = {"unknown_families": C.UNKNOWN_FAMILIES, "tpr_known": TPR_KNOWN, "thresholds": thresholds,
           "A_in_distribution_2017": A, "B_cross_dataset_2018": B}
    json.dump(res, open(C.RESULTS / "step3_metrics.json", "w"), indent=1)

    rows = {}
    for tag, r in [("A: 2017", A), ("B: 2018", B)]:
        for s in ("msp", "energy"):
            rows[f"{tag} / {s}"] = {k: v for k, v in r[s].items() if k != "unknown_accepted_breakdown"}
    table = pd.DataFrame(rows)
    table.to_csv(C.RESULTS / "step3_summary.csv")
    print(f"\nA: {A['n_known']:,} known + {A['n_unknown']:,} Bot | B: {B['n_known']:,} known + {B['n_unknown']:,} Bot\n")
    print(table.to_string(float_format=lambda v: f"{v:.4f}"))
    for tag, r in [("A", A), ("B", B)]:
        for s in ("msp", "energy"):
            print(f"{tag}/{s} Bot accepted as:", r[s]["unknown_accepted_breakdown"])


if __name__ == "__main__":
    main()
