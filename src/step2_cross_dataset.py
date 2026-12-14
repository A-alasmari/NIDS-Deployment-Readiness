"""Protocol Step 2: source-only cross-dataset test.

The Step-1 model (trained on CIC-IDS2017) is applied unchanged to CSE-CIC-IDS2018:
same preprocessor (fitted on 2017 train), same temperature, no fine-tuning.

Saves the target logits (known families + withheld unknowns) to
artifacts/target_logits_cic2018.npz so Steps 3-4 reuse them.

Run: python -m src.step2_cross_dataset
"""
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             roc_auc_score)

from . import config as C
from .metrics import closed_set_report, msp_log_score, softmax
from .model import MLP, Preprocessor, predict_logits

TARGET = "cic2018"
CHUNK = 1_000_000


def load_model():
    meta = json.load(open(C.ARTIFACTS / "baseline_meta.json"))
    prep = Preprocessor.load(C.ARTIFACTS / "preprocessor.json")
    model = MLP(len(prep.features), len(meta["classes"]), meta["hidden"], meta["dropout"])
    model.load_state_dict(torch.load(C.ARTIFACTS / "baseline_mlp.pt"))
    return model, prep, meta


def target_logits(model, prep, df):
    out = []
    for i in range(0, len(df), CHUNK):
        out.append(predict_logits(model, prep.transform(df.iloc[i:i + CHUNK])))
    return np.concatenate(out)


def main():
    torch.set_num_threads(max(1, torch.get_num_threads()))
    model, prep, meta = load_model()
    classes, T = meta["classes"], meta["temperature"]
    cidx = {c: i for i, c in enumerate(classes)}

    df = pd.read_parquet(C.PROCESSED / f"{TARGET}.parquet")
    df = df[df["family"].isin(C.KNOWN_FAMILIES + C.UNKNOWN_FAMILIES)].reset_index(drop=True)
    print(f"{TARGET}: {len(df):,} flows")
    logits = target_logits(model, prep, df)
    np.savez_compressed(C.ARTIFACTS / f"target_logits_{TARGET}.npz", logits=logits.astype(np.float32),
                        family=df["family"].to_numpy(), label_raw=df["label_raw"].to_numpy())

    known = df["family"].isin(C.KNOWN_FAMILIES).to_numpy()
    y = df.loc[known, "family"].map(cidx).to_numpy()
    p = softmax(logits[known], T)
    pred = p.argmax(1)
    present = sorted(np.unique(y))  # PortScan does not exist in 2018
    names = [classes[i] for i in present]

    # Closed-set metrics on known families (macro over classes present in the target)
    rep = closed_set_report(p, y, C.ECE_BINS, msp_log_score(logits[known], T))
    rep["macro_f1"] = float(f1_score(y, pred, labels=present, average="macro"))
    # Multiclass AUROC (one-vs-rest, macro over present classes)
    rep["auroc_ovr_macro"] = float(np.mean([roc_auc_score(y == k, p[:, k]) for k in present]))
    # Binary attack-vs-benign view (what an operator sees first)
    b = cidx["Benign"]
    is_attack, attack_score = y != b, 1 - p[:, b]
    pred_attack = pred != b
    rep["binary_auroc"] = float(roc_auc_score(is_attack, attack_score))
    rep["binary_detection_rate"] = float(pred_attack[is_attack].mean())
    rep["binary_false_positive_rate"] = float(pred_attack[~is_attack].mean())

    per_class = classification_report(y, pred, labels=present, target_names=names,
                                      output_dict=True, zero_division=0)
    cm = pd.DataFrame(confusion_matrix(y, pred, labels=range(len(classes))),
                      index=[f"true {c}" for c in classes], columns=[f"pred {c}" for c in classes])
    cm = cm.loc[[f"true {c}" for c in names]]
    # Where each raw 2018 attack type ends up
    by_raw = (pd.crosstab(pd.Series(df.loc[known, "label_raw"].to_numpy(), name="label_raw"), pd.Series(pred, name="pred").map(dict(enumerate(classes))),
                          normalize="index").round(4))
    by_raw.insert(0, "n", df.loc[known, "label_raw"].value_counts())

    src = json.load(open(C.RESULTS / "step1_metrics.json"))["source_test_calibrated"]
    comp = pd.DataFrame({"source (2017 test)": src, "target (2018, source-only)": rep})
    print("\n", comp.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\n", classification_report(y, pred, labels=present, target_names=names, digits=4, zero_division=0))
    print(cm.to_string())
    print("\n", by_raw.to_string())

    json.dump({"target": TARGET, "temperature": T, "metrics": rep, "per_class": per_class},
              open(C.RESULTS / "step2_metrics.json", "w"), indent=1)
    cm.to_csv(C.RESULTS / "step2_confusion.csv")
    by_raw.to_csv(C.RESULTS / "step2_by_raw_label.csv")
    comp.to_csv(C.RESULTS / "step2_source_vs_target.csv")


if __name__ == "__main__":
    main()
