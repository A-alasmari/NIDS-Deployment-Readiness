"""Protocol Step 1: train the baseline model on the source dataset (CIC-IDS2017,
known families only) and apply post-hoc temperature scaling.

Artifacts (reused unchanged by Steps 2-4):
  artifacts/baseline_mlp.pt, artifacts/preprocessor.json, artifacts/baseline_meta.json
Results:
  results/step1_metrics.json, results/step1_reliability.png

Run: python -m src.step1_baseline
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch import nn

from . import config as C
from .metrics import closed_set_report, msp_log_score, reliability_bins, softmax
from .model import MLP, Preprocessor, fit_temperature, predict_logits


def split_source():
    df = pd.read_parquet(C.PROCESSED / "cic2017.parquet")
    df = df[df["family"].isin(C.KNOWN_FAMILIES)].reset_index(drop=True)
    train, rest = train_test_split(df, test_size=C.VAL_FRAC + C.TEST_FRAC,
                                   stratify=df["family"], random_state=C.SEED)
    val, test = train_test_split(rest, test_size=C.TEST_FRAC / (C.VAL_FRAC + C.TEST_FRAC),
                                 stratify=rest["family"], random_state=C.SEED)
    return train, val, test


def train_model(Xtr, ytr, Xva, yva, n_classes):
    torch.manual_seed(C.SEED)
    model = MLP(Xtr.shape[1], n_classes, C.HIDDEN, C.DROPOUT)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss()
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    best, best_state, bad = -1, None, 0
    for epoch in range(1, C.MAX_EPOCHS + 1):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(Xtr_t))
        total = 0.0
        for i in range(0, len(perm), C.BATCH_SIZE):
            idx = perm[i:i + C.BATCH_SIZE]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val_f1 = f1_score(yva, predict_logits(model, Xva).argmax(1), average="macro")
        print(f"epoch {epoch:2d}  loss {total / len(perm):.4f}  val macro-F1 {val_f1:.4f}  ({time.time() - t0:.0f}s)")
        if val_f1 > best:
            best, bad = val_f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= C.PATIENCE:
                break
    model.load_state_dict(best_state)
    return model


def plot_reliability(probs_before, probs_after, y, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, probs, title in [(axes[0], probs_before, "Before temperature scaling"),
                             (axes[1], probs_after, "After temperature scaling")]:
        b = reliability_bins(probs, y, C.ECE_BINS)
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.bar(b[:, 1], b[:, 2], width=1 / C.ECE_BINS, alpha=0.7, edgecolor="k")
        ax.set_title(title)
        ax.set_xlabel("Confidence")
    axes[0].set_ylabel("Accuracy")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    np.random.seed(C.SEED)
    C.ARTIFACTS.mkdir(exist_ok=True)
    C.RESULTS.mkdir(exist_ok=True)
    classes = C.KNOWN_FAMILIES
    cidx = {c: i for i, c in enumerate(classes)}

    train, val, test = split_source()
    print("train/val/test:", len(train), len(val), len(test))
    print(train["family"].value_counts().to_string())

    candidates = [c for c in train.columns if c not in ("label_raw", "family", *C.DROP_FEATURES)]
    features = [c for c in candidates if train[c].nunique() > 1]  # drop constant columns
    print(f"{len(features)} features used ({len(candidates) - len(features)} constant dropped)")
    prep = Preprocessor().fit(train, features)
    Xtr, Xva, Xte = prep.transform(train), prep.transform(val), prep.transform(test)
    ytr, yva, yte = (d["family"].map(cidx).to_numpy().copy() for d in (train, val, test))

    model = train_model(Xtr, ytr, Xva, yva, len(classes))

    T = fit_temperature(predict_logits(model, Xva), yva)
    logits_te = predict_logits(model, Xte)
    p_raw, p_cal = softmax(logits_te), softmax(logits_te, T)
    report = {
        "temperature": T,
        "source_test_uncalibrated": closed_set_report(p_raw, yte, C.ECE_BINS, msp_log_score(logits_te)),
        "source_test_calibrated": closed_set_report(p_cal, yte, C.ECE_BINS, msp_log_score(logits_te, T)),
        "per_class": classification_report(yte, p_cal.argmax(1), target_names=classes,
                                           output_dict=True, digits=4),
    }
    print(f"\nTemperature T = {T:.4f}")
    print(pd.DataFrame({k: report[k] for k in ("source_test_uncalibrated", "source_test_calibrated")})
          .to_string(float_format=lambda v: f"{v:.5f}"))
    print(classification_report(yte, p_cal.argmax(1), target_names=classes, digits=4))

    torch.save(model.state_dict(), C.ARTIFACTS / "baseline_mlp.pt")
    prep.save(C.ARTIFACTS / "preprocessor.json")
    json.dump({"classes": classes, "temperature": T, "hidden": C.HIDDEN, "dropout": C.DROPOUT,
               "n_features": len(features)}, open(C.ARTIFACTS / "baseline_meta.json", "w"), indent=1)
    json.dump(report, open(C.RESULTS / "step1_metrics.json", "w"), indent=1)
    plot_reliability(p_raw, p_cal, yte, C.RESULTS / "step1_reliability.png")


if __name__ == "__main__":
    main()
