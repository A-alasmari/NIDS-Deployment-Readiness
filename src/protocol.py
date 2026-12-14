"""The full five-step evaluation protocol as one parametrised run.

Same method as src/step1..step5 (the single-seed, step-by-step version), with these fixed choices:
  - C2 uses the energy score only; MSP is still reported for interpretation.
  - Joint Pass thresholds: moderate = primary, lenient/strict = sensitivity analysis.
  - Known-flow acceptance 95% (primary) and 90% (comparison).
  - Any decision on a withheld-family flow counts as an error; confident = conf >= 0.99.
  - Verdict on macro-F1 / rejection / ECE only; AUROC and confident errors are for interpretation.

One run = (pair, withheld families, seed, dropped features). Everything that is chosen (training,
temperature, rejection thresholds) uses source data only; the target is touched only at test time.

Output: results/runs/<tag>/metrics.json and results/runs/<tag>/model.pt (+ preprocessor.json, meta.json)

Run:  python -m src.protocol --pair cic --unknown Bot --seeds 42 43 44 45 46
      python -m src.protocol --pair cic --unknown Bot --seeds 42 --keep-features "Dst Port" --tag-suffix dstport
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn

from . import config as C
from .metrics import aurc, msp_log_score, selective_risk, softmax
from .model import MLP, Preprocessor, fit_temperature, predict_logits

RUNS = C.RESULTS / "runs"
CHUNK = 1_000_000
CONFIDENT = 0.99
TPRS = (0.95, 0.90)          # primary, comparison
PRIMARY_TPR = 0.95
PRIMARY_SCORE = "energy"
PRIMARY_SET = "moderate"
THRESHOLDS = {
    "lenient":  {"C1": 0.70, "C2": 0.30, "C3": 0.10},
    "moderate": {"C1": 0.80, "C2": 0.50, "C3": 0.05},
    "strict":   {"C1": 0.90, "C2": 0.80, "C3": 0.02},
}
HIGHER = {"C1": True, "C2": True, "C3": False}
REGIMES = ("in-distribution", "single stress", "joint stress")

# Dataset pairs. `families` = every family kept in the experiments of that pair; the withheld
# family is removed from it to give the known (closed-set) classes.
PAIRS = {
    "cic": {"source": "cic2017", "target": "cic2018",
            "families": ["Benign", "DoS", "DDoS", "BruteForce", "WebAttack", "PortScan", "Bot"],
            "drop": ["Dst Port"]},
    "nf": {"source": "nf_toniot_v3", "target": "nf_cic2018_v3",
           "families": ["Benign", "DoS", "DDoS", "BruteForce", "WebAttack", "PortScan",
                        "Backdoor", "MITM", "Ransomware"],
           "drop": ["L4_SRC_PORT", "L4_DST_PORT"]},
}


# ------------------------------------------------------------------------------------------- data
_cache = {}


def load(name, families):
    if name not in _cache:
        df = pd.read_parquet(C.PROCESSED / f"{name}.parquet")
        _cache[name] = df[df["family"].isin(families)].reset_index(drop=True)
    return _cache[name]


def split_source(df, known, seed):
    d = df[df["family"].isin(known)].reset_index(drop=True)
    train, rest = train_test_split(d, test_size=C.VAL_FRAC + C.TEST_FRAC, stratify=d["family"], random_state=seed)
    val, test = train_test_split(rest, test_size=C.TEST_FRAC / (C.VAL_FRAC + C.TEST_FRAC),
                                 stratify=rest["family"], random_state=seed)
    return train, val, test


def logits_of(model, prep, df):
    return np.concatenate([predict_logits(model, prep.transform(df.iloc[i:i + CHUNK]))
                           for i in range(0, len(df), CHUNK)]) if len(df) else np.zeros((0, 1), np.float32)


# --------------------------------------------------------------------------------------- training
def train_model(Xtr, ytr, Xva, yva, n_classes, seed, log):
    torch.manual_seed(seed)
    model = MLP(Xtr.shape[1], n_classes, C.HIDDEN, C.DROPOUT)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss()
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    best, best_state, bad, epochs = -1, None, 0, 0
    for epoch in range(1, C.MAX_EPOCHS + 1):
        model.train(); t0 = time.time()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), C.BATCH_SIZE):
            idx = perm[i:i + C.BATCH_SIZE]
            opt.zero_grad()
            loss_fn(model(Xtr_t[idx]), ytr_t[idx]).backward()
            opt.step()
        val_f1 = f1_score(yva, predict_logits(model, Xva).argmax(1), average="macro")
        log(f"  epoch {epoch:2d} val macro-F1 {val_f1:.4f} ({time.time() - t0:.0f}s)")
        epochs = epoch
        if val_f1 > best:
            best, bad = val_f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= C.PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, {"epochs_run": epochs, "best_val_macro_f1": float(best)}


# ---------------------------------------------------------------------------------------- metrics
def rejection_scores(logits, T):
    z = np.asarray(logits, np.float64)
    return {"msp": softmax(z, T).max(1), "energy": T * logsumexp(z / T, axis=1)}


def closed_set(logits, fam, classes, T):
    """Step 1/2 metrics on known-family flows; macro-F1 over the classes present."""
    cidx = {c: i for i, c in enumerate(classes)}
    y = pd.Series(fam).map(cidx).to_numpy()
    p = softmax(logits, T); pred = p.argmax(1)
    present = sorted(np.unique(y))
    b = cidx["Benign"]
    is_att = y != b
    out = {"n": int(len(y)), "accuracy": float((pred == y).mean()),
           "macro_f1": float(f1_score(y, pred, labels=present, average="macro")),
           "per_class_f1": dict(zip([classes[k] for k in present],
                                    map(float, f1_score(y, pred, labels=present, average=None)))),
           "auroc_ovr_macro": float(np.mean([roc_auc_score(y == k, p[:, k]) for k in present
                                             if 0 < (y == k).sum() < len(y)])),
           "binary_detection_rate": float((pred != b)[is_att].mean()) if is_att.any() else float("nan"),
           "binary_false_positive_rate": float((pred != b)[~is_att].mean())}
    if is_att.any() and (~is_att).any():
        out["binary_auroc"] = float(roc_auc_score(is_att, 1 - p[:, b]))
    return out


def open_set(logits, fam, unknown, classes, T, thr):
    """Step 3 on a mixed known + withheld set; thr[tpr][score] fixed on source validation."""
    cidx = {c: i for i, c in enumerate(classes)}
    unk = np.isin(fam, unknown)
    pred = logits.argmax(1)
    K = len(classes)
    y_open = np.where(unk, K, pd.Series(fam).map(cidx).fillna(K).astype(int).to_numpy())
    out = {"n_known": int((~unk).sum()), "n_unknown": int(unk.sum())}
    for name, s in rejection_scores(logits, T).items():
        r = {"auroc_known_vs_unknown": float(roc_auc_score(~unk, s))}
        for tpr in TPRS:
            rej = s < thr[str(tpr)][name]
            acc_unk = unk & ~rej
            r[f"tpr{int(tpr * 100)}"] = {
                "unknown_rejection_rate": float(rej[unk].mean()),
                "unknown_accepted_as_benign": float((pred[acc_unk] == cidx["Benign"]).sum() / unk.sum()),
                "unknown_accepted_as_attack": float((pred[acc_unk] != cidx["Benign"]).sum() / unk.sum()),
                "known_false_rejection_rate": float(rej[~unk].mean()),
                "open_set_macro_f1": float(f1_score(y_open, np.where(rej, K, pred),
                                                    labels=sorted(np.unique(y_open)), average="macro")),
            }
        out[name] = r
    return out


def stress(logits, fam, unknown, classes, T, msp_thr):
    """Step 4: calibration with withheld-family flows counted as always wrong (target confidence 0)."""
    cidx = {c: i for i, c in enumerate(classes)}
    unk = np.isin(fam, unknown)
    y = pd.Series(fam).map(cidx).fillna(-1).astype(int).to_numpy()
    p = softmax(logits, T); conf, pred = p.max(1), p.argmax(1)
    correct = (pred == y) & ~unk
    err = ~correct
    edges = np.linspace(0, 1, C.ECE_BINS + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    tgt = np.zeros_like(p); tgt[~unk, y[~unk]] = 1.0
    rank = msp_log_score(logits, T)
    acc = conf >= msp_thr
    return {"n": int(len(y)), "n_unknown": int(unk.sum()), "accuracy": float(correct.mean()),
            "mean_confidence": float(conf.mean()), "overconfidence_gap": float(conf.mean() - correct.mean()),
            "ece": float(ece), "brier": float(np.mean(np.sum((p - tgt) ** 2, axis=1))),
            "aurc": float(aurc(rank, err)),
            "risk@90cov": float(selective_risk(rank, err, 0.90)),
            "risk@95cov": float(selective_risk(rank, err, 0.95)),
            "confident_error_share": float((conf[err] >= CONFIDENT).mean()) if err.any() else 0.0,
            "deploy_coverage": float(acc.mean()),
            "deploy_selective_risk": float(err[acc].mean()) if acc.any() else 0.0}


def joint_pass(values):
    out = {}
    for tset, thr in THRESHOLDS.items():
        for reg in REGIMES:
            ok = {c: (values[reg][c] >= thr[c]) if HIGHER[c] else (values[reg][c] <= thr[c]) for c in thr}
            out[f"{tset}|{reg}"] = {"pass": ok, "passed": int(sum(ok.values())), "joint_pass": all(ok.values())}
    return out


def criteria_values(r, tpr_key, score=PRIMARY_SCORE):
    rej = lambda s: r["open_set"][s][score][tpr_key]["unknown_rejection_rate"]
    S = r["stress"]
    return {"in-distribution": {"C1": r["source_test"]["macro_f1"], "C2": rej("A"), "C3": S["S0"]["ece"]},
            "single stress": {"C1": r["target_known"]["macro_f1"], "C2": rej("A"),
                              "C3": max(S["S1"]["ece"], S["S2"]["ece"])},
            "joint stress": {"C1": r["target_known"]["macro_f1"], "C2": rej("B"), "C3": S["S3"]["ece"]}}


# -------------------------------------------------------------------------------------------- run
def evaluate_logits(classes, unknown, T, thr, L, F):
    """All of Steps 2-5 from logits. L/F: dicts of logits/families for 'val', 'test', 'src_unk', 'tgt'."""
    tk = np.isin(F["tgt"], classes)
    A = (np.concatenate([L["test"], L["src_unk"]]), np.concatenate([F["test"], F["src_unk"]]))
    B = (L["tgt"], F["tgt"])
    r = {"source_test": closed_set(L["test"], F["test"], classes, T),
         "target_known": closed_set(L["tgt"][tk], F["tgt"][tk], classes, T),
         "open_set": {"A": open_set(*A, unknown, classes, T, thr), "B": open_set(*B, unknown, classes, T, thr)}}
    msp_thr = thr[str(PRIMARY_TPR)]["msp"]
    r["stress"] = {"S0": stress(L["test"], F["test"], unknown, classes, T, msp_thr),
                   "S1": stress(L["tgt"][tk], F["tgt"][tk], unknown, classes, T, msp_thr),
                   "S2": stress(*A, unknown, classes, T, msp_thr),
                   "S3": stress(*B, unknown, classes, T, msp_thr)}
    r["criteria"] = {f"tpr{int(t * 100)}": criteria_values(r, f"tpr{int(t * 100)}") for t in TPRS}
    r["criteria_msp_interpretation"] = criteria_values(r, "tpr95", "msp")
    r["verdicts"] = {k: joint_pass(v) for k, v in r["criteria"].items()}
    return r


def run(pair, unknown, seed, drop, tag, split_seed=None):
    split_seed = seed if split_seed is None else split_seed
    out_dir = RUNS / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out_dir / "run.log", "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    P = PAIRS[pair]
    classes = [f for f in P["families"] if f not in unknown]
    t0 = time.time()
    np.random.seed(seed)
    src, tgt = load(P["source"], P["families"]), load(P["target"], P["families"])
    train, val, test = split_source(src, classes, split_seed)
    src_unk = src[src["family"].isin(unknown)]
    log(f"[{tag}] pair={pair} unknown={unknown} seed={seed} split_seed={split_seed} drop={drop}")
    log(f"  train/val/test {len(train):,}/{len(val):,}/{len(test):,} | source unknown {len(src_unk):,} | target {len(tgt):,}")

    cand = [c for c in train.columns if c not in ("label_raw", "family", *drop)]
    feats = [c for c in cand if train[c].nunique() > 1]
    prep = Preprocessor().fit(train, feats)
    cidx = {c: i for i, c in enumerate(classes)}
    ytr, yva = (d["family"].map(cidx).to_numpy().copy() for d in (train, val))
    Xtr, Xva = prep.transform(train), prep.transform(val)
    model, tr_info = train_model(Xtr, ytr, Xva, yva, len(classes), seed, log)
    del Xtr

    lva = predict_logits(model, Xva)
    T = fit_temperature(lva, yva)
    sc = rejection_scores(lva, T)
    thr = {str(t): {k: float(np.quantile(v, 1 - t)) for k, v in sc.items()} for t in TPRS}
    L = {"test": logits_of(model, prep, test), "src_unk": logits_of(model, prep, src_unk),
         "tgt": logits_of(model, prep, tgt)}
    F = {"test": test["family"].to_numpy(), "src_unk": src_unk["family"].to_numpy(), "tgt": tgt["family"].to_numpy()}

    r = evaluate_logits(classes, unknown, T, thr, L, F)
    # Diagnostic only: oracle temperature fitted on target labels (not deployable)
    tk = np.isin(F["tgt"], classes)
    idx = np.random.default_rng(seed).choice(np.flatnonzero(tk), min(500_000, tk.sum()), replace=False)
    T_or = fit_temperature(L["tgt"][idx], pd.Series(F["tgt"][idx]).map(cidx).to_numpy())
    r["diagnostic_oracle_T"] = {"T": T_or, "S1": stress(L["tgt"][tk], F["tgt"][tk], unknown, classes, T_or,
                                                       thr[str(PRIMARY_TPR)]["msp"]),
                                "S3": stress(L["tgt"], F["tgt"], unknown, classes, T_or, thr[str(PRIMARY_TPR)]["msp"])}
    r.update({"tag": tag, "pair": pair, "source": P["source"], "target": P["target"], "unknown": unknown,
              "classes": classes, "seed": seed, "split_seed": split_seed, "dropped_features": drop, "n_features": len(feats),
              "temperature": T, "rejection_thresholds": thr, "training": tr_info,
              "runtime_s": round(time.time() - t0, 1)})
    json.dump(r, open(out_dir / "metrics.json", "w"), indent=1)
    torch.save(model.state_dict(), out_dir / "model.pt")
    prep.save(out_dir / "preprocessor.json")
    json.dump({"classes": classes, "temperature": T, "hidden": C.HIDDEN, "dropout": C.DROPOUT,
               "features": feats}, open(out_dir / "meta.json", "w"), indent=1)

    v = r["criteria"]["tpr95"]
    for reg in REGIMES:
        ok = r["verdicts"]["tpr95"][f"{PRIMARY_SET}|{reg}"]
        log(f"  {reg:16s} C1 {v[reg]['C1']:.4f}  C2 {v[reg]['C2']:.4f}  C3 {v[reg]['C3']:.4f}  "
            f"-> {ok['passed']}/3 (moderate)")
    log(f"  T={T:.3f}  oracle T={T_or:.3f}  runtime {r['runtime_s']:.0f}s")
    logf.close()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="cic", choices=PAIRS)
    ap.add_argument("--unknown", nargs="+", default=["Bot"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--keep-features", nargs="*", default=[], help="features to keep despite the pair's drop list")
    ap.add_argument("--tag-suffix", default="")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--split-seed", type=int, default=None,
                    help="fix the data split (deep-ensemble members share one split, differ in init)")
    a = ap.parse_args()
    drop = [f for f in PAIRS[a.pair]["drop"] if f not in a.keep_features]
    for s in a.seeds:
        tag = f"{a.pair}_{'+'.join(a.unknown).lower()}_s{s}" + (f"_split{a.split_seed}" if a.split_seed is not None and a.split_seed != s else "")
        tag += f"_{a.tag_suffix}" if a.tag_suffix else ""
        if a.skip_existing and (RUNS / tag / "metrics.json").exists():
            print("skip", tag); continue
        run(a.pair, a.unknown, s, drop, tag, a.split_seed)


if __name__ == "__main__":
    main()
