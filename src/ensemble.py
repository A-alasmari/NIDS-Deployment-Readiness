"""Deep ensemble of the five Bot-withheld models (Lakshminarayanan et al., 2017).

Members share ONE data split (seed 42) and differ only in initialisation/shuffling (seeds 42-46), so the
source validation split used for the rejection thresholds was never seen in training by any member.
Each member keeps its own source temperature; the ensemble prediction is the average of the members'
calibrated probabilities. Rejection scores: MSP of the averaged probabilities, and the mean of the
members' energy scores. Everything else (metrics, criteria, thresholds) is identical to src/protocol.py.

Needs: results/runs/cic_bot_s42 and cic_bot_s{43..46}_split42 (python -m src.protocol --pair cic
       --unknown Bot --seeds 43 44 45 46 --split-seed 42)
Output: results/runs/cic_bot_ensemble5/metrics.json
Run: python -m src.ensemble
"""
import json

import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp
from sklearn.metrics import f1_score, roc_auc_score

from . import config as C
from . import protocol as P
from .metrics import softmax
from .model import MLP, Preprocessor

MEMBERS = ["cic_bot_s42"] + [f"cic_bot_s{s}_split42" for s in (43, 44, 45, 46)]
OUT = P.RUNS / "cic_bot_ensemble5"


def load_member(tag):
    d = P.RUNS / tag
    meta = json.load(open(d / "meta.json"))
    prep = Preprocessor.load(d / "preprocessor.json")
    m = MLP(len(prep.features), len(meta["classes"]), meta["hidden"], meta["dropout"])
    m.load_state_dict(torch.load(d / "model.pt"))
    return m, prep, meta


def member_outputs(members, df):
    """Averaged calibrated probabilities and mean energy over members."""
    p_sum, e_sum = None, None
    for m, prep, meta in members:
        z = P.logits_of(m, prep, df).astype(np.float64)
        T = meta["temperature"]
        p, e = softmax(z, T), T * logsumexp(z / T, axis=1)
        p_sum = p if p_sum is None else p_sum + p
        e_sum = e if e_sum is None else e_sum + e
    k = len(members)
    return p_sum / k, e_sum / k


def open_set_scores(probs, energy, fam, unknown, classes, thr):
    cidx = {c: i for i, c in enumerate(classes)}
    unk = np.isin(fam, unknown)
    pred = probs.argmax(1)
    K = len(classes)
    y_open = np.where(unk, K, pd.Series(fam).map(cidx).fillna(K).astype(int).to_numpy())
    out = {"n_known": int((~unk).sum()), "n_unknown": int(unk.sum())}
    for name, s in {"msp": probs.max(1), "energy": energy}.items():
        r = {"auroc_known_vs_unknown": float(roc_auc_score(~unk, s))}
        for tpr in P.TPRS:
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


def main():
    members = [load_member(t) for t in MEMBERS]
    classes = members[0][2]["classes"]
    pair = P.PAIRS["cic"]
    unknown = ["Bot"]
    src, tgt = P.load(pair["source"], pair["families"]), P.load(pair["target"], pair["families"])
    _, val, test = P.split_source(src, classes, 42)
    src_unk = src[src["family"].isin(unknown)]

    outs = {k: member_outputs(members, d) for k, d in
            {"val": val, "test": test, "src_unk": src_unk, "tgt": tgt}.items()}
    F = {"test": test["family"].to_numpy(), "src_unk": src_unk["family"].to_numpy(),
         "tgt": tgt["family"].to_numpy()}
    pv, ev = outs["val"]
    thr = {str(t): {"msp": float(np.quantile(pv.max(1), 1 - t)), "energy": float(np.quantile(ev, 1 - t))}
           for t in P.TPRS}

    # log of averaged probabilities as pseudo-logits with T = 1: softmax(log p) = p, and the
    # tie-free rank score becomes log(p_max / (1 - p_max)); used for every non-rejection metric.
    L = {k: np.log(np.clip(outs[k][0], 1e-300, None)) for k in ("test", "src_unk", "tgt")}
    tk = np.isin(F["tgt"], classes)
    A_p = np.concatenate([outs["test"][0], outs["src_unk"][0]])
    A_e = np.concatenate([outs["test"][1], outs["src_unk"][1]])
    A_f = np.concatenate([F["test"], F["src_unk"]])
    msp_thr = thr[str(P.PRIMARY_TPR)]["msp"]
    r = {"source_test": P.closed_set(L["test"], F["test"], classes, 1.0),
         "target_known": P.closed_set(L["tgt"][tk], F["tgt"][tk], classes, 1.0),
         "open_set": {"A": open_set_scores(A_p, A_e, A_f, unknown, classes, thr),
                      "B": open_set_scores(*outs["tgt"], F["tgt"], unknown, classes, thr)},
         "stress": {"S0": P.stress(L["test"], F["test"], unknown, classes, 1.0, msp_thr),
                    "S1": P.stress(L["tgt"][tk], F["tgt"][tk], unknown, classes, 1.0, msp_thr),
                    "S2": P.stress(np.concatenate([L["test"], L["src_unk"]]), A_f, unknown, classes, 1.0, msp_thr),
                    "S3": P.stress(L["tgt"], F["tgt"], unknown, classes, 1.0, msp_thr)}}
    r["criteria"] = {f"tpr{int(t * 100)}": P.criteria_values(r, f"tpr{int(t * 100)}") for t in P.TPRS}
    r["criteria_msp_interpretation"] = P.criteria_values(r, "tpr95", "msp")
    r["verdicts"] = {k: P.joint_pass(v) for k, v in r["criteria"].items()}
    r.update({"tag": OUT.name, "pair": "cic", "unknown": unknown, "classes": classes, "members": MEMBERS,
              "split_seed": 42, "rejection_thresholds": thr,
              "member_temperatures": [m[2]["temperature"] for m in members]})
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(r, open(OUT / "metrics.json", "w"), indent=1)
    v = r["criteria"]["tpr95"]
    for reg in P.REGIMES:
        print(f"{reg:16s} C1 {v[reg]['C1']:.4f}  C2 {v[reg]['C2']:.4f}  C3 {v[reg]['C3']:.4f}  "
              f"-> {r['verdicts']['tpr95'][f'moderate|{reg}']['passed']}/3")


if __name__ == "__main__":
    main()
