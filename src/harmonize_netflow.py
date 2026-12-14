"""Second dataset pair: NF-ToN-IoT-v3 -> NF-CSE-CIC-IDS2018-v3.

Both files share the NetFlow v3 feature set (Luay et al., 2026; v2 basis: Sarhan et al., 2022), produced
by the same extractor, so no feature mapping is needed (unlike pair 1, where columns are matched by position).
Source: Hugging Face mirror keys-i/netFlow (Parquet conversion of the UQ open-access records,
DOIs 10.48610/44D7C5E and 10.48610/ECE9B83).

Removed columns (identity / capture-specific shortcuts, cf. Arp et al., 2022; Lew et al., 2026):
  IPV4_SRC_ADDR, IPV4_DST_ADDR, FLOW_START_MILLISECONDS, FLOW_END_MILLISECONDS, DNS_QUERY_ID (random id).
Ports stay in the parquet and are dropped at training time (PAIRS['nf']['drop'] in src/protocol.py),
mirroring the Dst Port decision of pair 1.

Output: data/processed/nf_toniot_v3.parquet, data/processed/nf_cic2018_v3.parquet
Run: python -m src.harmonize_netflow
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import config as C

RAW = C.ROOT / "data" / "raw" / "netflow_v3"
FILES = {"nf_toniot_v3": "NF-ToN-IoT-v3.parquet", "nf_cic2018_v3": "NF-CICIDS2018-v3.parquet"}
META = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "DNS_QUERY_ID",
        "Label", "Attack"]

FAMILY = {
    # NF-ToN-IoT-v3
    "benign": "Benign", "ddos": "DDoS", "dos": "DoS", "password": "BruteForce", "xss": "WebAttack",
    "injection": "WebAttack", "scanning": "PortScan", "backdoor": "Backdoor", "mitm": "MITM",
    "ransomware": "Ransomware",
    # NF-CSE-CIC-IDS2018-v3
    "ddos_attack-hoic": "DDoS", "ddos_attacks-loic-http": "DDoS", "ddos_attack-loic-udp": "DDoS",
    "dos_attacks-slowhttptest": "DoS", "dos_attacks-hulk": "DoS", "dos_attacks-goldeneye": "DoS",
    "dos_attacks-slowloris": "DoS", "ftp-bruteforce": "BruteForce", "ssh-bruteforce": "BruteForce",
    "brute_force_-web": "WebAttack", "brute_force_-xss": "WebAttack", "sql_injection": "WebAttack",
    "bot": "Bot", "infilteration": "Infiltration",
}


def build(name, fname):
    path = RAW / fname
    pf = pq.ParquetFile(path)
    cols = [c for c in pf.schema_arrow.names if c not in META]
    # column by column, straight to float32 (the full int64 frame does not fit next to its copies)
    data = {}
    ok = np.ones(pf.metadata.num_rows, bool)
    for c in cols:
        v = pf.read(columns=[c]).column(0).to_numpy().astype(np.float32)
        ok &= np.isfinite(v)
        data[c.strip()] = v
    labels = pf.read(columns=["Attack"]).column(0).to_pandas().astype(str).str.strip().to_numpy()
    out = pd.DataFrame({k: v[ok] for k, v in data.items()})
    del data
    out["label_raw"] = labels[ok]
    feats = [c.strip() for c in cols]
    n0 = len(out)
    out = out.drop_duplicates(ignore_index=True)
    out["family"] = out["label_raw"].str.lower().map(FAMILY)
    assert out["family"].notna().all(), out.loc[out["family"].isna(), "label_raw"].unique()
    print(f"{name}: {ok.size:,} rows, {n0:,} finite -> {len(out):,} after dedup | {len(feats)} features")
    print(out["family"].value_counts().to_string())
    out.to_parquet(C.PROCESSED / f"{name}.parquet", index=False)


if __name__ == "__main__":
    for name, f in FILES.items():
        if (C.PROCESSED / f"{name}.parquet").exists():
            print(name, "already processed (delete to rebuild)")
        else:
            build(name, f)
