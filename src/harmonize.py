"""Load CIC-IDS2017 and CSE-CIC-IDS2018 CSVs into one shared schema.

Output: data/processed/cic2017.parquet, data/processed/cic2018.parquet
  - 77 float32 flow features with 2018-style (CICFlowMeter-V3) names
  - label_raw: original label string
  - family:    harmonized attack family (see config)

Run: python -m src.harmonize
"""
import numpy as np
import pandas as pd

from . import config as C

META_2018 = ["Protocol", "Timestamp", "Flow ID", "Src IP", "Src Port", "Dst IP"]


def map_family(label: str) -> str:
    l = label.strip().lower()
    if l == "benign":
        return "Benign"
    if "ddos" in l or "loic" in l or "hoic" in l:
        return "DDoS"
    if l.startswith("dos"):
        return "DoS"
    if "portscan" in l:
        return "PortScan"
    if "web" in l or "xss" in l or "sql" in l:
        return "WebAttack"
    if "patator" in l or "bruteforce" in l:
        return "BruteForce"
    if l == "bot":
        return "Bot"
    if "infil" in l:
        return "Infiltration"
    if "heartbleed" in l:
        return "Heartbleed"
    raise ValueError(f"Unmapped label: {label!r}")


def schema_mapping():
    """Positional mapping 2017 column -> 2018 column. Both files come from
    CICFlowMeter and list features in the same order; 2017 repeats
    'Fwd Header Length' once and 2018 adds metadata columns."""
    f17 = next(C.RAW_2017.glob("*.csv"))
    f18 = next(C.RAW_2018.glob("Wednesday-14-02-2018*.csv"))
    cols17 = [c.strip() for c in open(f17, encoding="latin-1").readline().split(",")]
    cols18 = [c.strip() for c in open(f18).readline().split(",")]
    # drop the duplicate (second) 'Fwd Header Length' in 2017
    dup = [i for i, c in enumerate(cols17) if c == "Fwd Header Length"][1]
    cols17 = cols17[:dup] + cols17[dup + 1:]
    cols18 = [c for c in cols18 if c not in META_2018]
    assert len(cols17) == len(cols18), (len(cols17), len(cols18))
    mapping = dict(zip(cols17, cols18))
    # spot checks that the positional alignment is semantically right
    for a, b in [("Destination Port", "Dst Port"), ("Total Fwd Packets", "Tot Fwd Pkts"),
                 ("Flow Bytes/s", "Flow Byts/s"), ("Init_Win_bytes_forward", "Init Fwd Win Byts"),
                 ("min_seg_size_forward", "Fwd Seg Size Min"), ("Idle Min", "Idle Min"),
                 ("Label", "Label")]:
        assert mapping[a] == b, (a, mapping[a], b)
    return mapping


def clean(df: pd.DataFrame, features: list) -> pd.DataFrame:
    df = df[df["Label"].astype(str).str.strip() != "Label"]  # repeated header rows (2018)
    X = df[features].apply(pd.to_numeric, errors="coerce").astype(np.float64)
    X = X.replace([np.inf, -np.inf], np.nan)
    ok = X.notna().all(axis=1).to_numpy()
    out = X[ok].astype(np.float32)
    out["label_raw"] = df.loc[ok, "Label"].astype(str).str.strip().to_numpy()
    return out


def load_2017(mapping):
    parts = []
    for f in sorted(C.RAW_2017.glob("*.csv")):
        df = pd.read_csv(f, encoding="latin-1", low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        df = df.drop(columns="Fwd Header Length.1")  # pandas' name for the duplicate
        df = df.rename(columns=mapping)
        parts.append(clean(df, FEATURES))
        print(f"  2017 {f.name}: {len(parts[-1]):,} rows")
    return pd.concat(parts, ignore_index=True)


def load_2018():
    parts = []
    for f in sorted(C.RAW_2018.glob("*.csv")):
        df = pd.read_csv(f, usecols=FEATURES + ["Label"],
                         dtype=str, engine="pyarrow")
        df.columns = [c.strip() for c in df.columns]
        parts.append(clean(df, FEATURES))
        print(f"  2018 {f.name}: {len(parts[-1]):,} rows")
        del df
    return pd.concat(parts, ignore_index=True)


def finalize(df, name):
    n0 = len(df)
    df = df.drop_duplicates(ignore_index=True)
    df["family"] = df["label_raw"].map(map_family)
    print(f"{name}: {n0:,} rows -> {len(df):,} after dedup")
    print(df["family"].value_counts().to_string())
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(C.PROCESSED / f"{name}.parquet", index=False)


if __name__ == "__main__":
    mapping = schema_mapping()
    FEATURES = [v for v in mapping.values() if v != "Label"]
    C.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    pd.Series(mapping, name="cic2018").rename_axis("cic2017").to_csv(C.ARTIFACTS / "feature_mapping.csv")
    for name, loader in [("cic2017", lambda: load_2017(mapping)), ("cic2018", load_2018)]:
        if (C.PROCESSED / f"{name}.parquet").exists():
            print(f"{name}: already processed, skipping (delete the parquet to rebuild)")
        else:
            finalize(loader(), name)
