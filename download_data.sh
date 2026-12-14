#!/usr/bin/env bash
# Downloads the raw data of both dataset pairs into data/raw/ (about 8 GB). Interrupted downloads resume on rerun.
#   Pair 1: CIC-IDS2017 (MachineLearningCSV) and CSE-CIC-IDS2018 (processed CSVs)
#   Pair 2: NF-ToN-IoT-v3 and NF-CSE-CIC-IDS2018-v3 (NetFlow v3, Parquet)
# All files come from Hugging Face mirrors of the original releases.
set -e
mkdir -p "$(dirname "$0")/data/raw"
cd "$(dirname "$0")/data/raw"
mkdir -p cicids2017 cicids2018 netflow_v3
get() {  # <file> <url>; downloads to <file>.part so finished files are skipped and partial ones resume
  [ -f "$1" ] || { curl -fsSL --retry 5 -C - -o "$1.part" "$2" && mv "$1.part" "$1"; }
  echo "ok $1"
}

if [ ! -d cicids2017/MachineLearningCVE ]; then
  get cicids2017/MachineLearningCSV.zip \
    "https://huggingface.co/datasets/bencorn/CICIDS2017/resolve/main/csvs/MachineLearningCSV.zip"
  (cd cicids2017 && unzip -o -q MachineLearningCSV.zip)
fi

HF="https://huggingface.co/datasets/c01dsnap/CIC-IDS2018/resolve/main"
# "Thuesday" is the spelling used in the original release
for f in Wednesday-14-02-2018 Thursday-15-02-2018 Friday-16-02-2018 Wednesday-21-02-2018 Thursday-22-02-2018 \
         Friday-23-02-2018 Wednesday-28-02-2018 Thursday-01-03-2018 Friday-02-03-2018 Thuesday-20-02-2018; do
  get "cicids2018/${f}_TrafficForML_CICFlowMeter.csv" "$HF/${f}_TrafficForML_CICFlowMeter.csv"
done

NF="https://huggingface.co/datasets/keys-i/netFlow/resolve/main/data"
for f in NF-ToN-IoT-v3 NF-CICIDS2018-v3; do
  get "netflow_v3/${f}.parquet" "$NF/${f}.parquet"
done
echo DONE
