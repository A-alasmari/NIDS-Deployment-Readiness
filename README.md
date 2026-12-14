# A Unified Deployment-Readiness Protocol for Lightweight Network Intrusion Detection

Code, trained models and results for a joint evaluation of three deployment criteria on one lightweight intrusion detection model:

| | Criterion | Metric used for the verdict |
|---|---|---|
| C1 | Cross-dataset generalization (source-only, no fine-tuning) | macro-F1 on the target dataset |
| C2 | Open-set recognition of an attack family withheld from training | rejection rate of that family (energy score, threshold set at 95% acceptance of known flows) |
| C3 | Calibration | Expected Calibration Error (ECE, 15 bins) |

A model gets a **Joint Pass** only if it meets all three thresholds at once. Each criterion is measured under three regimes: in-distribution, single stress (domain shift *or* unknown attack) and joint stress (both together). Training, temperature scaling and rejection thresholds use source data only.

The evaluation design follows the deployment-oriented protocol recommended by Lew et al. (2026, [10.3389/frcmn.2026.1863367](https://doi.org/10.3389/frcmn.2026.1863367)).

## Results

Mean ± standard deviation over seeds. The last column counts the runs that reach a Joint Pass at the moderate thresholds (C1 ≥ 0.80, C2 ≥ 0.50, C3 ≤ 0.05).

| Experiment | Regime | C1 macro-F1 | C2 rejection | C3 ECE | Joint Pass |
|---|---|---|---|---|---|
| Pair 1, Bot withheld (5 seeds) | in-distribution | 0.987 ± 0.002 | 0.002 ± 0.002 | 0.0003 ± 0.0001 | 0/5 |
| | joint stress | 0.236 ± 0.007 | 0.001 ± 0.002 | 0.108 ± 0.002 | 0/5 |
| Pair 1, DDoS withheld (5 seeds) | in-distribution | 0.918 ± 0.006 | 0.451 ± 0.118 | 0.0005 ± 0.0002 | 2/5 |
| | joint stress | 0.239 ± 0.006 | 0.140 ± 0.181 | 0.111 ± 0.004 | 0/5 |
| Pair 2, DDoS withheld (3 seeds) | in-distribution | 0.791 ± 0.003 | 0.609 ± 0.189 | 0.002 ± 0.001 | 0/3 |
| | joint stress | 0.241 ± 0.003 | 0.001 ± 0.002 | 0.146 ± 0.014 | 0/3 |

No run reaches a Joint Pass under joint stress, at the lenient, moderate or strict thresholds. The full table, including the single-stress regime, the `Dst Port` ablation, the deep ensemble and the other threshold sets, is in [`results/summary_table.csv`](results/summary_table.csv).

- **Pair 1:** CIC-IDS2017 → CSE-CIC-IDS2018
- **Pair 2:** NF-ToN-IoT-v3 → NF-CSE-CIC-IDS2018-v3 (NetFlow v3 features)

## Repository layout

```
src/
  config.py                     families, dropped features, split and training settings
  harmonize.py                  pair 1: raw CSVs -> one shared schema
  harmonize_netflow.py          pair 2: NetFlow v3 files -> one shared schema
  model.py, metrics.py          MLP, preprocessing, temperature scaling, metrics
  step1_baseline.py ... step5_joint_pass.py
                                the protocol step by step (pair 1, Bot withheld, seed 42)
  protocol.py                   the whole protocol as one configurable run (used for all seeds and pairs)
  ensemble.py                   deep ensemble of five members
  aggregate.py                  mean, standard deviation and Joint Pass counts over runs
  extra_analysis.py, regime_scatter.py
                                additional figures
results/
  step*                         output of the step-by-step run
  runs/<tag>/                   metrics, trained model, preprocessor and log of every run
  summary*                      aggregated results
  extra/                        additional figures
artifacts/                      model and preprocessor of the step-by-step run
```

## Setup

The published results were produced on CPU with Python 3.14 and the package versions in `requirements.txt`. 32 GB of RAM is recommended; run one experiment at a time.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

The datasets are not redistributed here. The script below downloads about 8 GB from Hugging Face mirrors into `data/raw/` (on Windows, run it in Git Bash):

```bash
bash download_data.sh
python -m src.harmonize
python -m src.harmonize_netflow
```

Please follow the terms of the original providers and cite the datasets:

- CIC-IDS2017 and CSE-CIC-IDS2018: Sharafaldin et al. (2018), [10.5220/0006639801080116](https://doi.org/10.5220/0006639801080116)
- NetFlow v3 datasets: Luay et al. (2026), [10.1109/ACCESS.2026.3688204](https://doi.org/10.1109/ACCESS.2026.3688204)

## Reproducing the experiments

Run all commands from the repository root. They overwrite the published files in `results/`; add `--tag-suffix <name>` to `src.protocol` to keep both.

**Step-by-step run** (in this order):

```bash
python -m src.step1_baseline
python -m src.step2_cross_dataset
python -m src.step3_open_set
python -m src.step4_calibration_stress
python -m src.step5_joint_pass
```

**All runs:**

```bash
# Pair 1, about 5 minutes per seed
python -m src.protocol --pair cic --unknown Bot  --seeds 42 43 44 45 46
python -m src.protocol --pair cic --unknown DDoS --seeds 42 43 44 45 46

# Ablation: keep the destination port
python -m src.protocol --pair cic --unknown Bot --seeds 42 --keep-features "Dst Port" --tag-suffix dstport

# Deep ensemble: members share the data split of seed 42
python -m src.protocol --pair cic --unknown Bot --seeds 43 44 45 46 --split-seed 42
python -m src.ensemble

# Pair 2, about 17-35 minutes per seed
python -m src.protocol --pair nf --unknown DDoS --seeds 42 43 44
```

**Tables and figures:**

```bash
python -m src.aggregate
python -m src.extra_analysis
python -m src.regime_scatter
```

`src.aggregate` and `src.regime_scatter` read only the stored metrics, so they work without downloading the data.

## Notes

- `Infiltration` (doubtful labels) and `Heartbleed` (11 flows) are excluded from pair 1.
- The destination port is dropped in pair 1, and both ports in pair 2, because they are shortcut features tied to the capture network.
- The step-by-step version scores C2 with the better of MSP and energy. `protocol.py` always uses energy. Both give the same values for seed 42.
- `diagnostic_oracle_T` in the metrics is fitted on target labels. It is a diagnostic only and is never used for a verdict.
