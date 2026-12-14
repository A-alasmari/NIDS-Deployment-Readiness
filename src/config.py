"""Central configuration for the deployment-readiness protocol."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_2017 = ROOT / "data" / "raw" / "cicids2017" / "MachineLearningCVE"
RAW_2018 = ROOT / "data" / "raw" / "cicids2018"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"

SEED = 42

# Attack families. Every raw label in both datasets maps to one of these.
# Known families: the closed-set classes the model is trained on.
KNOWN_FAMILIES = ["Benign", "DoS", "DDoS", "BruteForce", "WebAttack", "PortScan"]
# Withheld entirely from training -> used as "unknown" in the open-set test (Step 3).
UNKNOWN_FAMILIES = ["Bot"]
# Dropped from all experiments:
#  - Heartbleed: 11 flows in 2017, absent in 2018.
#  - Infiltration: 36 flows in 2017; doubtful labels in 2018. Cantone et al. (2024) excluded the
#    2018 Infiltration days for the same reason (label errors reported by Liu et al., 2022).
DROPPED_FAMILIES = ["Heartbleed", "Infiltration"]

# Destination port is a known shortcut feature that does not transfer across networks.
DROP_FEATURES = ["Dst Port"]

# Source split (stratified by family)
VAL_FRAC = 0.15   # early stopping + temperature scaling
TEST_FRAC = 0.15  # in-distribution test

# Training
BATCH_SIZE = 1024
MAX_EPOCHS = 30
PATIENCE = 4
LR = 1e-3
WEIGHT_DECAY = 1e-5
HIDDEN = [256, 128, 64]
DROPOUT = 0.2

# Calibration
ECE_BINS = 15
