"""Central settings. Edit paths here (or pass --wesad / --physionet on the command line)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
WESAD_DIR = DATA_DIR / "WESAD"                     # contains S2/, S3/, ... S17/
# PhysioNet's ZIP unpacks to this folder name; it contains Wearable_Dataset/STRESS/...
PHYSIONET_DIR = DATA_DIR / "wearable-device-dataset-from-induced-stress-and-structured-exercise-sessions-1.0.1"
PROCESSED_DIR = ROOT / "processed"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

# WESAD subjects (S1 and S12 were dropped by the dataset authors)
WESAD_SUBJECTS = [f"S{i}" for i in range(2, 18) if i != 12]

# Windowing: 60 s windows, 30 s step (50 % overlap).
# Overlap is fine because all evaluation keeps each subject's windows together.
WINDOW_SEC = 60
STEP_SEC = 30

# Sampling rates
FS_CHEST = 700
FS_WRIST = {"ACC": 32, "BVP": 64, "EDA": 4, "TEMP": 4}

# WESAD label codes
WESAD_LABELS = {1: "baseline", 2: "stress", 3: "amusement"}

# PhysioNet subjects with known problems (data_constraints.txt):
#   S02 duplicated samples, f07 PPG/temperature covered by the dock.
PHYSIONET_EXCLUDE = ["S02", "f07"]

RANDOM_STATE = 42
