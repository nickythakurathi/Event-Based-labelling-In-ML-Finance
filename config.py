import os

# Dataset path (change if needed)
DATA_PATH = "data/modelB_combined_ml_ready.csv"

ID_COLS = ["permno", "qdate"]
TARGET_COL = "ret_q_next"

# Portfolio rules
TOP_Q = 0.90
BOT_Q = 0.10

# Minimum sample sizes
MIN_TRAIN_ROWS = 500
MIN_TEST_ROWS = 50

# Transaction costs
COST_BPS = 10

# Annualization
PERIODS_PER_YEAR = 4

# Model settings
RANDOM_STATE = 0

# Speed control
TEST_EVERY_N_QUARTERS = 4

# Output directory
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)
