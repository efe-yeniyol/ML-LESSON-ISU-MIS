from pathlib import Path


RANDOM_STATE = 42
TEST_SIZE = 0.2

DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "wine-quality/winequality-red.csv"
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
DATA_PATH = DATA_DIR / "winequality-red.csv"

TARGET_COLUMN = "quality"
BINARY_TARGET_COLUMN = "quality_bin"
