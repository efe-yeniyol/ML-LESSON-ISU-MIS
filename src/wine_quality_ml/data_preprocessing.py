import pandas as pd
from sklearn.model_selection import train_test_split
from urllib.error import URLError

from .config import (
    BINARY_TARGET_COLUMN,
    DATA_PATH,
    DATA_URL,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


def load_dataset() -> pd.DataFrame:
    """Load the red wine quality dataset from local cache or UCI."""
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)

    try:
        df = pd.read_csv(DATA_URL, sep=";")
    except URLError as exc:
        raise RuntimeError(
            "Dataset could not be downloaded from UCI. "
            f"Download winequality-red.csv manually and place it at {DATA_PATH}."
        ) from exc

    df.to_csv(DATA_PATH, index=False)
    return df


def add_binary_target(df: pd.DataFrame) -> pd.DataFrame:
    """Convert quality scores to binary labels: 0=low, 1=high."""
    df = df.copy()
    df[BINARY_TARGET_COLUMN] = (df[TARGET_COLUMN] >= 6).astype(int)
    return df


def print_dataset_summary(df: pd.DataFrame) -> None:
    print("Dataset shape:", df.shape)
    print("\nFirst rows:")
    print(df.head())
    print("\nInfo:")
    print(df.info())
    print("\nDescribe:")
    print(df.describe())
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nBinary class distribution:")
    print(df[BINARY_TARGET_COLUMN].value_counts())


def detect_outliers_iqr(df: pd.DataFrame) -> pd.Series:
    numeric_df = df.select_dtypes(include="number")
    q1 = numeric_df.quantile(0.25)
    q3 = numeric_df.quantile(0.75)
    iqr = q3 - q1
    return ((numeric_df < (q1 - 1.5 * iqr)) | (numeric_df > (q3 + 1.5 * iqr))).sum()


def split_features_target(df: pd.DataFrame):
    X = df.drop(columns=[TARGET_COLUMN, BINARY_TARGET_COLUMN])
    y = df[BINARY_TARGET_COLUMN]

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
