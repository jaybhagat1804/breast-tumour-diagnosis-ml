"""Download the WDBC dataset, check it, and create the frozen train/test split.

Run once from the repository root:

    python -m src.data            # download (if missing), check, split
    python -m src.data --force    # download again and rebuild the split

Everyone else then uses load_train() / load_test(); nobody re-splits.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import urllib.request
from datetime import datetime, timezone

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config as C


# ---------------------------------------------------------------- download
def _from_uci() -> pd.DataFrame:
    with urllib.request.urlopen(C.UCI_DATA_URL, timeout=30) as resp:
        text = resp.read().decode("utf-8")
    cols = [C.ID_COL, C.DIAGNOSIS_COL] + C.FEATURES
    return pd.read_csv(io.StringIO(text), header=None, names=cols)


def _from_sklearn() -> pd.DataFrame:
    """Fallback: scikit-learn ships a copy of the same UCI WDBC data (without the ID column)."""
    from sklearn.datasets import load_breast_cancer

    d = load_breast_cancer()
    df = pd.DataFrame(d.data, columns=C.FEATURES)          # same column order as UCI
    # scikit-learn codes 0 = malignant, 1 = benign
    df.insert(0, C.DIAGNOSIS_COL, pd.Series(d.target).map({0: "M", 1: "B"}))
    df.insert(0, C.ID_COL, pd.NA)
    return df


def download_raw(force: bool = False) -> pd.DataFrame:
    """Return the raw dataset, downloading it to data/raw/wdbc.csv the first time."""
    if C.RAW_PATH.exists() and not force:
        return pd.read_csv(C.RAW_PATH)

    C.RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        df, source, url = _from_uci(), "UCI Machine Learning Repository", C.UCI_DATA_URL
    except Exception as err:                                   # no internet / UCI down
        print(f"[data] UCI download failed ({err!r}); using scikit-learn's bundled copy.")
        df, source, url = _from_sklearn(), "scikit-learn bundled copy of UCI WDBC", "sklearn.datasets.load_breast_cancer"

    df.to_csv(C.RAW_PATH, index=False)
    log = {
        "source": source,
        "url": url,
        "dataset_page": C.UCI_PAGE_URL,
        "doi": C.DATASET_DOI,
        "license": C.LICENSE,
        "accessed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "file": str(C.RAW_PATH.relative_to(C.ROOT)),
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "sha256": hashlib.sha256(C.RAW_PATH.read_bytes()).hexdigest(),
    }
    C.DOWNLOAD_LOG.write_text(json.dumps(log, indent=2))
    print(f"[data] saved {C.RAW_PATH.relative_to(C.ROOT)} from {source}")
    return df


# ---------------------------------------------------------------- checks
def validate(df: pd.DataFrame) -> None:
    """Fail loudly if the file is not the dataset we expect."""
    assert df.shape[0] == C.EXPECTED_ROWS, f"expected {C.EXPECTED_ROWS} rows, got {df.shape[0]}"
    missing_cols = set(C.FEATURES + [C.DIAGNOSIS_COL]) - set(df.columns)
    assert not missing_cols, f"missing columns: {missing_cols}"
    counts = df[C.DIAGNOSIS_COL].value_counts()
    assert counts.get("M") == C.EXPECTED_MALIGNANT and counts.get("B") == C.EXPECTED_BENIGN, counts
    assert df[C.FEATURES].isna().sum().sum() == 0, "unexpected missing values"


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Encode the label: malignant = 1 (positive class), benign = 0."""
    out = df.copy()
    out[C.TARGET] = (out[C.DIAGNOSIS_COL] == "M").astype(int)
    return out


# ---------------------------------------------------------------- split
def make_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 80/20 split. The test set is frozen: used once, at final evaluation."""
    df = add_target(df)
    train, test = train_test_split(
        df[C.FEATURES + [C.TARGET]],
        test_size=C.TEST_SIZE,
        stratify=df[C.TARGET],
        random_state=C.RANDOM_STATE,
    )
    C.TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(C.TRAIN_PATH, index=False)
    test.to_csv(C.TEST_PATH, index=False)
    return train, test


# ---------------------------------------------------------------- loaders for everyone
def load_raw() -> pd.DataFrame:
    return add_target(pd.read_csv(C.RAW_PATH))


def load_train() -> tuple[pd.DataFrame, pd.Series]:
    """Training split (455 rows). Use this for EDA, preprocessing choices, CV and tuning."""
    df = pd.read_csv(C.TRAIN_PATH)
    return df[C.FEATURES], df[C.TARGET]


def load_test() -> tuple[pd.DataFrame, pd.Series]:
    """Held-out test split (114 rows). Only for the single final evaluation in Task 3."""
    df = pd.read_csv(C.TEST_PATH)
    return df[C.FEATURES], df[C.TARGET]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="download again and rebuild the split")
    args = parser.parse_args()

    df = download_raw(force=args.force)
    validate(df)
    train, test = make_split(df)
    for name, part in [("train", train), ("test", test)]:
        share = part[C.TARGET].mean()
        print(f"[data] {name:5s}: {len(part):3d} rows | malignant {share:.1%} | benign {1 - share:.1%}")
    print("[data] done - data/processed/train.csv and test.csv are ready.")


if __name__ == "__main__":
    main()
