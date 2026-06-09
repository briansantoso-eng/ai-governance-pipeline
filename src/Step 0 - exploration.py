"""
Step 0 — Data Exploration
=========================
Goal: LOOK at the raw data before transforming it. Every cleaning decision in
Step 2 (which rows to drop, how to encode the target) should be justified by
something you actually observed here — not assumed.

Run AFTER Step 1 (ingest), since it reads the `raw_data` table from SQLite.

This script is read-only: it never writes to the database. It just reports what
the data looks like and flags the quirks that drove later decisions.
"""

import pandas as pd
from sqlalchemy import create_engine

engine = create_engine("sqlite:///db/governance.db")


def main() -> None:
    df = pd.read_sql("SELECT * FROM raw_data", engine)

    print("=== SHAPE ===")
    print(df.shape, "\n")

    print("=== FIRST ROWS ===")
    print(df.head(), "\n")

    print("=== COLUMNS / TYPES / NON-NULL COUNTS ===")
    df.info()
    print()

    print("=== NUMERIC SUMMARY ===")
    print(df.describe(), "\n")

    # --- Quirk 1: the target column has FOUR values, not two ---------------
    # The trailing-dot variants ('>50K.', '<=50K.') come from the dataset's
    # test split. Encoding with `income = '>50K'` would silently mislabel them,
    # which is why Step 2 uses `income LIKE '>50K%'`.
    print("=== TARGET VALUES (income) ===")
    print(df["income"].value_counts(), "\n")

    # --- Quirk 2: missing data hides in TWO forms (NULL and literal '?') ----
    # If you only filter `IS NOT NULL`, you leave ~1,800 junk '?' rows behind.
    # This scan is what told us to drop on `TRIM(col) != '?'` in Step 2.
    print("=== MISSING DATA SCAN ===")
    nulls = df.isnull().sum()
    print("NULL counts:")
    print(nulls[nulls > 0], "\n")

    print("Literal '?' counts (after stripping whitespace):")
    for col in df.select_dtypes(include="object").columns:
        n = (df[col].astype(str).str.strip() == "?").sum()
        if n:
            print(f"  {col}: {n}")
    print()

    # --- Demographic spread (matters for the Step 4 bias analysis) ----------
    print("=== DEMOGRAPHIC SPREAD ===")
    print(df["sex"].value_counts(), "\n")
    print(df["race"].value_counts(), "\n")
    print("age:", df["age"].describe()[["min", "mean", "max"]].to_dict())


if __name__ == "__main__":
    main()
