"""
Step 6 — Data Drift Detection
=============================
Goal: demonstrate the second half of monitoring — detecting that the *population*
the model sees has shifted over time, not just that it's biased on one batch.

Scenario: "Six months after launch, the applicant pool has drifted — older, and
working longer hours." We simulate that by scoring a deliberately skewed sample,
log it as a NEW run_id (so the predictions table holds two real batches), then use
`evidently` to compare the reference batch vs the drifted one and flag which
features moved.

Run AFTER Step 3 has logged at least one baseline run.

Outputs:
  - a new run in the `predictions` table (the drifted batch)
  - reports/drift_report.html  (the evidently report)
"""

import pandas as pd
from datetime import datetime
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset

engine = create_engine("sqlite:///db/governance.db")

# Columns we compare for drift (those carried into the predictions table)
DRIFT_COLS = ["age_band", "sex", "race", "prediction", "confidence"]


def train_model():
    """Train the same RandomForest as Step 3 and return the model + encoded columns."""
    query = open("sql/Step 2 - feature_engineering.sql").read()
    df = pd.read_sql(query, engine)

    y = df["income_label"]
    X = df.drop(columns=["income_label"])
    X = pd.get_dummies(X, columns=["occupation", "education", "sex", "race", "age_band"])

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    return model, X.columns, df


def score_population(model, feature_cols, people: pd.DataFrame, run_id: str) -> pd.DataFrame:
    """Encode `people` the same way as training, score them, return a predictions frame."""
    X = people.drop(columns=["income_label"])
    X = pd.get_dummies(X, columns=["occupation", "education", "sex", "race", "age_band"])
    X = X.reindex(columns=feature_cols, fill_value=0)   # align to training columns

    preds = model.predict(X)
    confidence = model.predict_proba(X)[:, 1]

    return pd.DataFrame({
        "run_id":        run_id,
        "created_at":    datetime.now().isoformat(),
        "model_version": "rf_v1",
        "prediction":    preds,
        "confidence":    confidence,
        "true_label":    people["income_label"].values,
        "sex":      people["sex"].values,
        "race":     people["race"].values,
        "age_band": people["age_band"].values,
    })


def main() -> None:
    model, feature_cols, df = train_model()

    # --- simulate a population shift: skew HARD toward older + longer-hours people ---
    # raise the age/hours ratios to a high power so sampling strongly favours the
    # older, longer-hours tail — a pronounced "the applicant pool aged" drift
    weights = (df["age"] / df["age"].max()) ** 4 + (df["hours-per-week"] / df["hours-per-week"].max()) ** 4
    drifted = df.sample(n=9000, weights=weights, replace=True, random_state=7)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    scored = score_population(model, feature_cols, drifted, run_id)
    scored.to_sql("predictions", engine, if_exists="append", index=False)
    print(f"logged drifted batch as run {run_id} ({len(scored)} rows)")

    # --- reference = the earliest baseline run; current = the drifted batch ---
    all_preds = pd.read_sql("SELECT * FROM predictions", engine)
    runs = sorted(all_preds["run_id"].unique())
    reference = all_preds[all_preds["run_id"] == runs[0]][DRIFT_COLS]
    current   = all_preds[all_preds["run_id"] == run_id][DRIFT_COLS]
    print(f"comparing reference run {runs[0]} (n={len(reference)}) "
          f"vs drifted run {run_id} (n={len(current)})")

    # --- evidently drift report ---
    data_def = DataDefinition()
    ref_ds = Dataset.from_pandas(reference, data_definition=data_def)
    cur_ds = Dataset.from_pandas(current,   data_definition=data_def)

    report = Report([DataDriftPreset()])
    result = report.run(reference_data=ref_ds, current_data=cur_ds)
    result.save_html("reports/drift_report.html")
    print("wrote reports/drift_report.html")

    # --- quick text summary of the shift, so the verdict isn't only in HTML ---
    print("\n=== population shift (reference -> drifted) ===")
    for col in ["age_band", "prediction"]:
        ref_rate = reference[col].value_counts(normalize=True).round(3)
        cur_rate = current[col].value_counts(normalize=True).round(3)
        comp = pd.concat([ref_rate, cur_rate], axis=1, keys=["reference", "drifted"]).fillna(0)
        print(f"\n{col}:")
        print(comp.to_string())


if __name__ == "__main__":
    main()
