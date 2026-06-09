import pandas as pd
from datetime import datetime
from sqlalchemy import create_engine
from fairlearn.metrics import demographic_parity_difference, MetricFrame
from sklearn.metrics import accuracy_score

engine = create_engine("sqlite:///db/governance.db")

GROUP_COL  = "sex"
THRESHOLD  = 0.10   # max acceptable parity gap (we discussed 0.10)


def main() -> None:
    # 1. load predictions, focus on the most recent run
    df = pd.read_sql("SELECT * FROM predictions", engine)
    latest_run = df["run_id"].max()
    df = df[df["run_id"] == latest_run]

    # 2. per-group accuracy (the SQL/groupby-style view, via fairlearn)
    mf = MetricFrame(
        metrics=accuracy_score,
        y_true=df["true_label"],
        y_pred=df["prediction"],
        sensitive_features=df[GROUP_COL],
    )
    print("accuracy by group:")
    print(mf.by_group)

    # 3. quantify the bias — the headline fairness number
    dpd = demographic_parity_difference(
        y_true=df["true_label"],
        y_pred=df["prediction"],
        sensitive_features=df[GROUP_COL],   # which column? (we set it above)
    )

    # 4. verdict
    status = "PASS" if dpd <= THRESHOLD else "FAIL"

    # 5. write the flag to a queryable audit table
    flag = pd.DataFrame([{
        "run_id":       latest_run,
        "checked_at":   datetime.now().isoformat(),
        "metric":       "demographic_parity_difference",
        "group_column": GROUP_COL,
        "value":        dpd,
        "threshold":    THRESHOLD,
        "status":       status,
    }])
    flag.to_sql("bias_flags", engine, if_exists="append", index=False)

    print(f"\n{GROUP_COL}: demographic_parity_difference = {dpd:.3f} "
          f"(threshold {THRESHOLD}) -> {status}")


if __name__ == "__main__":
    main()
