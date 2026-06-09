import pandas as pd
from datetime import datetime
from sqlalchemy import create_engine

engine = create_engine("sqlite:///db/governance.db")


def main() -> None:
    # 1. load predictions, focus on the latest run
    preds = pd.read_sql("SELECT * FROM predictions", engine)
    latest = preds["run_id"].max()           # newest run_id
    preds = preds[preds["run_id"] == latest]

    # 2. overall stats — all PULLED, never hardcoded
    n         = len(preds)
    accuracy  = (preds["prediction"] == preds["true_label"]).mean()
    pred_rate = preds["prediction"].mean()
    model_version = preds["model_version"].iloc[0]
    train_date    = preds["created_at"].iloc[0][:10]   # YYYY-MM-DD

    # 3. raw-data provenance
    raw    = pd.read_sql("SELECT COUNT(*) AS n, source FROM raw_data", engine)
    raw_n  = int(raw["n"].iloc[0])
    source = pd.read_sql("SELECT DISTINCT source FROM raw_data", engine)["source"].iloc[0]

    # 4. per-group metrics (loop into markdown rows)
    by_group = (
        preds.assign(correct=(preds["prediction"] == preds["true_label"]))
             .groupby("sex")
             .agg(n=("prediction", "size"),
                  pred_rate=("prediction", "mean"),
                  accuracy=("correct", "mean"))
             .reset_index()
    )
    group_rows = ""
    for _, r in by_group.iterrows():
        group_rows += f"| {r['sex']} | {int(r['n'])} | {r['pred_rate']:.3f} | {r['accuracy']:.3f} |\n"

    # 5. fairness flags for this run (loop into markdown rows)
    flags = pd.read_sql(f"SELECT * FROM bias_flags WHERE run_id = '{latest}'", engine)
    flag_rows = ""
    for _, r in flags.iterrows():
        flag_rows += f"| {r['metric']} | {r['group_column']} | {r['value']:.3f} | {r['threshold']} | **{r['status']}** |\n"

    # 6. assemble the markdown
    card = f"""# Model Card — Income Classifier ({model_version})

_Auto-generated from SQL on {datetime.now().isoformat(timespec='seconds')}. Do not edit by hand._

## Model details
- **Version:** {model_version}
- **Type:** RandomForestClassifier
- **Training run:** {latest}
- **Trained:** {train_date}

## Training data
- **Source:** {source}
- **Rows ingested:** {raw_n:,}
- **Predictions evaluated (test set):** {n:,}
- _Note: rows with missing occupation/workclass/native-country were dropped during feature engineering._

## Intended use
Predicts whether an individual's annual income exceeds $50K from census features.
**Educational/demonstration use only — not for real decisions about people.**

## Metrics
- **Overall accuracy:** {accuracy:.3f}
- **Predicted >50K rate:** {pred_rate:.3f}

### By group (sex)
| group | n | pred >50K rate | accuracy |
|-------|---|----------------|----------|
{group_rows}
## Limitations / fairness
Fairness checks recorded in `bias_flags` for this run:

| metric | group | value | threshold | status |
|--------|-------|-------|-----------|--------|
{flag_rows}
"""

    with open("MODEL_CARD.md", "w", encoding="utf-8") as f:
        f.write(card)
    print(f"Wrote MODEL_CARD.md from run {latest}")


if __name__ == "__main__":
    main()
