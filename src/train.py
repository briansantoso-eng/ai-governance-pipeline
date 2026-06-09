"""
Stage 3 — Model Training & Prediction Logging
==============================================
Goal: train a classifier on the SQL features, then write EVERY prediction back
to SQL with enough metadata to audit it later.

POINTERS (write the code yourself):

1. Load features
   - Read sql/feature_engineering.sql as text, run it through your SQLAlchemy
     engine, and pull the result into a DataFrame
     (pandas `read_sql(query, engine)`).

2. Train
   - Train/test split, then a simple classifier — LogisticRegression or
     RandomForestClassifier from scikit-learn. Model complexity is NOT the point.

3. Log predictions to a `predictions` table — this is the governance part.
   Think about what columns the table needs BEYOND prediction_value:
     - the true label (so you can measure accuracy by group later)
     - model.predict_proba() confidence — why does logging confidence matter for
       governance? (low-confidence automated decisions may be unsuitable)
     - model_version / run_id — so you can trace which model made which call
     - created_at timestamp
     - the demographic columns (sex, race) — you'll need them in Stage 4
   Ask: how do you store a model_version so a future you can reproduce results?

4. Don't overwrite history
   - Each training run should ADD rows (new run_id), not wipe the table. The
     whole point is a longitudinal record you can monitor over time.

After this runs, your predictions table should let you answer "what did model
v2 predict for women on 2026-06-09, and how confident was it?" — purely in SQL.
"""


def main() -> None:
    # TODO: your Stage 3 code here
    raise NotImplementedError("Stage 3: train + log predictions")


if __name__ == "__main__":
    main()
