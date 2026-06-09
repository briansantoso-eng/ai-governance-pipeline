import pandas as pd
from datetime import datetime
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

engine = create_engine("sqlite:///db/governance.db")


def main() -> None:
    # 1. Load the Step 2 features
    query = open("sql/Step 2 - feature_engineering.sql").read()
    df = pd.read_sql(query, engine)

    # 2. Split target from features
    y = df["income_label"]
    X = df.drop(columns=["income_label"])

    # encode the text columns into numbers (one-hot)
    X = pd.get_dummies(X, columns=["occupation", "education", "sex", "race", "age_band"])

    # 3. Train/test split — also split df.index so we can recover demographics later
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index, test_size=0.2, random_state=42
    )

    # 4. Train
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    # 5. Predict + get confidence
    preds = model.predict(X_test)
    confidence = model.predict_proba(X_test)[:, 1]   # prob of the POSITIVE class

    # 6. Build the predictions table with governance metadata
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    results = pd.DataFrame({
        "run_id":        run_id,
        "created_at":    datetime.now().isoformat(),
        "model_version": "rf_v1",
        "prediction":    preds,
        "confidence":    confidence,
        "true_label":    y_test.values,
        # demographics looked up from the ORIGINAL df by test index
        "sex":      df.loc[idx_test, "sex"].values,
        "race":     df.loc[idx_test, "race"].values,
        "age_band": df.loc[idx_test, "age_band"].values,
    })

    # 7. Append to predictions table (keep history across runs)
    results.to_sql("predictions", engine, if_exists="append", index=False)

    acc = (preds == y_test.values).mean()
    print(f"run {run_id}: logged {len(results)} predictions, accuracy {acc:.3f}")


if __name__ == "__main__":
    main()
