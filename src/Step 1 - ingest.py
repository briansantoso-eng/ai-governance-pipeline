import pandas as pd
from datetime import datetime         
from ucimlrepo import fetch_ucirepo
from sqlalchemy import create_engine

engine = create_engine("sqlite:///db/governance.db")


def main() -> None:
    # 1. Get the data
    adult = fetch_ucirepo(id=2) #only fetch Adult 
    df = pd.concat([adult.data.features, adult.data.targets], axis=1) #concatenate features and targets, join as columns (axis=1)

    # 2. Stamp governance columns (same value for the whole batch)
    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    df["batch_id"]   = batch_id
    df["created_at"] = datetime.now().isoformat()
    df["source"]     = "UCI Adult Dataset"

    # 3. Write to a raw table, appending so history is kept
    df.to_sql("raw_data", engine, if_exists="append", index=False)

    print(f"Wrote {len(df)} rows to raw_data (batch {batch_id})")


if __name__ == "__main__":
    main()