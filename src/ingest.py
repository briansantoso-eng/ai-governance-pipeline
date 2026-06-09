"""
Stage 1 — Data Ingestion & SQL Storage
=======================================
Goal: load the UCI Adult dataset and write it to a SQLite database with a
schema designed for governance (an audit trail), not just for ML.

POINTERS (write the code yourself):

1. Get the data
   - `from ucimlrepo import fetch_ucirepo` is the easiest way to pull Adult.
   - Or download the CSV and read it with pandas. Either is fine.

2. Connect Python -> SQLite
   - Look at `sqlalchemy.create_engine("sqlite:///db/governance.db")`.
   - pandas `DataFrame.to_sql(...)` can write a frame straight to a table.

3. Design the schema for governance — this is the real exercise.
   Ask yourself:
   - Should raw and processed data live in the SAME table? Why might separating
     them ("raw_data" vs "features") matter for auditability?
   - What columns do you need BEYOND the dataset's own columns so that, six
     months from now, you can prove which rows came from which load?
       hint: created_at (timestamp), batch_id, source
   - SQLite has no native timestamp type — how will you store created_at so it
     sorts correctly? (look into storing ISO-8601 text)

4. Make it re-runnable
   - If you run this script twice, what happens to the table? Decide whether you
     append (with a new batch_id) or replace. `to_sql(if_exists=...)` controls this.

When this runs, you should be able to open db/governance.db and see your raw
table with a timestamp + batch_id on every row.
"""


def main() -> None:
    # TODO: your Stage 1 code here
    raise NotImplementedError("Stage 1: write the ingestion logic")


if __name__ == "__main__":
    main()
