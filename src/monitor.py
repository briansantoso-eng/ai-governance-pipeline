"""
Stage 4 — Drift & Bias Monitoring
==================================
Goal: query the predictions table and flag (a) demographic bias and (b) data
drift. Reach for SQL FIRST, then Python libraries for the heavy lifting.

POINTERS (write the code yourself):

1. Bias — do the first cut in SQL
   - Write a query that computes prediction rate and accuracy GROUPED BY a
     demographic column (sex, race). If the positive-prediction rate differs a
     lot across groups, that's your signal.
   - Then look into `fairlearn` (MetricFrame, demographic_parity_difference,
     equalized_odds_difference) to quantify it properly.
   - Decide: what gap is "too large"? Where do you record that a group FAILED a
     fairness threshold? (hint: a `bias_flags` table closes the audit loop)

2. Drift — compare two batches
   - You have batch_id / run_id on every row. Compare feature distributions
     between an older batch and a newer one.
   - Look into the `evidently` library — it produces an HTML drift report.
     Save it to reports/ (gitignored, but you can screenshot it for the README).

3. Make the output actionable
   - A monitoring run should end with a clear verdict: PASS, or a list of flags
     (which group, which metric, what value, what threshold). Think about where
     that verdict lives so it's queryable later, not just printed once.

Governance framing: this script is the evidence that the model is being watched
over time — exactly what an auditor or regulator would ask to see.
"""


def main() -> None:
    # TODO: your Stage 4 code here
    raise NotImplementedError("Stage 4: drift + bias monitoring")


if __name__ == "__main__":
    main()
