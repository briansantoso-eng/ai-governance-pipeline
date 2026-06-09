# AI Model Governance & Monitoring Pipeline

An end-to-end ML pipeline that trains a model, logs every prediction to SQL,
monitors for data drift and demographic bias over time, and auto-generates a
model card. Built to demonstrate **ML engineering + data governance** in one place.

**Stack:** Python · SQLite · scikit-learn · evidently · fairlearn · pandas / SQLAlchemy

---

## Why this project matters

Most ML portfolios stop at *"I trained a model and it got 85% accuracy."* That's
the easy 20%. In a regulated enterprise — banking, insurance, hiring, healthcare —
the model is the *least* scrutinised part. What an auditor, a regulator, or a risk
committee actually asks is:

- *Which exact rows did this model learn from, and can you prove it six months later?*
- *What did it predict for a specific person, and how confident was it?*
- *Does it treat demographic groups differently — and where did you write that down?*
- *Is it still behaving the same way it did at launch, or has the world drifted?*

This project builds the layer that answers those questions. The model itself is
deliberately boring; the **audit trail, fairness checks, and self-documenting model
card** are the point. That governance layer is what separates a data scientist who
can train a model from an ML engineer who can *ship one into a regulated system*.

The headline result is intentional: the model **fails a fairness check**, and the
pipeline *catches and records that failure automatically* rather than hiding it.
Governance you only trust when it's bad news is governance worth having.

---

## Pipeline stages

| Stage | Script | What it does |
|-------|--------|--------------|
| 0 | `src/Step 0 - exploration.py` | **Look before you transform** — read-only scan of the raw data that surfaces the quirks driving every later decision |
| 1 | `src/Step 1 - ingest.py` | Load dataset → write to SQL with an audit-friendly schema |
| 2 | `sql/Step 2 - feature_engineering.sql` | Build ML features in SQL (window functions, aggregates) + clean missing data |
| 3 | `src/Step 3 - train.py` | Train a classifier, log every prediction + metadata to SQL |
| 4 | `src/Step 4 - monitor.py` | Query predictions → flag demographic bias, write verdict to `bias_flags` |
| 5 | `src/Step 5 - generate_model_card.py` | Pull stats from SQL → emit `MODEL_CARD.md` |
| 6 | `src/Step 6 - drift.py` | Score a shifted population as a new batch → detect data drift with `evidently` |

> Files are run as standalone scripts (the `Step N - ` names contain spaces, so
> they're executed, not imported): `python "src/Step 1 - ingest.py"`.

---

## How the data is read, cleaned, and separated

### Read: straight from source into SQL — no loose CSVs

Stage 1 pulls UCI Adult directly via `ucimlrepo` and writes it into a single
SQLite file, `db/governance.db`. There is **no CSV sitting in a folder** for
someone to silently edit. The database file *is* the source of truth, and every
later stage reads from it with `pandas.read_sql(...)`. Provenance starts at ingestion.

### Raw vs. processed: two separate tables, on purpose

This is a core governance decision, not a style choice:

| | `raw_data` (Stage 1) | feature query / `predictions` (Stages 2–3) |
|---|---|---|
| **Contents** | Exactly what was ingested — warts, `?`s, and all | Cleaned, encoded, ML-ready values |
| **Mutated?** | **Never.** Append-only audit trail | Derived fresh each run |
| **Purpose** | *Prove* what entered the system | *Use* the data for modelling |

`raw_data` is treated as immutable evidence. Every row carries governance columns —
`batch_id`, `created_at` (ISO-8601 text so it sorts chronologically), and `source` —
so you can always answer *"which load did this row come from, and when?"* Cleaning
**never** touches it. Instead, the transformation lives in version-controlled SQL
(Stage 2), which means the cleaning logic is inspectable and reproducible by anyone
with DB access — not buried in a notebook's volatile memory. If an auditor asks
*"did you drop any rows?"*, the answer is a line of SQL in the repo, not a shrug.

### Cleaned: decisions justified by what Step 0 actually found

Step 0 is a read-only scan whose entire job is to *justify* the cleaning. It found
two traps that a naïve pipeline would walk straight into:

1. **The target has four values, not two.** `value_counts()` on `income` returned
   `<=50K`, `<=50K.`, `>50K`, **and** `>50K.` — the trailing-dot variants come from
   the dataset's test split. Encoding with `income = '>50K'` would have silently
   mislabelled **11,687** high earners as low. The fix is a pattern match:
   `CASE WHEN income LIKE '>50K%' THEN 1 ELSE 0 END`.

2. **Missing data hides in *two* forms.** The scan showed missing values stored
   both as SQL `NULL` *and* as the literal string `'?'` (sometimes `' ?'` with a
   leading space), across `workclass`, `occupation`, and `native-country`. Filtering
   on `IS NOT NULL` alone would leave ~1,800 junk rows behind. One condition catches
   all three cases at once:

   ```sql
   WHERE TRIM(occupation) != '?'        -- a real value passes
     AND TRIM(workclass) != '?'         -- '?' / ' ?' is stripped then rejected
     AND TRIM("native-country") != '?'  -- NULL → TRIM(NULL) is NULL → also dropped
   ```

   That dropped **3,620 rows (48,842 → 45,222)** — a deletion the model card reports
   honestly, because silently excluding people is itself a governance failure.

> **SQL gotcha worth knowing:** hyphenated columns (`hours-per-week`,
> `native-country`, …) must be double-quoted or SQL reads the hyphen as minus.

---

## Why Random Forest?

Because **for this project, model choice is deliberately a non-event** — and Random
Forest is the most honest "non-event" pick:

- **The governance layer is the deliverable, not accuracy.** A more exotic model
  (gradient boosting, a neural net) would add tuning noise without changing the
  story. Random Forest gives a strong baseline with essentially no tuning.
- **It's forgiving of mixed feature types.** After one-hot encoding the categorical
  columns (`occupation`, `education`, `sex`, `race`, `age_band`), a forest handles
  the resulting wide, sparse, mixed-scale feature space without needing the careful
  scaling/regularisation a logistic regression would.
- **It's robust and non-linear out of the box**, so it captures interactions
  (e.g. hours × occupation) without manual feature crosses — letting the *SQL*
  feature engineering (window functions like hours-vs-occupation-average) be the
  interesting part.

The point isn't *"Random Forest is best."* It's *"any reasonable model exposes the
same fairness problem — so let's not let model choice distract from the governance."*

---

## What the results tell us

From the most recent run (`MODEL_CARD.md` regenerates these from SQL):

| | Female | Male |
|---|---|---|
| n (test set) | 2,981 | 6,064 |
| predicted >50K rate | **7.2%** | **27.1%** |
| actual >50K rate | 12.3% | 30.7% |
| accuracy | 88.1% | 76.8% |

Overall accuracy is **0.805** — and on its own, that number is a lie of omission.
Three things the *governance* view reveals that a single accuracy score hides:

1. **A ~0.20 demographic-parity gap.** The model predicts "high earner" for men
   nearly **4× more often** than for women. `fairlearn` quantifies this at
   `demographic_parity_difference = 0.199`, which **exceeds our 0.10 threshold → FAIL**,
   written to the `bias_flags` table with a timestamp. The audit loop is closed.

2. **The model *amplifies* the imbalance.** Women truly earn >50K 12.3% of the time,
   but the model predicts it only 7.2% of the time — it doesn't just mirror a biased
   world, it makes the gap worse. (The raw data is already 2:1 male, which seeds the
   problem; the model compounds it.)

3. **The "accuracy paradox."** The model is *more* accurate on women (88% vs 77%) —
   but only because it predicts "low earner" for almost all of them, which is easy
   when 88% truly are. **High accuracy can mask unfairness.** This is the entire
   reason governance looks at per-group rates, not one headline number.

The takeaway isn't "fix the model." It's that the pipeline **surfaced, quantified,
and permanently recorded** a real fairness problem — exactly the evidence a regulator
would demand, produced automatically.

### Drift: catching a shifting world (Stage 6)

Bias is a snapshot; **drift** is the movie. Stage 6 simulates a realistic scenario —
*"six months after launch, the applicant pool has aged and works longer hours"* — by
scoring a deliberately skewed population as a second batch, then using `evidently` to
compare it against the launch baseline:

| feature | drift score | threshold | verdict |
|---------|-------------|-----------|---------|
| `confidence` | 0.254 | 0.10 | **DRIFT** |
| `age_band` | 0.229 | 0.10 | **DRIFT** |
| `prediction` | 0.073 | 0.10 | ok |
| `sex` | 0.048 | 0.10 | ok |
| `race` | 0.019 | 0.10 | ok |

The monitor **caught the aging population** (the `<25` share collapsed 16%→4%, `60+`
tripled 7%→23%) and the resulting shift in the model's confidence — while correctly
*not* false-alarming on `sex`/`race`, which didn't move. That selectivity is the
point: a monitor that flags everything is as useless as one that flags nothing. The
schema makes this possible — every prediction carries a `run_id`/`batch_id`, so any
two points in time are directly comparable.

---

## Dataset

UCI Adult Income — chosen specifically because it carries demographic features
(`sex`, `race`, `age`) that make the bias analysis in Stage 4 meaningful.
<https://archive.ics.uci.edu/dataset/2/adult>

## Getting started

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows PowerShell
pip install -r requirements.txt

python "src/Step 1 - ingest.py"            # load raw data into SQLite
python "src/Step 0 - exploration.py"       # (optional) inspect what landed
# Steps 2–5: feature query runs inside train.py; then:
python "src/Step 3 - train.py"             # train + log predictions
python "src/Step 4 - monitor.py"           # bias check → bias_flags
python "src/Step 5 - generate_model_card.py"   # write MODEL_CARD.md
python "src/Step 6 - drift.py"             # drifted batch → evidently report
```

## Repo layout

```text
ai-governance-pipeline/
├── data/        # raw dataset (gitignored)
├── db/          # SQLite database (gitignored)
├── sql/         # SQL feature-engineering queries
├── src/         # pipeline scripts (Step 0–5)
├── reports/     # generated drift/bias reports
├── MODEL_CARD.md
└── README.md
```

## Roadmap

- **Persist & version the model** — Stage 6 retrains to score the drifted batch;
  a production version would `joblib`-dump the trained model (tagged by
  `model_version`) so scoring is decoupled from training.
- **Record drift verdicts to SQL** — bias flags land in `bias_flags`; drift results
  currently live only in the HTML report. A `drift_flags` table would close that
  audit loop the same way.
- **Schedule monitoring** — run Stages 4 and 6 on a cron against fresh batches so
  bias/drift are tracked continuously, not just once.
