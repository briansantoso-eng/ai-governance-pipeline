# AI Model Governance & Monitoring Pipeline

I built an end-to-end ML pipeline that trains a model, logs every prediction to SQL,
checks it for demographic bias and data drift over time, and auto-generates a model
card. The model is the boring part on purpose — the point is the **governance layer**
around it.

**Stack:** Python · SQLite · scikit-learn · evidently · fairlearn · pandas / SQLAlchemy

---

## Why I built this

I didn't want to ship another "I trained a model and got 85% accuracy" portfolio
project. Anyone can do that part. The work that actually matters in a regulated
shop — finance, insurance, hiring, anything that touches people — is the stuff
*around* the model. The questions I get asked aren't "what's your F1 score," they're:

- Which exact rows did this thing learn from, and can I still prove it in six months?
- What did it predict for this specific person, and how sure was it?
- Does it treat groups differently — and where did I write that down?
- Is it still behaving like it did at launch, or has the world moved under it?

So I built the layer that answers those. And I made it land on an uncomfortable
result on purpose: **the model fails a fairness check, and the pipeline catches and
records that itself.** A governance system you only trust when the news is good is
useless. This one tells on the model.

---

## Pipeline stages

| Stage | Script | What it does |
|-------|--------|--------------|
| 0 | `src/Step 0 - exploration.py` | Look at the raw data *before* touching it — this is where I find the landmines |
| 1 | `src/Step 1 - ingest.py` | Pull the dataset → write to SQL with an audit-friendly schema |
| 2 | `sql/Step 2 - feature_engineering.sql` | Build features in SQL (window functions) + clean the missing data |
| 3 | `src/Step 3 - train.py` | Train the model, log *every* prediction + metadata to SQL |
| 4 | `src/Step 4 - monitor.py` | Flag demographic bias, write the verdict to `bias_flags` |
| 5 | `src/Step 5 - generate_model_card.py` | Pull stats from SQL → emit `MODEL_CARD.md` |
| 6 | `src/Step 6 - drift.py` | Score a shifted population as a new batch → detect drift with `evidently` |

> Run them as standalone scripts (the `Step N - ` names have spaces, so they're
> executed, not imported): `python "src/Step 1 - ingest.py"`.

---

## The real problems I hit (and how I solved them)

This is the part I actually care about. A clean tutorial dataset doesn't teach you
anything — the value is in the stuff that bites you. Here's what bit me.

### Problem 1: the target column lied about how many values it had

I assumed `income` had two values (`>50K`, `<=50K`). It has **four**. The dataset's
test split tacks a trailing dot on everything: `>50K.` and `<=50K.`. If I'd encoded
with `income = '>50K'` I'd have silently labelled **11,687** high earners as low
earners — no error, no warning, just a quietly broken target and a model learning
garbage.

I only caught it because Step 0 runs `value_counts()` on everything before I trust
it. The fix is a pattern match instead of an equals:

```sql
CASE WHEN income LIKE '>50K%' THEN 1 ELSE 0 END AS income_label
```

**Lesson I'm keeping:** never assume the shape of your label. Count it first.

### Problem 2: missing data was hiding in two different costumes

I expected missing values to be SQL `NULL`. Some were. But a big chunk were the
literal string `'?'` — and some of *those* had a leading space (`' ?'`). So three
different things all meant "missing" across `workclass`, `occupation`, and
`native-country`. A plain `IS NOT NULL` filter would've left ~1,800 junk rows in.

One condition per column kills all three forms at once:

```sql
WHERE TRIM(occupation) != '?'        -- real value passes
  AND TRIM(workclass) != '?'         -- '?' and ' ?' get trimmed then rejected
  AND TRIM("native-country") != '?'  -- NULL: TRIM(NULL) is NULL, so it drops too
```

That drops **3,620 rows (48,842 → 45,222)**. And I report that drop in the model
card — quietly deleting 3,620 people *is itself* the kind of thing governance is
supposed to catch.

> SQL gotcha that cost me time: hyphenated columns (`hours-per-week`,
> `native-country`) have to be double-quoted, or SQL reads the hyphen as a minus
> sign and throws.

### Problem 3: keeping raw and processed data apart so I can prove what happened

I never clean the raw table. `raw_data` is append-only and immutable — it's evidence
of exactly what came in. Every row carries `batch_id`, `created_at` (ISO-8601 text so
it sorts right), and `source`, so I can always answer "which load did this row come
from." All the cleaning lives in **version-controlled SQL**, not a notebook cell I
ran once and lost.

| | `raw_data` | features / `predictions` |
|---|---|---|
| Contents | Exactly what came in — `?`s and all | Cleaned, encoded, ready to model |
| Mutated? | Never. Append-only | Rebuilt each run |
| Job | *Prove* what entered the system | *Use* the data |

If someone asks "did you drop any rows?" the answer is a line of SQL in the repo, not
a shrug. That's the whole reason I did the feature engineering in SQL instead of
pandas — anyone with DB access can read and re-run the exact logic.

### Problem 4: high accuracy was hiding a bias problem

The model gets **80.5% accuracy**. On its own that number is a lie of omission. Break
it down by sex and it falls apart:

| | Female | Male |
|---|---|---|
| predicted >50K rate | **7.2%** | **27.1%** |
| actual >50K rate | 12.3% | 30.7% |
| accuracy | 88.1% | 76.8% |

Three things I learned reading this:

1. **~0.20 demographic-parity gap.** The model calls "high earner" for men nearly
   **4× more often** than for women. `fairlearn` puts it at `0.199` against my `0.10`
   threshold → **FAIL**, logged to `bias_flags` with a timestamp.
2. **It makes the bias worse.** Women actually earn >50K 12.3% of the time; the model
   only says so 7.2% of the time. It doesn't just mirror an unequal world, it amplifies it.
3. **The accuracy paradox.** It's *more* accurate on women (88%) — but only because it
   guesses "low earner" for nearly all of them, which is easy when 88% truly are. High
   accuracy can completely mask unfairness. That's *exactly* why I look at per-group
   rates instead of one headline number.

The point isn't "go fix the model." It's that the pipeline **found, measured, and
permanently recorded** the problem on its own.

### Problem 5: drift, and not crying wolf

Bias is a snapshot. **Drift** is what happens when the world moves after you ship. I
simulated a realistic one — *"six months in, the applicant pool got older and works
longer hours"* — by scoring a deliberately skewed batch and comparing it to the launch
baseline with `evidently`:

| feature | drift score | threshold | verdict |
|---------|-------------|-----------|---------|
| `confidence` | 0.254 | 0.10 | **DRIFT** |
| `age_band` | 0.229 | 0.10 | **DRIFT** |
| `prediction` | 0.073 | 0.10 | ok |
| `sex` | 0.048 | 0.10 | ok |
| `race` | 0.019 | 0.10 | ok |

It caught the aging population (`<25` collapsed 16%→4%, `60+` tripled 7%→23%) and the
confidence shift that came with it — and, just as important, **stayed quiet on `sex`
and `race`, which I didn't touch.** A monitor that flags everything is as useless as
one that flags nothing. This is only possible because every prediction carries a
`run_id`/`batch_id`, so any two points in time are directly comparable.

---

## Why Random Forest (and why I didn't agonise over it)

Model choice here is deliberately a non-event. I picked Random Forest because:

- The **governance layer is the deliverable**, not the accuracy. A fancier model adds
  tuning noise without changing the story.
- It **handles the messy feature space** out of the box — after one-hot encoding the
  categoricals, it doesn't need the careful scaling a logistic regression would.
- It's **non-linear for free**, so it picks up interactions (hours × occupation)
  without me hand-crafting them — which lets the *SQL* feature work be the interesting
  part.

Any reasonable model surfaces the same bias. So I didn't let the model choice become
the distraction.

---

## Getting started

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows PowerShell
pip install -r requirements.txt

python "src/Step 1 - ingest.py"                # load raw data into SQLite
python "src/Step 0 - exploration.py"           # (optional) eyeball what landed
python "src/Step 3 - train.py"                 # runs the feature SQL, trains, logs predictions
python "src/Step 4 - monitor.py"               # bias check → bias_flags
python "src/Step 5 - generate_model_card.py"   # write MODEL_CARD.md
python "src/Step 6 - drift.py"                 # drifted batch → evidently report
```

Dataset: [UCI Adult Income](https://archive.ics.uci.edu/dataset/2/adult) — I picked it
specifically because it has demographic columns (`sex`, `race`, `age`), which is what
makes the bias analysis worth doing.

## Repo layout

```text
ai-governance-pipeline/
├── data/        # raw dataset (gitignored)
├── db/          # SQLite database (gitignored)
├── sql/         # SQL feature-engineering queries
├── src/         # pipeline scripts (Step 0–6)
├── reports/     # generated drift/bias reports (gitignored)
├── MODEL_CARD.md
└── README.md
```

## What I'd do next

- **Persist + version the model.** Right now Step 6 retrains to score the drifted
  batch. In production I'd `joblib`-dump the trained model tagged by `model_version`
  so scoring is decoupled from training — you score with the *exact* model you shipped.
- **Log drift verdicts to SQL.** Bias flags already land in `bias_flags`; drift results
  only live in the HTML. A `drift_flags` table would close that loop the same way.
- **Schedule it.** Run the monitoring stages on a cron against fresh batches so bias
  and drift are tracked continuously, not just when I happen to run the script.
