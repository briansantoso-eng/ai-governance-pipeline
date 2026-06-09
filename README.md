# AI Model Governance & Monitoring Pipeline

An end-to-end ML pipeline that trains a model, logs every prediction to SQL,
monitors for data drift and demographic bias over time, and auto-generates a
model card. Built to demonstrate **ML engineering + data governance** in one place.

**Stack:** Python · SQLite · scikit-learn · evidently · fairlearn · pandas / SQLAlchemy

---

## Why this project

Most ML portfolios stop at "I trained a model." This one adds the layer a
regulated enterprise actually cares about: an audit trail of predictions,
fairness metrics broken down by demographic group, drift detection, and a
documented model card. That governance layer is the differentiator.

---

## Pipeline stages

| Stage | Script | What it does |
|-------|--------|--------------|
| 1 | `src/Step 1 - ingest.py` | Load dataset → write to SQL with an audit-friendly schema |
| 2 | `sql/Step 2 - feature_engineering.sql` | Build ML features in SQL (window functions, aggregates) |
| 3 | `src/Step 3 - train.py` | Train a classifier, log every prediction + metadata to SQL |
| 4 | `src/Step 4 - monitor.py` | Query predictions → flag drift + demographic bias |
| 5 | `src/Step 5 - generate_model_card.py` | Pull stats from SQL → emit `MODEL_CARD.md` |

## Dataset

UCI Adult Income — has demographic features (`sex`, `race`, `age`), which makes
the bias analysis in Stage 4 meaningful.
<https://archive.ics.uci.edu/dataset/2/adult>

## Getting started

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows PowerShell
pip install -r requirements.txt
python "src/Step 1 - ingest.py"
```

## Repo layout

```
ai-governance-pipeline/
├── data/        # raw dataset (gitignored)
├── db/          # SQLite database (gitignored)
├── sql/         # SQL feature-engineering queries
├── src/         # pipeline scripts
├── reports/     # generated drift/bias reports
├── MODEL_CARD.md
└── README.md
```
