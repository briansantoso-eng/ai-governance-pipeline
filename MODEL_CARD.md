# Model Card — Income Classifier (rf_v1)

_Auto-generated from SQL on 2026-06-09T15:50:21. Do not edit by hand._

## Model details
- **Version:** rf_v1
- **Type:** RandomForestClassifier
- **Training run:** 20260609_154145
- **Trained:** 2026-06-09

## Training data
- **Source:** UCI Adult Dataset
- **Rows ingested:** 48,842
- **Predictions evaluated (test set):** 9,045
- _Note: rows with missing occupation/workclass/native-country were dropped during feature engineering._

## Intended use
Predicts whether an individual's annual income exceeds $50K from census features.
**Educational/demonstration use only — not for real decisions about people.**

## Metrics
- **Overall accuracy:** 0.805
- **Predicted >50K rate:** 0.205

### By group (sex)
| group | n | pred >50K rate | accuracy |
|-------|---|----------------|----------|
| Female | 2981 | 0.072 | 0.881 |
| Male | 6064 | 0.271 | 0.768 |

## Limitations / fairness
Fairness checks recorded in `bias_flags` for this run:

| metric | group | value | threshold | status |
|--------|-------|-------|-----------|--------|
| demographic_parity_difference | sex | 0.199 | 0.1 | **FAIL** |

