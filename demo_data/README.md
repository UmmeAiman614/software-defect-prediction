# Demonstration data (genuine NASA KC1 records)

All files directly in this folder were extracted **unchanged** from the
deduplicated bundled dataset `data/processed/kc1_processed.csv` (1,212 rows).
No feature value or defect label was invented, edited or synthesised. The
`module_id` column (`KC1-nnnn`, 1-based position in the deduplicated dataset)
is only a readable identifier; it is not a model feature and is ignored by the
app.

> **Random smoke-test files are separate.** The `random_tests/` subfolder
> contains additional valid and deliberately invalid files for testing the
> upload, validation and warning paths. Some of those files are synthetic edge
> cases. They are test inputs, **not** evaluation data; see
> `random_tests/README.md` for the expected behaviour of each file.

The saved `models/random_forest.joblib` pipeline was run against every file to
verify that it loads and predicts. Observed risk counts below are the **actual
model output at the default thresholds** (Low `< 0.30`, Medium `0.30–0.60`
inclusive, High `> 0.60`), not a guarantee: changing the thresholds, model or
risk policy changes the output.

| File | Rows | Ground-truth `defects`? | Suitable for prediction upload? | Required 21 metrics present? | Actual Random Forest output |
|---|---:|---|---|---|---|
| `sample_modules.csv` | 15 | **Yes** (`0` = Non-Buggy, `1` = Buggy; 12 / 3) | **No** — remove the target column first | Yes | 12 Low, 2 Medium, 1 High; p ∈ [0.0218, 0.7424] |
| `high_risk_examples.csv` | 10 | No | **Yes** | Yes | 10 High; p ∈ [0.9780, 0.9951] |
| `low_risk_examples.csv` | 10 | No | **Yes** | Yes | 10 Low; p ∈ [0.0000, 0.0035] |
| `batch_prediction_sample.csv` | 20 | No | **Yes** | Yes | 11 Low, 5 Medium, 4 High; p ∈ [0.0168, 0.8956] |

## What each file is for

- **`sample_modules.csv`** — a labelled sample for showing the teacher what a
  real KC1 record looks like (`defects` is the historical label). Use it on
  *Dataset Upload* / *Dataset Analysis*, **not** on *Bug Prediction*: the app
  deliberately rejects uploads that contain the target column.
- **`high_risk_examples.csv`** — ten genuine records selected because the
  saved model gave them the ten highest Buggy probabilities. Upload it on
  *Bug Prediction*, *Risk Analysis* and *Testing Priority* to show High-risk
  modules at the top of the queue.
- **`low_risk_examples.csv`** — ten genuine records with the ten lowest Buggy
  probabilities, for contrast. Upload after the high-risk file to show that
  the same model can produce Low risk for different real records.
- **`batch_prediction_sample.csv`** — twenty genuine records spread across the
  dataset (deterministic even spacing), giving a realistic mix of Low, Medium
  and High results plus the CSV download button.

## Reproduction

```bash
.venv/bin/python - <<'PY'
import pandas as pd
from src.prediction import load_model, load_feature_names, predict_batch
from src.utils import DEFAULT_RISK_THRESHOLDS
features = load_feature_names()
model = load_model("random_forest")
frame = pd.read_csv("demo_data/batch_prediction_sample.csv")
results, warnings = predict_batch(model, frame, features, thresholds=DEFAULT_RISK_THRESHOLDS)
print(results[["module", "prediction", "buggy_probability", "risk_level"]].to_string(index=False))
print("warnings:", warnings)
PY
```
