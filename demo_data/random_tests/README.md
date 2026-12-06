# Random smoke-test datasets

These files are **test inputs**, not evaluation data. They are kept separate
from the genuine demonstration files in the parent folder so the two cannot be
confused.

- The valid mixed/complexity/reordered files are random samples of real,
  unlabelled feature rows from `data/processed/kc1_processed.csv` (fixed pandas
  seeds). No `defects` label is included.
- `random_edge_values_8.csv` is synthetic: it uses column percentiles
  (0/25/50/75/100%), an all-zero row, and alternating minimum/maximum values to
  stress-test the input path. It is not a real module sample.
- `negative_values_warning.csv` is a real random sample with two deliberately
  negative cells, to check the warning path.
- `module_id` is only a readable identifier. It is not a model feature.

## Valid files — should be accepted

All seven files below have the required 21 metric columns. The observed risk
counts use the current saved Random Forest and the default thresholds
(Low `< 0.30`, Medium `0.30–0.60`, High `> 0.60`). Retraining can change the
probabilities slightly; the important check is that upload and prediction work.

| File | Rows | What it tests | Observed risk mix (current model) |
|---|---:|---|---|
| `random_mixed_25.csv` | 25 | Ordinary mixed batch | 15 Low, 6 Medium, 4 High |
| `random_mixed_100.csv` | 100 | Larger mixed batch | 51 Low, 24 Medium, 25 High |
| `random_high_complexity_15.csv` | 15 | High complexity/effort group | 1 Low, 5 Medium, 9 High |
| `random_low_complexity_15.csv` | 15 | Low complexity/effort group | 9 Low, 3 Medium, 3 High |
| `random_edge_values_8.csv` | 8 | Percentile/min/max/zero edge values | 3 Low, 4 Medium, 1 High |
| `random_reordered_30.csv` | 30 | Shuffled column order | 18 Low, 6 Medium, 6 High |
| `negative_values_warning.csv` | 5 | Negative-value warning, not rejection | 1 Low, 1 Medium, 3 High |

Expected behaviors:

- **Bug Prediction**, **Risk Analysis**, and **Testing Priority** should score
  every valid file and offer the normal CSV download.
- **Dataset Upload** accepts these files as valid unlabelled metric data.
- `negative_values_warning.csv` should show a warning about `loc` and
  `branchCount`; it should still produce predictions.

## Invalid files — should be rejected with a clear message

| File | Problem | Expected message (current app) |
|---|---|---|
| `invalid_missing_column.csv` | Missing `branchCount` | “Missing required metric column(s): branchCount” |
| `invalid_non_numeric.csv` | `loc` contains `not-a-number` | “Non-numeric metric value(s) found in: loc” |
| `invalid_with_target.csv` | Contains the `defects` label | “Column 'defects' is the target label and must not be used as an input feature” |
| `invalid_empty.csv` | Header only, no rows | “The uploaded file contains no data rows” |

Use these to show that the app fails safely instead of producing a silent
prediction.

## Quick reproduction

```bash
.venv/bin/python - <<'PY'
import pandas as pd
from src.prediction import load_model, load_feature_names, predict_batch
from src.utils import DEFAULT_RISK_THRESHOLDS

model = load_model("random_forest")
features = load_feature_names()
frame = pd.read_csv("demo_data/random_tests/random_mixed_25.csv")
results, warnings = predict_batch(
    model, frame, features, strict_missing=True, thresholds=DEFAULT_RISK_THRESHOLDS
)
print(warnings)
print(results["risk_level"].value_counts())
print(results[["module", "prediction", "buggy_probability", "risk_level"]].head(10))
PY
```
