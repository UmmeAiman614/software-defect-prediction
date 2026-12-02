# Project Demonstration Guide (for the CS-451 viva/teacher)

**Duration:** about 12–15 minutes. **App:** `streamlit run app.py` → `http://localhost:8501`.
Every number and file used below is real; nothing is staged or invented.

Before starting, keep these files ready in `demo_data/`:

| File | Use |
|---|---|
| `sample_modules.csv` | **labelled** reference sample (has `defects`) — for dataset steps only |
| `batch_prediction_sample.csv` | 20 genuine records for prediction upload |
| `high_risk_examples.csv` | 10 genuine records with the highest model probabilities |
| `low_risk_examples.csv` | 10 genuine records with the lowest model probabilities |

Do **not** upload `sample_modules.csv` to a prediction page: the app rejects the
target column by design. Use it only for dataset demonstration.

---

## Step 1 — Introduce the project

- **Page:** Home (`app.py`).
- **Click:** nothing; just wait for the app to load. On a fresh machine the
  spinner *"Preparing dataset and model artifacts…"* downloads the verified
  KC1 CSV and trains once.
- **Appears:** title, project description, dataset/model summary cards, sidebar
  navigation with eight pages.
- **Say:** "This is an AI-Based Software Defect Prediction and Risk Analysis
  System. It reads numerical software metrics for a module, predicts whether it
  is Buggy, gives a probability, converts that into Low/Medium/High risk, and
  produces a ranked testing queue. The Streamlit app only loads saved models —
  it does not retrain on every click."

## Step 2 — Explain the problem statement

- **Page:** Home.
- **Click:** expand any overview text in the sidebar/home content.
- **Appears:** problem description and objective list.
- **Say:** "Testing every module equally is expensive. Historically labelled
  metrics let us learn which modules are likely defective and focus QA effort.
  The class is imbalanced — only about 15% of the raw data is Buggy — so plain
  accuracy is misleading. We therefore emphasise Buggy recall and F1."

## Step 3 — Show the NASA KC1 dataset

- **Page:** `1_Dataset_Upload`.
- **Click:** **Load bundled NASA KC1 dataset for analysis**.
- **Appears:** green success message: `Loaded 2109 real KC1 rows from
  data/raw/kc1.csv`.
- **Say:** "This is the real NASA KC1 CSV from the documented PROMISE mirror,
  2,109 rows and 22 columns: 21 metric columns plus the `defects` label.
  `false` maps to Non-Buggy, `true` maps to Buggy. The raw file is unchanged;
  its SHA-256 is recorded in the README."

- **Optional demonstration of validation:** upload `sample_modules.csv` here →
  green `Valid dataset: 15 modules × 21 features`; then upload a file with the
  `defects` column removed and a text value to show the readable error.

## Step 4 — Explain software metrics

- **Page:** `1_Dataset_Upload` → expand **Required columns (exact names)**.
- **Appears:** comma-separated list of the 21 metrics.
- **Say:** "These are McCabe complexity measures (`v(g)`, `ev(g)`, `iv(g)`,
  `branchCount`), Halstead measures (`n`, `v`, `l`, `d`, `i`, `e`, `b`, `t`,
  operator/operand counts) and lines-of-code counts (`loc`, `lOCode`,
  `lOComment`, `lOBlank`, `locCodeAndComment`). The model learns patterns in
  these numbers; it never reads the source code text."

## Step 5 — Demonstrate dataset analysis

- **Page:** `2_Dataset_Analysis`, keep **Bundled NASA KC1 (raw)** selected.
- **Click:** scroll through sections 1–8.
- **Appears:** 15-row preview; metrics **Rows 2109**, **Columns 22**,
  **Duplicate rows 897**, **Missing cells 0**; missing-values table; JSON
  cleaning report; class-distribution bar chart (1,783 Non-Buggy vs 326 Buggy);
  descriptive statistics; correlation heatmap; class-wise box plots for `loc`,
  `v`, `e`, `branchCount`; IQR outlier table.
- **Say:** "EDA found 897 exact duplicates, already present in the upstream ARFF
  source, so we remove them in memory before splitting to prevent train/test
  leakage. We also keep 20 feature-identical rows with opposite labels and
  document them as label noise. Outliers are reported, not silently deleted."

## Step 6 — Show Decision Tree and Random Forest comparison

- **Page:** `3_Training_Comparison`.
- **Click:** expand **All 16 CV candidates (sorted by F1)**.
- **Appears:** protocol banner (80/20 split, seed 42, 5-fold CV on training only);
  969 train / 243 test; best CV F1 `0.4850`; CV table; best parameters
  (`n_estimators=200`, `max_features=0.5`, `min_samples_leaf=3`,
  `max_depth=None`); test comparison; overfitting table; target status table.
- **Say:** "The Decision Tree is the interpretable baseline (F1 `0.3699`). The
  Random Forest averages many decorrelated trees and reaches test F1 `0.4306`,
  so it is the final model. Best parameters were chosen by CV F1 using training
  data only; the test set was used once at the end. Recall `0.4921` is just
  below the proposed `0.50` target — we report that honestly."

## Step 7 — Upload a sample CSV

- **Page:** `4_Bug_Prediction`, tab **📦 Batch prediction (CSV)**.
- **Click:** **Browse files** → choose `demo_data/batch_prediction_sample.csv`.
- **Appears:** green `Predicted 20 modules in ~0.1 s.`, predictions table with
  `module`, `prediction`, `buggy_probability`, `risk_level`,
  `testing_priority`, `risk_explanation`, `recommended_action`.
- **Say:** "This CSV contains 20 genuine KC1 records with all 21 required
  columns and no target column. The module IDs come from the dataset row
  numbers; they are identifiers, not features. The app validates columns and
  numeric types before calling the saved pipeline."

## Step 8 — Demonstrate bug prediction

- **Page:** `4_Bug_Prediction`, switch to tab **✍️ Single module (manual)**.
- **Click:** change a few metrics (for example `loc` and `v(g)`), then
  **Predict this module**.
- **Appears:** three metric cards — Prediction, Buggy probability, Risk level —
  plus priority, explanation and recommended action.
- **Say:** "For a single module the same saved Random Forest pipeline is used.
  The prediction threshold is `p ≥ 0.50` for Buggy. Notice that changing
  complexity or size metrics can move the probability and the risk level."

## Step 9 — Show probability scores

- **Page:** `4_Bug_Prediction`, back to the batch tab with the uploaded sample.
- **Click:** hover/scan the `buggy_probability` column; optionally download the
  predictions CSV.
- **Appears:** probabilities spanning roughly `0.017` to `0.896` for this file.
- **Say:** "`predict_proba` returns the probability of the Buggy class; we use
  column index 1 because `classes_ == [0, 1]`. These are model estimates from
  historical patterns, not certainty. The download button exports every
  prediction exactly as shown."

## Step 10 — Explain Low, Medium and High risk

- **Page:** `5_Risk_Analysis`.
- **Click:** upload `demo_data/high_risk_examples.csv`; then upload
  `demo_data/low_risk_examples.csv`; optionally move the sidebar thresholds.
- **Appears:** risk distribution chart and table; High group (10 modules),
  Medium group with the warning **"Model unsure – manual review recommended."**,
  Low group; risk explanation block with current boundaries.
- **Say:** "Risk is derived from the same Buggy probability: Low `p < 0.30`,
  Medium `0.30 ≤ p ≤ 0.60`, High `p > 0.60`. Thresholds are configurable in the
  sidebar; any tuning must use validation folds, never the test set. Low risk
  means *lower relative priority*, not 'bug-free'. The high-risk file gives
  probabilities around `0.98–1.00`; the low-risk file gives `0.00–0.004`."

## Step 11 — Show testing priority

- **Page:** `8_Testing_Priority`.
- **Click:** upload `demo_data/batch_prediction_sample.csv`; click both
  download buttons.
- **Appears:** ranked queue sorted by descending probability, top-10 table,
  two CSV downloads (`testing_priority.csv`, `predictions_and_recommendations.csv`).
- **Say:** "The queue gives `priority_rank = 1` to the highest Buggy
  probability. A QA team can test the top of the list first. It prioritises
  effort; it does not replace full testing."

## Step 12 — Explain feature importance

- **Page:** `7_Feature_Importance`.
- **Click:** scroll the 21-row table and the bar chart.
- **Appears:** mean decrease in impurity for all 21 metrics (values sum to 1.0).
- **Say:** "These values show which metrics the Random Forest split on most in
  this dataset. They are **not** causal: KC1 metrics are correlated, so size
  and Halstead measures share importance. If `v(g)` ranks highly, that means
  the model found it useful here, not that reducing complexity guarantees the
  removal of defects."

## Step 13 — Show evaluation metrics and confusion matrix

- **Page:** `6_Evaluation`.
- **Click:** expand both classification reports; scroll to error analysis.
- **Appears:** 243 held-out modules; metrics table (RF: accuracy `0.6626`,
  precision `0.3827`, recall `0.4921`, F1 `0.4306`, AUC `0.6232`; DT: `0.6214`,
  `0.3253`, `0.4286`, `0.3699`, `0.5597`); two confusion-matrix images —
  DT `[[124,56],[36,27]]`, RF `[[130,50],[32,31]]`; 10 genuine misclassified
  examples out of 82 total errors.
- **Say:** "With Buggy as positive, RF found 31 of 63 real buggy modules
  (recall `0.4921`) and 31 of its 81 Buggy predictions were correct (precision
  `0.3827`). The 32 false negatives are missed defects — the most costly
  errors. Every number here comes from the single, untouched test set; nothing
  was edited to meet a target."

## Step 14 — Explain the limitations

- **Page:** `6_Evaluation` bottom section, then Home / `README.md` §11.
- **Click:** scroll to **5. Honest Interpretation**.
- **Appears:** F1/recall comparison, 32 false negatives and 50 false positives,
  and reasons for imperfect results.
- **Say:** "KC1 is one small historical project (1,212 unique modules) with
  26% Buggy after deduplication and 20 conflicting-label pairs. Metrics
  overlap, so separable signal is limited. Feature importance is not causal,
  risk probabilities are estimates, and the app has no authentication. A
  validation-only threshold of `0.45` reaches recall `0.5556`, but it is
  documented as a secondary result — the deployed model stays at `0.50` so
  genuine results are preserved."

---

## If something goes wrong during the demo

| Symptom | What to do |
|---|---|
| Setup spinner stays on screen | Check internet; the first boot downloads 153 KB and may train for ~1 minute |
| "validation failed: missing required metric column(s)" | Use one of the four files in `demo_data/` |
| "Column 'defects' is the target label" | You uploaded `sample_modules.csv` to a prediction page; use `batch_prediction_sample.csv` |
| No download button | Upload a file first; buttons appear only after successful prediction |
| Charts blank | Confirm `reports/figures/*.png` exist; run `python -m src.train` if not |

## Capturing genuine screenshots

No browser/screenshot tool is installed in this environment, so no screenshots
are bundled. To capture your own, run the app, press `F12` → **Rendering** →
**Capture screenshot** (`Ctrl+Shift+P` → "Screenshot"), or use the OS tool
(`gnome-screenshot`, `spectacle`, `flameshot`, or Windows `Win+Shift+S`) and save
the PNGs into `reports/screenshots/`. Use the mapping in
`reports/PRESENTATION_OUTLINE.md` to choose which page to capture for each slide.
Do not draw or edit the images — keep them as genuine captures.
