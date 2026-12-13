# Presentation Outline (12 slides) — CS-451 Final Project

**Topic:** AI-Based Software Defect Prediction and Risk Analysis System
**Tool:** PowerPoint / Google Slides / LibreOffice Impress, 12 slides, ~12 minutes.

All numbers below are the genuine measured results in
`reports/evaluation/evaluation_results.json`. Image suggestions point only to
files or pages that already exist — no screenshot has been fabricated.

---

## Slide 1 — Title

- **Title:** AI-Based Software Defect Prediction and Risk Analysis System
- **Subtitle:** CS-451 Artificial Intelligence — IIUI, Fall 2026
- **Footer:** Student name / registration number (fill in yourself), supervisor.
- **Visual:** simple bug icon + the words `NASA KC1 · Machine Learning · Streamlit`.
- **Say:** "I built a system that predicts whether a software module is likely
  to be buggy and ranks modules for testing."

## Slide 2 — Introduction

- Context: software defects cost time and money; testing everything is slow.
- Historical metrics can be used to learn from past projects.
- This project: 21 KC1 metrics → Buggy/Non-Buggy → probability → risk → priority.
- **Visual:** capture the **Home** page (`app.py`) showing the title and navigation.
- **Say:** "It is a decision-support tool, not a scanner and not a replacement
  for testing."

## Slide 3 — Problem statement

- Problem: QA teams cannot test every module deeply; defects are unevenly
  distributed.
- Need: estimate defect likelihood from measurable software attributes.
- Constraint: only real data; no synthetic records; no result editing.
- **Visual:** text-only slide with a simple flow `Metrics → Model → Risk → Queue`.
- **Say:** "The challenge is made harder by class imbalance: only 326 of 2,109
  raw rows are Buggy."

## Slide 4 — Objectives

1. Load and validate the real NASA KC1 CSV.
2. Explore the data and document duplicates/noise.
3. Train a Decision Tree baseline and a tuned Random Forest.
4. Evaluate with precision, recall, F1, AUC and confusion matrices.
5. Convert probability into Low/Medium/High risk.
6. Build a ten-page Streamlit app with CSV upload and export.
- **Visual:** numbered checklist.
- **Say:** "Every objective is backed by an implementation file and a test."

## Slide 5 — Existing problem and proposed solution

| Existing approach | Proposed solution |
|---|---|
| Test modules in arbitrary order | Rank by predicted Buggy probability |
| One Decision Tree can be unstable | Random Forest ensemble |
| Accuracy hides imbalanced classes | Buggy precision, recall, F1 and AUC |
| Manual risk judgement | Explicit, configurable probability thresholds |
| Ad-hoc scripts | Reproducible Pipelines with seed 42 + saved models |

- **Visual:** two-column table.
- **Say:** "The improvement is in the decision process and evaluation, not in
  inflating numbers."

## Slide 6 — Dataset description

- Source: NASA/PROMISE KC1 mirror, 153,640 bytes, SHA-256 `bdc2221d…e798`.
- Raw: **2,109 × 22** (21 metrics + `defects`); 1,783 Non-Buggy, 326 Buggy.
- After exact deduplication: **1,212 rows**, 315 Buggy / 897 Non-Buggy.
- 897 duplicates already exist in the upstream ARFF; two extra anomalous rows
  are in the CSV mirror. No invented records.
- **Visual:** `reports/figures/class_distribution.png` and a browser capture of
  **Dataset Analysis** showing "Duplicate rows 897".
- **Say:** "Exact duplicates were removed before splitting to prevent leakage;
  the raw file remains unchanged."

## Slide 7 — Methodology

1. Structural validation + HTML detection → 2. EDA → 3. deduplicate in memory
   → 4. stratified 80/20 split (969/243, seed 42) → 5. Pipeline: median
   imputation + scaling → 6. 5-fold stratified CV on training only → 7.
   one-shot test evaluation.
- `class_weight="balanced"`; no pre-split resampling.
- **Visual:** arrow flow diagram; optionally capture **Training & Model
  Comparison** protocol banner.
- **Say:** "Preprocessing is fitted inside each fold, so no test information
  leaks into training."

## Slide 8 — Machine Learning algorithms

| Model | Key settings | Role |
|---|---|---|
| Decision Tree | `gini`, `max_depth=10`, `min_samples_leaf=5`, balanced | baseline |
| Random Forest (final) | 200 trees, `max_features=0.5`, `min_samples_leaf=3`, balanced, seed 42 | tuned by GridSearchCV (16 × 5 = 80 fits) |

- Buggy = positive class; threshold `p ≥ 0.5` for the class prediction.
- **Visual:** capture the **Training & Model Comparison** page with the best
  parameters and CV table.
- **Say:** "The Random Forest averages many decorrelated trees, which reduces
  variance compared with the single tree."

## Slide 9 — Results and comparison

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 0.6214 | 0.3253 | 0.4286 | 0.3699 | 0.5597 |
| **Random Forest** | **0.6626** | **0.3827** | **0.4921** | **0.4306** | **0.6232** |

- Targets: F1 ≥ 0.40 ✅ · recall ≥ 0.50 ❌ (0.4921) · RF F1 > DT F1 ✅.
- **Visual:** `reports/figures/model_comparison.png`.
- **Say:** "I did not edit any value. Recall is just below target; a
  validation-only threshold of 0.45 gives 0.5556 recall and is reported as a
  secondary result."

## Slide 10 — Application screenshots

- Capture **four genuine screenshots** (no drawing/editing):
  1. `Bug Prediction` after uploading `demo_data/batch_prediction_sample.csv`
     (20 rows, probability column visible).
  2. `Risk Analysis` after uploading `demo_data/high_risk_examples.csv` (High
     group + Medium warning).
  3. `Testing Priority` showing the ranked queue and both download buttons.
  4. `Evaluation` showing the metrics table and a confusion matrix.
- Save to `reports/screenshots/` as `01_prediction.png`, `02_risk.png`,
  `03_priority.png`, `04_evaluation.png`.
- **No screenshots are bundled here** because no browser/screenshot tool is
  available in this environment. See `reports/PROJECT_DEMO_GUIDE.md` for manual
  capture instructions.
- **Say:** "These are live outputs of the saved model, not mock-ups."

## Slide 11 — Limitations

- One historical project, 1,212 unique modules; limited generalisation.
- 20 identical-metric pairs have conflicting labels → label noise.
- Default recall 0.4921; false negatives = 32 real buggy modules missed.
- Impurity feature importance is not causal; correlated metrics share credit.
- Risk probabilities are estimates; Low does not mean bug-free.
- app has no authentication; risk thresholds are policy decisions.
- **Visual:** `reports/figures/confusion_matrix_random_forest.png` and the
  `Evaluation` page's honest interpretation block.
- **Say:** "I report the weak result openly instead of tuning the test set."

## Slide 12 — Conclusion and future work

- Conclusion: a reproducible real-data ML pipeline plus a usable Streamlit
  decision-support app; RF F1 0.4306 > DT 0.3699.
- Future work: validate on other NASA projects; calibration and cost-sensitive
  thresholds chosen on validation data; CI tests; authentication before public
  hosting.
- **Visual:** `reports/figures/feature_importance.png` (discussion starter) and
  a final "Thank you / Questions?" slide element.
- **Say:** "The system prioritises testing effort; the final decision stays
  with the engineer."

---

## Speaker notes on honesty

- Never claim the deployed recall meets 0.50. The 0.45 threshold result is
  explicitly secondary and was selected from training-fold statistics.
- Never say a Low-risk module has no bugs.
- Never present feature importance as proof of cause.
- If asked about screenshots, explain that live app output was verified with
  automated page tests (10/10) and that captures are added manually.
