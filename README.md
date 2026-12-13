# AI Software Defect Prediction & Risk Analysis System

**CS-451 Artificial Intelligence — Final Semester Project, IIUI**

A reproducible, metrics-based machine-learning system that predicts whether a
software module is **Buggy** or **Non-Buggy**, estimates the probability of a
defect, assigns a **Low / Medium / High** risk level, and recommends which
modules should be tested first.

> **Scope note:** This is a *historical software defect prediction* system built
> on software metrics from the NASA KC1 dataset. It is **not** a vulnerability
> scanner and it does **not** scan source code.

---

## 1. Problem Statement

Testing every software module with equal effort is expensive. Historical
defect-prediction models use measurable product metrics (complexity, Halstead
metrics, lines of code) to estimate which modules are most likely to contain
defects, so QA effort can be prioritised. The challenge is severe class
imbalance (only ~15% of KC1 modules are Buggy) and the need for honest,
leakage-free evaluation.

## 2. Objectives

1. Build a genuine ML pipeline on the real NASA KC1 dataset — no synthetic data.
2. Train a Decision Tree baseline and a tuned Random Forest final model.
3. Use a stratified 80/20 split, 5-fold stratified CV on training data only,
   and a single final evaluation on the untouched test set.
4. Convert predicted probabilities into configurable risk levels and testing
   recommendations.
5. Deliver a polished Streamlit application with ten pages, a built-in user guide and CSV export.
6. Verify the system with automated tests and report real latency measurements.

## 3. Technologies

Python 3 · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Streamlit ·
Joblib · SciPy · Pytest · Git/GitHub. No MERN, Node.js, React, PHP, Java or
external LLM API is used.

## 4. Dataset

- **Primary file:** `data/raw/kc1.csv` (2,109 rows, 21 metrics + `defects`)
- **Source:** <https://github.com/ApoorvaKrisna/NASA-promise-dataset-repository/blob/main/kc1.csv>
- **Origin:** NASA KC1 from the PROMISE Software Engineering Repository,
  University of Ottawa (<http://promise.site.uottawa.ca/SERepository/datasets-page.html>)
- **Downloaded:** 2026-11-24 · SHA-256:
  `bdc2221d5490243bd033baaf35a1a906a460cd88a54444dfe8be92aba430e798`
- **Target:** `defects` — `false` → Non-Buggy (0), `true` → Buggy (1)
- **Class distribution:** 1,783 Non-Buggy (84.54%), 326 Buggy (15.46%)

The raw file is preserved unchanged. Full provenance, alternative sources that
were *inspected but not mixed*, and acknowledgement text are in
[`data/README.md`](data/README.md).

### Metric families

| Family | Features |
|---|---|
| McCabe complexity | `v(g)`, `ev(g)`, `iv(g)`, `branchCount` |
| Halstead complexity | `n`, `v`, `l`, `d`, `i`, `e`, `b`, `t`, `uniq_Op`, `uniq_Opnd`, `total_Op`, `total_Opnd` |
| Lines of code | `loc`, `lOCode`, `lOComment`, `lOBlank`, `locCodeAndComment` |

No row index is used as a feature; `loc` is the genuine lines-of-code metric.

## 5. Installation (Kali Linux, no sudo required)

The environment used had Python 3.13 without `pip`/`ensurepip`, so pip was
bootstrapped into a local virtual environment:

```bash
cd ~
git clone <YOUR_GITHUB_REPO_URL> software-defect-prediction
cd software-defect-prediction

# Create venv without the missing system ensurepip, then bootstrap pip locally
python3 -m venv --without-pip .venv
curl -sSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
.venv/bin/python /tmp/get-pip.py

# Install dependencies
.venv/bin/python -m pip install -r requirements.txt
```

On a system where `python3-venv` is already installed, the simpler form works:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The raw dataset and trained binaries are intentionally gitignored, so a fresh
clone must download the data and regenerate the artifacts:

```bash
mkdir -p data/raw
curl -sSL https://raw.githubusercontent.com/ApoorvaKrisna/NASA-promise-dataset-repository/main/kc1.csv -o data/raw/kc1.csv
sha256sum data/raw/kc1.csv
# expected: bdc2221d5490243bd033baaf35a1a906a460cd88a54444dfe8be92aba430e798

.venv/bin/python -m src.train   # writes models/ and reports/ artifacts
.venv/bin/python -m pytest tests/ -q
```

A fresh clone does **not** need the manual download or training steps above:
the app downloads and verifies the dataset, then trains once on first run via
`src/bootstrap.py`. See `DEPLOYMENT.md` for the full Streamlit Cloud guide.

## 6. Project Structure

```
software-defect-prediction/
├── app.py                         # Streamlit Home page / entry point
├── requirements.txt
├── README.md
├── DEPLOYMENT.md                  # Streamlit Cloud + local deployment guide
├── .gitignore
├── .streamlit/
│   └── config.toml                # light theme (navy, beige, off-white)
├── data/
│   ├── raw/kc1.csv                # unchanged downloaded dataset
│   ├── processed/                 # cleaned dataset (generated)
│   └── README.md                  # provenance & licence notes
├── demo_data/                     # genuine KC1 records for the demo
│   ├── README.md
│   ├── sample_modules.csv         # labelled reference (has defects)
│   ├── high_risk_examples.csv     # prediction upload (no target)
│   ├── low_risk_examples.csv      # prediction upload (no target)
│   ├── batch_prediction_sample.csv
│   └── random_tests/              # random valid + deliberately invalid smoke tests
├── models/                        # generated by training (gitignored binaries)
│   ├── decision_tree.joblib
│   ├── random_forest.joblib
│   └── model_metadata.json
├── src/
│   ├── bootstrap.py               # verified download + first-run training
│   ├── app_setup.py               # cached Streamlit bootstrap wrapper
│   ├── theme.py                   # shared colour palette
│   ├── ui.py                      # theme CSS and presentation helpers
│   ├── csv_utils.py               # safe upload parsing + sample CSV
│   ├── data_loader.py             # loading + structural validation
│   ├── preprocessing.py           # cleaning, target mapping, pipelines, split
│   ├── eda.py                     # real figures & statistics
│   ├── train.py                   # DT + tuned RF, orchestration entry point
│   ├── evaluate.py                # one-shot test evaluation, ROC & reports
│   ├── prediction.py              # saved-model loading, validation, prediction
│   ├── risk_analysis.py           # configurable risk engine
│   ├── utils.py                   # paths, constants, helpers
│   └── __init__.py
├── pages/                         # eight analysis pages + a user guide
├── reports/
│   ├── figures/                   # generated PNG charts (incl. ROC curve)
│   ├── evaluation/                # JSON/CSV evaluation artifacts
│   ├── error_analysis.csv
│   ├── FINAL_AUDIT_REPORT.md
│   ├── FINAL_SUBMISSION_CHECKLIST.md
│   ├── PROJECT_DEMO_GUIDE.md
│   ├── PRESENTATION_OUTLINE.md
│   ├── VIVA_PREPARATION.md
│   └── screenshots/               # genuine captures (see demo guide)
└── tests/                         # pytest suites (unit + AppTest page tests)
```

## 7. Models and Methodology

### Decision Tree (baseline)
`DecisionTreeClassifier(criterion="gini", max_depth=10, min_samples_leaf=5,
class_weight="balanced", random_state=42)` inside a Pipeline with median
imputation and scaling. Hyperparameters were fixed a priori; 5-fold CV was used
for reporting only.

### Random Forest (final)
`RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1)`
tuned with `GridSearchCV` over `n_estimators ∈ {200, 400}`,
`max_depth ∈ {None, 20}`, `min_samples_leaf ∈ {1, 3}`,
`max_features ∈ {"sqrt", 0.5}`, scoring = Buggy-class F1, 5-fold stratified CV.

**Why these parameters:** `class_weight="balanced"` addresses the 15% Buggy
class without resampling; 200–400 trees stabilise probabilities; depth and leaf
limits regularise overfitting; `sqrt`/`0.5` feature subsets decorrelate trees.

### Leakage controls

- Stratified 80/20 split with seed 42 happens **before** tuning.
- Imputation/scaling are Pipeline steps fit **inside each training fold only**.
- No resampling is performed before the split.
- Hyperparameters and risk thresholds are selected using **training/validation
  CV only**; the final test set is evaluated **once**.

## 8. Training and Evaluation

```bash
# Full pipeline: load → clean → EDA → split → train → evaluate → save artifacts
.venv/bin/python -m src.train
```

Evaluation metrics, confusion matrices, feature importance and error analysis
are written to `reports/evaluation/` and `reports/figures/`.

### Actual held-out test results (243 modules, seed 42)

| Model | Accuracy | Precision (Buggy) | Recall (Buggy) | F1 (Buggy) | ROC AUC |
|---|---|---|---|---|---|
| Decision Tree | 0.6214 | 0.3253 | 0.4286 | 0.3699 | 0.5597 |
| Random Forest | 0.6626 | 0.3827 | 0.4921 | 0.4306 | 0.6232 |

Cross-validation F1 on training data: Decision Tree **0.4018**, Random Forest
**0.4850** (best parameters: `n_estimators=200`, `max_depth=None`,
`min_samples_leaf=3`, `max_features=0.5`).

**Target attainment (honest):**

| Target | Actual | Met? |
|---|---|---|
| RF F1 ≥ 0.40 | 0.4306 | ✅ Yes |
| RF Recall ≥ 0.50 | 0.4921 | ❌ No — just below target |
| RF F1 > DT F1 | 0.4306 > 0.3699 | ✅ Yes |

82 of 243 test modules were misclassified by the Random Forest (50 false
positives, 32 false negatives); 10 genuine examples are in
`reports/error_analysis.csv`. Test F1 is ~0.054 below CV F1, indicating mild
optimism in cross-validation. Possible reasons: small deduplicated dataset
(1,212 modules), class overlap in metrics, 20 pairs of identical metric rows
with conflicting labels, and noisy historical labels. **No result was edited
to meet a target.**

The misclassifications are also grouped descriptively by direction and
confidence (not as proven causes): 18 false negatives with low probability,
14 false negatives near the threshold, 42 false positives with moderate
confidence, and 8 false positives with high confidence.

### Trivial majority-class baseline

For context, a baseline that always predicts the majority training class
(Non-Buggy) is included in the saved evaluation artifact.

| Baseline | Accuracy | Precision (Buggy) | Recall (Buggy) | F1 (Buggy) | ROC AUC |
|---|---|---|---|---|---|
| Majority class (Non-Buggy) | 0.7407 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |

Its higher accuracy is exactly why accuracy is not the primary metric here:
it finds **zero** Buggy modules. ROC AUC 0.5 is what sklearn reports for a
constant score with no ranking information. This baseline is a reference only,
never a candidate final model.

### Risk-group capture vs random selection

With the fixed default risk thresholds (Low < 0.30, Medium 0.30–0.60
inclusive, High > 0.60), the held-out test set (63 Buggy of 243 modules)
gives the following descriptive comparison. “Random capture” is the share of
Buggy modules expected from selecting the same number of modules at random;
“lift” is group precision divided by the 25.9% Buggy prevalence.

| Risk group | Modules | Buggy captured | Capture % | Random capture % | Lift vs random |
|---|---|---|---|---|---|
| High | 53 | 24 | 38.1% | 21.8% | 1.75× |
| Medium | 94 | 21 | 33.3% | 38.7% | 0.86× |
| High + Medium | 147 | 45 | 71.4% | 60.5% | 1.18× |
| Low | 96 | 18 | 28.6% | 39.5% | 0.72× |

The High group is enriched for real defects (1.75× random), but Medium alone
is **not** better than random in this test set (0.86×). High + Medium together
give a modest 1.18× lift. This supports using High-risk modules as the first
testing priority, while treating Medium as uncertain and requiring manual
review. The thresholds were fixed before evaluation and were not tuned on test
labels.

### Validation-only decision-threshold investigation

Because recall was just below the proposed target, thresholds were scanned on
**out-of-fold predictions from the 969 training rows only** (5-fold, seed 42;
full scan in `reports/evaluation/threshold_analysis.json`). No test label was
used to choose a threshold. These are secondary variants; the deployed model
and the results above still use the original 0.50 threshold.

| Validation-selected rule | Threshold | Validation F1 / Recall | Held-out F1 / Recall |
|---|---|---|---|
| Original deployed default | 0.50 | 0.484 / 0.512 | 0.4306 / 0.4921 |
| Max validation F1 | 0.49 | 0.486 / 0.528 | 0.4247 / 0.4921 |
| Max validation F1 among thresholds with validation recall ≥ 0.55 | **0.45** | 0.480 / 0.575 | **0.4430 / 0.5556** |
| Max validation F1 among thresholds with validation recall ≥ 0.60 | 0.41 | 0.480 / 0.631 | 0.4302 / 0.5873 |

The 0.45 variant meets both proposed targets on the held-out set, but it was
selected solely from training-fold statistics; it is reported as an honest
secondary result, not substituted into the primary evaluation or the app.

### Measured latency

| Check | Target | Measured (average) | Met? |
|---|---|---|---|
| Single prediction | ≤ 3 s | 0.088 s (5 runs) | ✅ |
| Batch of 1,000 rows | ≤ 10 s | 0.108 s (3 runs) | ✅ |
| Valid CSV variants | 10/10 | 10/10 passed | ✅ |
| Offline-vs-app prediction agreement | 20/20 | 20/20 exact (tests) | ✅ |
| Invalid input cases | 5 categories × 4 upload pages | 20/20 clear errors (tests) | ✅ |
| Streamlit pages executing | 10/10 | 10/10 via `AppTest` | ✅ |
| Upload-page interaction tests | all upload pages | valid sample + invalid cases pass | ✅ |

## 9. Running the Application

```bash
source .venv/bin/activate        # or use .venv/bin/streamlit directly
streamlit run app.py
```

Open the URL printed in the terminal (normally <http://localhost:8501>). The
sidebar contains the Home page, the eight analysis pages and the User Guide. The app **loads
saved pipelines** and never retrains at startup.

### Guided first use

The Home page offers three large action cards (predict bugs, see risk levels,
open the User Guide), and every page starts with a short "What this page does"
panel and three plain-language steps. Technical options such as risk-threshold
tuning are kept in collapsed **Advanced** expanders so the default path stays
simple. The User Guide also lists the required CSV columns, downloadable sample
files, the meaning of each result, and fixes for common upload errors.

### Presentation and responsive layout

The interface uses one consistent light theme: navy (`#123458`), beige
(`#D4C9BE`), off-white (`#F1EFEC`), white cards and dark text. The palette lives
in `src/theme.py`, the Streamlit CSS and reusable page components live in
`src/ui.py`, and `.streamlit/config.toml` sets the matching base theme. Charts
use the same palette offline (in `reports/figures/`) and online.

Page headers, metric cards, data tables, buttons, tabs and empty states share
the same styling. The layout is responsive: the page container widens on
desktop and reduces padding/font size below 760 px, while Streamlit collapses
the sidebar on mobile as usual. No data or result is hidden at smaller widths;
wide tables remain horizontally scrollable.

### Uploading a dataset for prediction

1. Open **Dataset Upload** to validate a CSV (or **Bug Prediction** directly).
2. The CSV must contain the 21 exact metric column names listed above.
3. Do **not** include the `defects` target column — it is explicitly rejected.
4. Metric values must be numeric; missing values are reported and can be
   median-imputed by the pipeline if strict validation is disabled.
5. Predictions, risk levels and recommendations can be exported as CSV from
   **Bug Prediction** and **Testing Priority**.

### Performance verification

Automated checks in `tests/test_prediction.py` measure:
- single prediction latency (target ≤ 3 s),
- 1,000-row batch latency (target ≤ 10 s),
- exact agreement between app predictions and direct offline model output.

`tests/test_app_pages.py` also executes all ten pages through Streamlit's
`AppTest`, uploads the genuine sample CSV to every upload-driven page, and
checks that empty files, missing columns, header-only files, target-column
leakage, non-numeric values and HTML downloads fail with clear messages rather
than exceptions. `tests/test_csv_utils.py` covers UTF-8 BOM handling and the
downloadable sample file. `tests/test_evaluate.py` checks the majority-class
baseline and risk-capture calculations against hand-computed cases and verifies
that the saved evaluation artifact contains the new analyses.

## 10. Risk Engine

| Risk | Probability | Recommendation |
|---|---|---|
| High | > 0.60 | Highest testing priority; detailed testing and code review |
| Medium | 0.30–0.60 inclusive | *Model unsure – manual review recommended* |
| Low | < 0.30 | Lower relative priority; **not** a guarantee of being bug-free |

Thresholds live in `src/utils.DEFAULT_RISK_THRESHOLDS` and are adjustable in
the app sidebar. Any tuning must use validation/CV data only.

## 11. Limitations

- Single-project, relatively small historical dataset (KC1); results may not
  transfer to other systems or languages.
- Severe class imbalance; recall for Buggy modules can be modest.
- Historical labels contain known noise in software-engineering datasets;
  20 identical-metric pairs have conflicting labels and are documented in
  `data/README.md`.
- Two source rows look anomalous; they are documented and left in raw data.
- Impurity-based feature importance is not causal.
- Predictions are estimates, not guarantees.

## 12. Responsible AI

- **Dataset bias:** KC1 reflects one NASA project and its measurement process;
  model behaviour on other domains is unverified.
- **Class imbalance:** High overall accuracy can hide missed defects; always
  inspect Buggy-class recall and the confusion matrix.
- **False predictions:** Both false positives (wasted review effort) and false
  negatives (missed defects) occur.
- **Human oversight:** This tool supports, and never replaces, code review and
  systematic testing. Medium-risk cases are explicitly flagged as uncertain.
- **No source scanning:** Do not present this as a security/vulnerability tool.

### AI-use disclosure template (fill in honestly — do not invent tools)

> During this project, the following AI tools were used:
> 1. ____________________________________________________________
> 2. ____________________________________________________________
>
> Purpose of use: ________________________________________________
>
> All reported metrics were produced by executing the code in this repository
> on the real KC1 dataset and were not generated or altered by a language model.

## 13. Future Improvements

- Evaluate additional PROMISE datasets as external validation.
- Compare with gradient boosting / SVM baseline under identical splits.
- Calibrate probabilities (e.g. Platt scaling) on validation data.
- Add threshold optimisation using validation-set cost curves.
- Add CI (GitHub Actions) for automated tests.

## 14. References (IEEE style)

[1] T. J. Ostrand, S. E. Weyuker, and J. A. Bell, "Predicting the location and
number of faults in large software systems," *IEEE Transactions on Software
Engineering*, vol. 31, no. 4, pp. 341–355, Apr. 2005.

[2] S. J. P. Wright, "NASA software defect data," NASA IV&V Facility, Tech. Rep.,
2001. [Online]. Available: http://promise.site.uottawa.ca/SERepository/datasets-page.html

[3] J. Wu, J. Yan, and H. Zhao, "Software defect prediction based on cost-sensitive
ensemble learning," *IEEE Access*, vol. 7, pp. 81214–81224, 2019.

[4] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32,
2001.

[5] ApoorvaKrisna, "NASA PROMISE dataset repository (KC1 CSV mirror)," GitHub,
2023. [Online]. Available:
https://github.com/ApoorvaKrisna/NASA-promise-dataset-repository

[6] M. Shepperd, Q. Song, Z. Sun, and C. Mair, "Data quality: Some comments on the
NASA software defect datasets," *IEEE Transactions on Software Engineering*,
vol. 39, no. 9, pp. 1208–1215, Sep. 2013.
