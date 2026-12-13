# Final Audit Report — AI Software Defect Prediction & Risk Analysis System

**Course:** CS-451 Artificial Intelligence, IIUI, Fall 2026  
**Audit date:** 2026-11-24  
**Project path:** `/home/umme/software-defect-prediction`  
**Audit type:** independent inspection + actual execution, no fabricated results

> **Post-audit update (2026-12-04):** A UI/UX and upload-validation pass was
> applied on top of this audit. The current code has 79 passing tests, a shared
> light theme, downloadable sample CSVs, page-level upload tests and a real ROC
> curve artifact. The dataset, methodology, model selection and evaluation
> metrics are unchanged. See `README.md` and `DEPLOYMENT.md` for the current
> state. This report remains the record of the earlier baseline audit.

---

## 1. Project overview

The project is a Python/Scikit-learn system that predicts whether a NASA KC1
software module is **Buggy** or **Non-Buggy**, converts the predicted Buggy
probability into **Low / Medium / High** risk levels, and ranks modules for
testing priority. A ten-page Streamlit application loads saved Joblib
pipelines; it does not retrain at startup.

The audit inspected every source file, all Streamlit pages, the raw dataset,
saved models, metadata, evaluation reports, and Git state. The full offline
pipeline was re-executed and produced identical metrics, confirming
reproducibility.

---

## 2. Original dataset verification

| Check | Result |
|---|---|
| File | `data/raw/kc1.csv`, 153,640 bytes |
| Shape | **2,109 data rows × 22 columns** (21 metrics + `defects`) |
| SHA-256 | `bdc2221d5490243bd033baaf35a1a906a460cd88a54444dfe8be92aba430e798` |
| Upstream comparison | A fresh re-download from the documented raw GitHub URL produced a byte-identical file (`cmp` passed) |
| Target | `defects`; raw `false` = 1,783, `true` = 326 |
| Positive class | `true` → **Buggy = 1**; `false` → **Non-Buggy = 0** |
| Identifier check | No monotonic row-ID column; `loc` is the genuine lines-of-code metric |
| Missing raw cells | 0 |
| Metric families | McCabe complexity (4), Halstead complexity (12), LOC counts (5) |

The 21 features are: `loc`, `v(g)`, `ev(g)`, `iv(g)`, `n`, `v`, `l`, `d`, `i`,
`e`, `b`, `t`, `lOCode`, `lOComment`, `lOBlank`, `locCodeAndComment`,
`uniq_Op`, `uniq_Opnd`, `total_Op`, `total_Opnd`, `branchCount`.

---

## 3. Dataset quality findings

- The raw file contains **897 exact extra duplicate rows** and 1,212 unique
  rows. The duplicates are genuinely identical across all 22 columns; 886 of
  the removed rows were Non-Buggy and 11 were Buggy.
- The first data row is anomalous (`loc = 1.1`, `v(g) = 1.4`) and the second row
  is all `1`s. Both are preserved in the raw file and documented.
- After exact deduplication, **20 pairs of rows (40 modules) have identical
  21 metrics but opposite labels**. These are genuine historical records with
  conflicting labels; they were kept and documented rather than silently
  relabelled or removed. They are a plausible contributor to modest recall.

---

## 4. Duplicate analysis

The cause of the duplication was investigated rather than guessed:

- The `klainfo/NASADefectDataset` `OriginalData/MDP/KC1.arff` source (2,107
  rows; 1,782 N / 325 Y) was downloaded for **inspection only** and compared
  row-by-row after mapping ARFF attribute names to the CSV metric names.
- The ARFF source **already contains the same 897 duplicate rows**: 2,107 rows
  reduce to 1,210 unique rows.
- The primary CSV contains exactly those 2,107 ARFF rows plus two extra rows:
  the `loc = 1.1` row (Non-Buggy) and the all-ones row (Buggy). There were no
  CSV-only rows other than these two.
- Therefore the duplicates originate upstream; they were not introduced by the
  mirror assembly or by this project. No records were fabricated.

The cleaned ARFF source (1,162 rows) was also inspected but never mixed into
the primary dataset, because the versions disagree.

---

## 5. Preprocessing verification

| Step | Verified behaviour |
|---|---|
| Target mapping | `false → 0 → Non-Buggy`, `true → 1 → Buggy`; no invalid labels in KC1 |
| Numeric coercion | Metric columns coerced with `pd.to_numeric`; 0 cells coerced/imputed in KC1 |
| Duplicate handling | `data.duplicated(keep="first")` removes 897 rows **before** the split |
| Split | `train_test_split(..., test_size=0.20, stratify=target, random_state=42)` → 969 train / 243 test |
| Leakage | No train/test index overlap; identical exact rows cannot appear in both splits |
| Imputation/scaling | `SimpleImputer(strategy="median")` and `StandardScaler` are Pipeline steps fitted inside each CV fold and on training data only |
| Class imbalance | `class_weight="balanced"` in both estimators; no pre-split resampling |
| Feature order | `model_metadata.json["features"]` matches `X_train.columns` exactly; app selects columns in that order |

Note: the 20 feature-identical rows with opposing labels remain. They are not
exact duplicates, so they are not removed; this is documented label noise, not
leakage of an identical record.

---

## 6. Decision Tree results

Held-out test set (243 modules), Buggy = positive class:

| Metric | Value |
|---|---|
| Accuracy | 0.621399 |
| Precision (Buggy) | 0.325301 |
| Recall (Buggy) | 0.428571 |
| F1 (Buggy) | 0.369863 |
| ROC AUC | 0.559656 |
| Training CV F1 | 0.4018 (±0.0421) |

Parameters: `criterion="gini"`, `max_depth=10`, `min_samples_leaf=5`,
`class_weight="balanced"`, `random_state=42`.

---

## 7. Random Forest results

| Metric | Value |
|---|---|
| Accuracy | 0.662551 |
| Precision (Buggy) | 0.382716 |
| Recall (Buggy) | 0.492063 |
| F1 (Buggy) | 0.430556 |
| ROC AUC | 0.623192 |
| Best CV F1 (training GridSearchCV) | 0.484968 |
| Best parameters | `n_estimators=200`, `max_depth=None`, `min_samples_leaf=3`, `max_features=0.5` |

20 candidates × 5 folds were evaluated on training data only. Independent
recomputation from the saved pipeline reproduced all six test metrics exactly.

### Validation-only threshold investigation

Thresholds were scanned using **out-of-fold predictions on the 969 training
rows only** (5-fold, seed 42; full scan in
`reports/evaluation/threshold_analysis.json`). The test set was not used to
select a threshold.

| Validation rule | Threshold | Validation F1 / Recall | Held-out F1 / Recall |
|---|---|---|---|
| Deployed default | 0.50 | 0.484 / 0.512 | 0.4306 / 0.4921 |
| Max validation F1 | 0.49 | 0.486 / 0.528 | 0.4247 / 0.4921 |
| Max validation F1 with validation recall ≥ 0.55 | **0.45** | 0.480 / 0.575 | **0.4430 / 0.5556** |
| Max validation F1 with validation recall ≥ 0.60 | 0.41 | 0.480 / 0.631 | 0.4302 / 0.5873 |

The 0.45 variant meets both proposed targets, but it is a **secondary
validation-selected result**: the deployed model and the primary evaluation
files remain at 0.50 so that genuine original results are preserved.

---

## 8. Model comparison

| Model | Accuracy | Precision | Recall | F1 | AUC | Target status |
|---|---|---|---|---|---|---|
| Decision Tree | 0.6214 | 0.3253 | 0.4286 | 0.3699 | 0.5597 | baseline |
| Random Forest | 0.6626 | 0.3827 | 0.4921 | 0.4306 | 0.6232 | F1 ≥ 0.40 ✅; recall ≥ 0.50 ❌ (0.4921); F1 > DT ✅ |

Test F1 is about 0.054 below training CV F1, indicating mild cross-validation
optimism on this small dataset. No metric was edited to meet a target.

---

## 9. Confusion matrices

Rows = actual, columns = predicted; order `[Non-Buggy, Buggy]`.

**Decision Tree** — `[[124, 56], [36, 27]]`  
True negatives 124, false positives 56, false negatives 36, true positives 27.

**Random Forest** — `[[130, 50], [32, 31]]`  
True negatives 130, false positives 50, false negatives 32, true positives 31.

---

## 10. Error analysis

- Total Random Forest test misclassifications: **82** (50 false positives, 32
  false negatives).
- `reports/error_analysis.csv` contains **10 genuine examples**, selected as
  the most confident mistakes actually made on the held-out set; none are
  fabricated.
- Example: `TEST-0144` was actually Non-Buggy but received a Buggy probability
  of 0.977958.

---

## 11. Risk classification verification

| Probability | Expected | Observed |
|---|---|---|
| 0.29 | Low | Low Risk ✅ |
| 0.30 | Medium | Medium Risk ✅ |
| 0.45 | Medium | Medium Risk ✅ |
| 0.60 | Medium | Medium Risk ✅ |
| 0.61 | High | High Risk ✅ |

The Medium explanation contains the exact required warning:
`Model unsure – manual review recommended.`

`prioritise_modules()` sorts by descending `buggy_probability`; AppTest on page
8 produced a monotonically decreasing queue and two CSV download buttons.

The Random Forest probability used for risk is column index 1 of
`predict_proba`, verified against `model.classes_ == [0, 1]`; index 1 is Buggy.
For both saved models, `model.predict(X) == (P(Buggy) >= 0.5)` exactly.

---

## 12. Streamlit application verification

- All **10/10 pages** executed through `streamlit.testing.v1.AppTest` with zero
  exceptions after fixes.
- Startup test: `streamlit run app.py --server.headless true --server.port
  8502` → HTTP **200**, `/_stcore/health` → **ok**.
- Valid 20-row CSV upload on pages 4, 5 and 8 produced predictions, risk
  groups and ranked queues without errors.
- CSV export buttons were generated on pages 4 and 8.
- Invalid uploads were handled with readable errors and no unhandled exception:
  HTML page, missing `loc`, supplied `defects` target, and non-numeric value.
- App predictions were compared with direct offline `predict_batch` output for
  the same 20 rows: probabilities, classes and risk levels matched **20/20**.
- No `.fit(`, `GridSearchCV`, `train_test_split` or `cross_validate` call exists
  in `app.py` or `pages/*.py`.

### Genuine UI issues found and fixed during this audit

1. `pages/5_Risk_Analysis.py` crashed with `SyntaxError: '(' was never closed`
   when a high/medium/low-risk group was non-empty. The ternary-wrapped
   multi-line `st.dataframe(...)` calls were replaced with explicit `if/else`
   blocks.
2. `pages/2_Dataset_Analysis.py` crashed on an uploaded prediction CSV with no
   `defects` column. It now analyses metric-only files gracefully.
3. Deprecated `use_container_width=True` / `use_column_width=True` arguments
   generated Streamlit warnings; replaced with `width="stretch"`.
4. `Path` had already been added to page 7 before this audit; verified present.

---

## 13. Automated testing results

| Test | Actual result |
|---|---|
| `python -m pytest tests/ -q` | **35 passed** (7.33 s) |
| Dataset loading / shape / target / duplicates | passed |
| Model loading (both Joblib pipelines) | passed |
| Single prediction latency (5 runs) | avg **0.0791 s**, max 0.1192 s (limit 3 s) ✅ |
| Batch 1,000 rows latency (3 runs) | avg **0.1061 s**, max 0.1148 s (limit 10 s) ✅ |
| 10 valid CSV variants | 10/10 processed ✅ |
| Invalid CSV cases | 4/4 UI cases + 5/5 unit cases handled ✅ |
| Risk boundaries | 0.29 Low, 0.30 Medium, 0.45 Medium, 0.60 Medium, 0.61 High ✅ |
| Offline vs app predictions | 20/20 exact agreement ✅ |
| Streamlit pages | 10/10 no exceptions ✅ |
| App startup | HTTP 200, health `ok` ✅ |
| Full `python -m src.train` re-run | reproduced identical metrics ✅ |

---

## 14. Known limitations

- KC1 is one historical NASA project with only 1,212 unique modules after
  deduplication; results may not transfer to other systems.
- Class imbalance remains substantial (26% Buggy after deduplication).
- 20 identical-metric pairs have conflicting labels; labels contain noise.
- Buggy recall at the default 0.50 threshold is 0.4921, just below the proposed
  0.50 target; a validation-selected 0.45 threshold reaches 0.5556 but is not
  deployed as the primary model.
- Impurity-based feature importance is not causal.
- Risk probabilities are estimates, not guarantees; Medium cases are explicitly
  flagged for manual review.
- `joblib.load` trusts the local `models/` directory; only trained files from
  this pipeline should be placed there.
- Streamlit's default server has no authentication; it is intended for a local
  university demo, not public production deployment.
- Responsive behaviour was checked only through Streamlit's `layout="wide"`
  container and AppTest; physical device/screen testing was not performed.
- The mirror repository has no explicit `LICENSE` file; no licence claim is
  invented. `data/README.md` records this limitation and the acknowledgement.

---

## 15. Remaining work

1. Set your real Git identity and add a GitHub remote, then commit/push the
   audited changes (this audit deliberately did not change identity, history or
   remotes).
2. Fill in the AI-use disclosure template in `README.md` honestly.
3. If the 0.45 validation-selected threshold is wanted in the deployed app,
   implement it as a metadata-driven parameter and re-document the primary
   evaluation; it is currently reported only as a secondary result.
4. Optional: add GitHub Actions CI for the 35 tests.

---

## 16. Requirements compliance table

| Requirement | Implementation file | Verification method | Status | Necessary correction |
|---|---|---|---|---|
| 1. Python primary language | all `*.py` files | file inventory, `py_compile` | PASS | none |
| 2. NASA KC1 actual dataset | `data/raw/kc1.csv`, `src/data_loader.py` | SHA-256, upstream byte comparison, 2,109×22 check | PASS | none |
| 3. EDA implemented | `src/eda.py` | 4 real PNG figures + `eda_summary.json` | PASS | none |
| 4. Decision Tree baseline | `src/train.py` | saved pipeline, CV/test metrics | PASS | none |
| 5. Random Forest improved model | `src/train.py` | GridSearchCV 16×5, saved pipeline | PASS | none |
| 6. Stratified 80/20 split | `src/preprocessing.py` | 969/243, positive fractions 0.2601/0.2593 | PASS | none |
| 7. 5-fold stratified CV on train | `src/train.py` | `StratifiedKFold(n_splits=5, seed=42)` in metadata | PASS | none |
| 8. Preprocessing inside pipeline | `src/preprocessing.py` | Pipeline steps inspected in saved models | PASS | none |
| 9. Class imbalance handled | `src/train.py` | `class_weight="balanced"`, no resampling | PASS | none |
| 10. Required metrics + confusion matrix | `src/evaluate.py` | independent recomputation matched stored JSON | PASS | none |
| 11. ≥10 genuine error cases | `src/evaluate.py`, `reports/error_analysis.csv` | 10 rows, all real misclassifications | PASS | none |
| 12. Feature importance | `src/evaluate.py`, page 7 | 21 values summing to 1.0, real figure/CSV | PASS | none |
| 13. Risk classification | `src/risk_analysis.py` | boundary tests + exact warning check | PASS | none |
| 14. Ten Streamlit pages | `app.py`, `pages/*.py` | AppTest 10/10 | PASS | deprecated width args fixed |
| 15. No automatic retraining | `app.py`, `pages/*.py` | grep for fit/tuning calls; AppTest | PASS | none |
| 16. CSV upload + prediction | pages 1, 4, 5, 8 | AppTest uploads; 20/20 offline agreement; export buttons | PASS | page 5 crash fixed |
| 17. Invalid inputs handled safely | `src/prediction.py`, pages 1/4/5/8 | 4 invalid UI cases + 5 unit cases | PASS | none |
| 18. GitHub docs + deployment | `README.md`, `data/README.md` | download/SHA/training commands added | PARTIAL | remote/push intentionally not performed by audit; user must add remote and push |

---

## 17. Files changed by this audit

Modified: `.gitignore`, `README.md`, `data/README.md`, `app.py`, all eight files
in `pages/`, `src/eda.py`, `src/evaluate.py`, `src/prediction.py`,
`src/preprocessing.py`, `src/risk_analysis.py`, `tests/test_preprocessing.py`,
and `models/model_metadata.json` (regenerated by the reproducibility re-run).

Added: `reports/evaluation/threshold_analysis.json`,
`reports/FINAL_AUDIT_REPORT.md`, `reports/VIVA_PREPARATION.md`.

No existing Git commit was deleted; no remote was added; Git identity was not
changed; nothing was pushed.
