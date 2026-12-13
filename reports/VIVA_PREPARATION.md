# Viva Preparation — AI Software Defect Prediction & Risk Analysis

**CS-451 Artificial Intelligence, IIUI, Fall 2026**

Use this as a short oral-explanation guide. Every number here was produced by
executing the code in this repository on the real NASA KC1 CSV.

---

## 1. What problem does the project solve?

Testing every software module equally is expensive. The project uses historical
software measurements to estimate which modules are likely to contain defects,
so QA effort can be prioritised. It predicts **Buggy / Non-Buggy**, gives a
Buggy probability, assigns a risk level, and produces a ranked testing queue.

It is a **historical defect-prediction tool**. It is not a vulnerability scanner
and does not scan source code.

## 2. Why was NASA KC1 selected?

KC1 is a real, publicly available NASA/PROMISE dataset with labelled modules and
21 software metrics. It was recommended for the project brief, has a clear
binary target (`defects`), and exhibits the real class-imbalance problem (~15%
Buggy in the raw CSV), which makes the ML task meaningful. We used only the
primary CSV mirror and compared other ARFF versions only for provenance — we
never mixed versions.

## 3. What are software metrics?

Software metrics are numerical measurements of a program or module. KC1 includes:

- **McCabe complexity:** `v(g)`, `ev(g)`, `iv(g)`, `branchCount` — control-flow
  complexity and branching.
- **Halstead metrics:** `n`, `v`, `l`, `d`, `i`, `e`, `b`, `t`, `uniq_Op`,
  `uniq_Opnd`, `total_Op`, `total_Opnd` — operator/operand counts derived from
  program length and vocabulary.
- **Lines of code:** `loc`, `lOCode`, `lOComment`, `lOBlank`,
  `locCodeAndComment`.

The model learns patterns in these measurements; it does not inspect code text.

## 4. What does EDA mean?

Exploratory Data Analysis = inspecting the data before modelling. We examined
row/column counts, target balance, missing values, exact duplicates, descriptive
statistics, correlations, feature distributions, class-wise comparisons and IQR
outliers. Real figures are in `reports/figures/`. Important findings: 897 exact
duplicate rows and 20 identical-metric pairs with conflicting labels.

## 5. What is a Decision Tree?

A Decision Tree is a supervised model that repeatedly splits the feature space
using simple threshold rules (here, Gini impurity). It is easy to explain and is
used as the **baseline**. Our baseline used `max_depth=10`,
`min_samples_leaf=5`, `class_weight="balanced"`, seed 42.

## 6. What is a Random Forest?

A Random Forest builds many decision trees on bootstrapped subsets of the data
and randomly selected feature subsets, then averages their predictions. This
reduces variance and usually generalises better than one tree. Our final model
used 200 trees, `max_features=0.5`, `min_samples_leaf=3`,
`class_weight="balanced"`, seed 42, chosen by 5-fold CV.

## 7. Why use Random Forest as the final model?

It handles non-linear interactions among correlated software metrics, is robust
to noise compared with a single tree, provides `predict_proba` for risk
classification, and supports impurity-based feature importance. On the held-out
test set its Buggy F1 (0.4306) beat the Decision Tree (0.3699).

## 8. What is a train/test split?

We split the 1,212 deduplicated modules into **80% training (969)** and **20%
test (243)** using stratification (same Buggy proportion in both) and seed 42.
The test set is untouched during cleaning decisions, hyperparameter tuning and
threshold selection; it is evaluated once at the end.

## 9. What is cross-validation?

Cross-validation splits the training data into 5 stratified folds. The model is
trained on 4 folds and validated on the remaining fold, repeated 5 times. We use
it to choose Random Forest hyperparameters (GridSearchCV, 16 candidates × 5
folds) and to report expected performance. Preprocessing is inside the pipeline,
so imputation/scaling are fitted only on the training portion of each fold.

## 10. What do accuracy, precision, recall and F1 mean?

With **Buggy = positive**:

- **Accuracy** = (TP + TN) / all. Misleading here because most modules are
  Non-Buggy.
- **Precision** = TP / (TP + FP): of modules flagged Buggy, how many really are?
- **Recall** = TP / (TP + FN): of all real Buggy modules, how many did we find?
- **F1** = harmonic mean of precision and recall; balances both.

Held-out results: Decision Tree accuracy 0.6214, precision 0.3253, recall
0.4286, F1 0.3699. Random Forest accuracy 0.6626, precision 0.3827, recall
0.4921, F1 0.4306. The Random Forest meets F1 ≥ 0.40 but recall is just below
0.50 at the default threshold; a validation-only threshold of 0.45 gives recall
0.5556 and F1 0.4430 and is documented as a secondary result.

## 11. What is a confusion matrix?

A table comparing actual and predicted classes. For the Random Forest:

```
                 Predicted Non-Buggy   Predicted Buggy
Actual Non-Buggy        130                  50
Actual Buggy             32                  31
```

TP = 31, TN = 130, FP = 50, FN = 32. The false negatives are the missed buggy
modules — the most costly errors for QA.

## 12. What is overfitting?

Overfitting means a model learns training-specific noise and performs worse on
new data. Our Random Forest training CV F1 was 0.4850 but test F1 was 0.4306, a
drop of about 0.054 — mild optimism, consistent with a small, noisy dataset.
`min_samples_leaf=3` and limited `max_features` help regularise the forest.

## 13. How are risk levels calculated?

Risk uses the Random Forest's predicted **Buggy-class probability** `p`:

- `p < 0.30` → **Low Risk** (routine testing; not a guarantee of no bugs)
- `0.30 ≤ p ≤ 0.60` → **Medium Risk** — displays exactly
  *"Model unsure – manual review recommended."*
- `p > 0.60` → **High Risk** (test and review first)

Thresholds are configurable in the app. Any threshold tuning must use
validation/CV data, never the final test set. Testing priority sorts modules by
decreasing Buggy probability.

## 14. How does the Streamlit application work?

`app.py` is the Home page; eight pages live in `pages/`. The app reads saved
Joblib pipelines and metadata only — it never trains. Pages:

1. **Dataset Upload** — validates a metrics CSV (rejects HTML, missing columns,
   text values, empty cells, and the `defects` target).
2. **Dataset Analysis** — real preview, statistics, correlations, class charts.
3. **Training & Comparison** — CV results, tuned hyperparameters, test metrics.
4. **Bug Prediction** — single manual input or batch CSV prediction, with CSV
   export.
5. **Risk Analysis** — risk distribution, groups and explanations.
6. **Evaluation** — metrics, confusion matrices, feature importance, 10 real
   errors.
7. **Feature Importance** — top metrics with causal caveats.
8. **Testing Priority** — ranked queue with CSV export.

App-test verification showed 10/10 pages running without exceptions, 20/20 exact
agreement with offline predictions, and HTTP 200 / health `ok` at startup.

---

## 15. Likely short answers

- **Why not accuracy alone?** 74% of deduplicated modules are Non-Buggy, so a
  trivial classifier could look good while missing defects; we emphasise Buggy
  recall and F1.
- **Why remove duplicates?** Identical rows in train and test leak information
  and inflate scores. We removed 897 exact duplicates before splitting.
- **Why keep conflicting-label rows?** Both are genuine historical records;
  dropping or relabelling them would fabricate a cleaner dataset. They are
  documented as label noise.
- **How is imbalance handled?** `class_weight="balanced"` inside the estimators,
  not by resampling before the split.
- **Does the app train models?** No. It loads `models/*.joblib` only; run
  `python -m src.train` offline to regenerate them.

---

# Question Bank (50 questions with project-specific answers)

Answers are in simple English and always refer to this implementation.

## A. Artificial Intelligence and Machine Learning

**Q1. What is Artificial Intelligence in simple words?**
A: Making a computer do a task that normally needs human judgement. Here the
task is judging whether a software module is likely to be defective, using
past examples instead of a human manually inspecting every module.

**Q2. How is Machine Learning different from a rule-based program?**
A: In a rule-based program a human writes `if complexity > 10 then buggy`. In ML
we give the algorithm 1,212 labelled KC1 modules and it learns the splitting
rules itself. We did not hard-code any defect threshold.

**Q3. Is this supervised or unsupervised learning? Why?**
A: Supervised, because every training row has the known answer in the `defects`
column. The model learns a mapping from 21 metrics to that known label.

**Q4. Is this classification or regression? Why?**
A: Classification, because the output is one of two categories: Buggy or
Non-Buggy. The Buggy probability is a number used for risk, but the final
class comes from a threshold.

**Q5. What is a feature in this project? What is a label?**
A: A feature is one of the 21 metric columns, for example `loc` or `v(g)`. The
label is `defects`: `true` → Buggy (1), `false` → Non-Buggy (0).

**Q6. What is the difference between training and inference here?**
A: Training is the offline command `python -m src.train`, which fits the
pipelines and writes `models/*.joblib`. Inference is the app calling
`predict_proba()` on those saved pipelines; no fitting happens there.

## B. Software Defect Prediction and NASA KC1

**Q7. What problem does software defect prediction solve?**
A: It estimates which modules are likely to contain bugs so a QA team can test
those first. It saves effort; it does not replace testing.

**Q8. Why did you choose the NASA KC1 dataset?**
A: It is a real, publicly available labelled NASA/PROMISE dataset recommended
for the project, with 21 ready-made software metrics and a genuine class
imbalance, so the ML task is realistic.

**Q9. What are the raw dataset dimensions?**
A: 2,109 rows and 22 columns: 21 metric columns plus `defects`. After removing
897 exact duplicates, 1,212 rows remain (315 Buggy, 897 Non-Buggy).

**Q10. How is the target encoded?**
A: Raw `false` → 0 → Non-Buggy; raw `true` → 1 → Buggy. Buggy is the positive
class for all metrics, confusion matrices and risk calculations.

**Q11. Give one McCabe and one Halstead metric.**
A: McCabe: `v(g)` (cyclomatic complexity) or `branchCount`. Halstead: `n`
(total operators/operands) or `v` (volume). There are 12 Halstead-family
columns in KC1.

**Q12. Is `loc` an index column?**
A: No. `loc` is the genuine lines-of-code metric, containing values such as
`1.1` in the raw file. We verified there is no monotonic ID column.

## C. Data Preprocessing and EDA

**Q13. What does `src/data_loader.py` check?**
A: It verifies the file exists, is a CSV (not HTML), has the expected columns,
and reports shape, dtypes, missing cells and duplicate count via
`inspect_dataset()`.

**Q14. Were there missing values in KC1?**
A: No missing cells were found, but the pipeline still includes
`SimpleImputer(strategy="median")` so uploaded CSVs with gaps can be handled
without failing; the imputer learns medians from training data only.

**Q15. What are the steps of the saved pipelines?**
A: `SimpleImputer(strategy="median")` → `StandardScaler()` → classifier
(DecisionTreeClassifier or RandomForestClassifier with `class_weight="balanced"`).

**Q16. Why put imputation and scaling inside the Pipeline?**
A: So they are fitted on the training portion of each CV fold only. Fitting on
all data before the split would leak test statistics into training.

**Q17. How many duplicates were removed and when?**
A: 897 exact extra rows were removed in memory with `duplicated(keep="first")`
**before** the train/test split. The raw CSV file is unchanged.

**Q18. Where did the duplicates come from?**
A: We compared the upstream `KC1.arff` (2,107 rows) and found the same 897
duplicates already there. The CSV adds exactly two anomalous rows and no others.

**Q19. What about rows with identical metrics but different labels?**
A: 20 such pairs exist (40 rows). They are kept as genuine noisy historical
records and documented; deleting or relabelling them would invent data.

**Q20. Why do we inspect outliers but not delete them?**
A: Software metrics are naturally right-skewed. The IQR report shows extreme
values, but removing them would change the real dataset without justification.

## D. Splitting and Cross-Validation

**Q21. What split did you use?**
A: Stratified 80/20 with `random_state=42`: 969 training rows and 243 test rows.

**Q22. Why stratify the split?**
A: To keep the Buggy proportion similar in both parts (about 26% after
deduplication). Random splitting could put too few Buggy examples in the test
set and make metrics unstable.

**Q23. Why fix the random seed to 42?**
A: So the exact same split is reproduced every run by us and by the teacher.
It is not chosen to improve results.

**Q24. What is 5-fold stratified cross-validation?**
A: The 969 training rows are divided into five stratified folds; four are used
for training and one for validation, repeated five times. The average gives a
more stable estimate than a single split.

**Q25. Was cross-validation done on the test set?**
A: No. CV is only on the training set. The test set was evaluated once, after
all model and threshold decisions, and was never used for tuning.

**Q26. What is GridSearchCV in your code?**
A: It tries 16 Random Forest parameter combinations × 5 folds = 80 fits, scores
each by mean validation F1, and saves the best parameters
(`n_estimators=200`, `max_features=0.5`, `min_samples_leaf=3`, `max_depth=None`).

## E. Algorithms

**Q27. How does a Decision Tree decide a split?**
A: It tries feature thresholds and chooses the one that most reduces Gini
impurity (class mixing). Our baseline uses `max_depth=10` and
`min_samples_leaf=5`.

**Q28. What do `max_depth` and `min_samples_leaf` control?**
A: They limit tree growth. Deeper trees and tiny leaves memorise noise;
constraining them reduces overfitting.

**Q29. What is a Random Forest?**
A: An ensemble of many decision trees trained on bootstrap samples with a
random subset of features at each split; predictions are averaged. This
reduces variance compared with one tree.

**Q30. Why was Random Forest the final model?**
A: It handles non-linear interactions among correlated metrics, is more robust
to noise, gives `predict_proba` for risk, and its test F1 (0.4306) beat the
Decision Tree (0.3699).

**Q31. How was class imbalance handled?**
A: With `class_weight="balanced"` inside both estimators. We did **not** use
SMOTE or resample before the split, which would risk leakage.

## F. Evaluation Metrics

**Q32. Why not judge by accuracy alone?**
A: 74% of deduplicated modules are Non-Buggy, so predicting "Non-Buggy" for
everything would give accuracy 0.74 while finding zero bugs. F1 and recall for
the Buggy class are more informative.

**Q33. Calculate precision for the Random Forest.**
A: Precision = TP / (TP + FP) = 31 / (31 + 50) = 0.3827. Of modules flagged
Buggy, about 38% really were Buggy.

**Q34. Calculate recall for the Random Forest.**
A: Recall = TP / (TP + FN) = 31 / (31 + 32) = 0.4921. The model found about
49% of real buggy modules.

**Q35. What is F1 and what was yours?**
A: F1 = 2·precision·recall / (precision + recall) = 0.4306 for the Random
Forest. It balances precision and recall in one number.

**Q36. What does ROC AUC 0.6232 mean?**
A: A randomly chosen Buggy module gets a higher predicted probability than a
randomly chosen Non-Buggy module about 62% of the time. 0.5 is random, 1.0 is
perfect.

**Q37. Read the Random Forest confusion matrix.**
A: `[[130, 50], [32, 31]]`: 130 true negatives, 50 false positives, 32 false
negatives, 31 true positives.

**Q38. Which error is more costly here: false positive or false negative?**
A: A false negative (32 cases) means a real buggy module is missed, which is
usually worse for software quality than an extra manual review of a false
positive (50 cases).

**Q39. Is there evidence of overfitting?**
A: Slightly: CV F1 was 0.4850 but test F1 was 0.4306, a drop of about 0.054.
This is normal on a small, noisy dataset and is reported honestly.

## G. Probability, Risk and Thresholds

**Q40. How do you get the Buggy probability?**
A: `model.predict_proba(X)[:, 1]`, because `classes_ == [0, 1]` and index 1 is
Buggy. We verified probabilities sum to 1 and that `predict()` equals
`probability >= 0.5` for both saved models.

**Q41. What are the risk rules?**
A: Low `p < 0.30`; Medium `0.30 ≤ p ≤ 0.60` (inclusive); High `p > 0.60`.
Boundaries were tested explicitly (0.29 Low, 0.30/0.45/0.60 Medium, 0.61 High).

**Q42. What appears for a Medium-risk module?**
A: The explanation contains exactly *"Model unsure – manual review
recommended."* so a human reviews instead of trusting the estimate.

**Q43. How was threshold tuning done ethically?**
A: Thresholds were scanned on out-of-fold predictions from the training rows
only. Rule "validation recall ≥ 0.55, best validation F1" selected 0.45, which
gives test recall 0.5556 and F1 0.4430. It is a **secondary** result; the
deployed model still uses 0.50. The test set was never used to pick a threshold.

## H. Tools and Deployment

**Q44. What is Streamlit used for?**
A: It is the UI layer: ten pages let the teacher upload CSVs, view charts and
metrics, and download predictions. It calls the same Python functions as the
offline code.

**Q45. What does Pandas do here?**
A: It reads CSVs, validates and orders columns, handles numeric conversion and
missing cells, and builds the result tables exported to CSV.

**Q46. What does Scikit-learn do here?**
A: It provides the Pipelines, imputer, scaler, DecisionTreeClassifier,
RandomForestClassifier, GridSearchCV, StratifiedKFold, train/test split and all
evaluation metrics.

**Q47. What is Joblib and why use it?**
A: Joblib serialises the fitted Python pipelines to `models/*.joblib` so the
app can load them instantly. This is model serialisation; it does not store
training data.

**Q48. Why are Matplotlib and Seaborn used?**
A: They generate the genuine EDA figures, confusion matrices, model comparison
and feature-importance charts in `reports/figures/`, which the app displays.

**Q49. What happens on a fresh Streamlit Cloud clone?**
A: `src/bootstrap.py` downloads the exact KC1 CSV, verifies its SHA-256, and
runs `python -m src.train` once if artifacts are missing. `@st.cache_resource`
prevents repeating this on every rerun. Failures are shown clearly and never
replaced with fake data.

## I. Limitations and Future Work

**Q50. What are the main limitations and improvements?**
A: Limitations: one small historical project, 26% Buggy after deduplication,
20 conflicting-label pairs, default recall 0.4921 below the proposed 0.50,
feature importance is not causal, risk is an estimate, no authentication.
Improvements: validate on more NASA projects, add cost-sensitive evaluation,
explore calibration or a validation-selected threshold policy with explicit
approval, add CI tests, and add authentication before any public deployment.
