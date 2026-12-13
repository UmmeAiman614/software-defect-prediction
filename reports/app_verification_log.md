# Application verification log — final readiness check

Executed on 2026-11-24 in `/home/umme/software-defect-prediction` using the
real `.venv` interpreter, saved Joblib pipelines and `streamlit.testing.v1.AppTest`.
No screenshots were generated (no browser tool is installed); the checks below
verify the actual interface structure and rendered elements.

> **Note (later UI update):** the table below is the original nine-page audit.
> A tenth page, **User Guide**, was added when the interface was simplified.
> The current automated suite runs all **10/10 pages** through `AppTest` and
> passes 108 tests; the historical per-page counts in Section 1 are unchanged.

## 1. Baseline page execution (no upload)

| Page | Exceptions | Errors | Warnings | Tables | Metrics | Charts | Buttons |
|---|---:|---:|---:|---:|---:|---:|---:|
| `app.py` (Home) | 0 | 0 | 0 | 1 | 6 | 0 | 0 |
| `1_Dataset_Upload` | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| `2_Dataset_Analysis` | 0 | 0 | 0 | 5 | 4 | 1 | 0 |
| `3_Training_Comparison` | 0 | 0 | 0 | 5 | 4 | 0 | 0 |
| `4_Bug_Prediction` | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| `5_Risk_Analysis` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `6_Evaluation` | 0 | 0 | 0 | 2 | 1 | 0 | 0 |
| `7_Feature_Importance` | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| `8_Testing_Priority` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**Result: 9/9 pages execute with zero exceptions, zero rendered errors and zero
warnings (original nine-page audit; the current suite covers 10/10).** Charts appear on Dataset Analysis and Risk Analysis after upload
(the baseline Risk page stops at the upload prompt by design).

## 2. Prediction, risk and priority with real demo uploads

Uploaded `demo_data/batch_prediction_sample.csv` (20 genuine KC1 rows):

| Page | Exceptions | Tables | Charts | Download buttons |
|---|---:|---:|---:|---|
| `4_Bug_Prediction` | 0 | 1 | 0 | `⬇️ Download predictions CSV` |
| `5_Risk_Analysis` | 0 | 4 | 1 | n/a |
| `8_Testing_Priority` | 0 | 2 | 0 | `⬇️ Download ranked testing queue (CSV)`, `⬇️ Download full predictions + recommendations (CSV)` |

Uploaded `demo_data/high_risk_examples.csv` on page 5: 0 exceptions, 2 tables,
1 risk-distribution chart, High group rendered without errors.

## 3. Invalid upload handling

| Page | Case | Rendered error (no unhandled exception) |
|---|---|---|
| `1_Dataset_Upload` | HTML page | `Validation failed: This looks like an HTML page (possibly a download error), not a CSV file.` |
| `4_Bug_Prediction` | HTML page | `Could not process file: The uploaded file contains no data rows.` |
| `5_Risk_Analysis` | HTML page | `Validation or prediction failed: The uploaded file contains no data rows.` |
| `4_Bug_Prediction` | text in `loc` | `Non-numeric metric value(s) found in: loc (1 cell(s)). All software metrics must be numeric.` |
| `1_Dataset_Upload` | text in `loc` | same readable validation error |

All cases: **0 unhandled exceptions**.

## 4. Readability, navigation and layout

- Every page calls `st.set_page_config(..., layout="wide")`; Home additionally
  uses `initial_sidebar_state="expanded"` (verified by source inspection).
- Streamlit's default sidebar provides navigation to all 9 pages.
- Deprecated width arguments were removed in the audit; stderr contained **0**
  deprecation/removal warnings during the full AppTest run.
- Tables use `st.dataframe`, metrics use `st.metric`, images use `st.image` and
  charts use `st.pyplot`/`st.bar_chart` with genuine generated data.

## 5. Responsive layout limitation

`layout="wide"` adapts tables and columns to the browser width. Physical
device/small-screen testing was **not** performed because no browser is
available. Manual check: open `http://localhost:8501`, resize the window and
confirm tables scroll rather than clip, and the sidebar collapses on narrow
screens.

## 6. Screenshot availability

No browser/screenshot tool (`chromium`, `firefox`, `playwright`) is installed,
so no images were captured. `reports/screenshots/README.md` gives exact
instructions and filenames for genuine manual captures.
