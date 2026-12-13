# Screenshots

No screenshots have been captured or generated in this environment: no browser,
Chromium, Firefox or Playwright installation is available, and fabricated
images are not acceptable for this project.

The application was verified programmatically with Streamlit `AppTest`
(10/10 pages executed with zero exceptions) and a live HTTP/health check.

## Capture genuine screenshots yourself

1. Start the app: `streamlit run app.py` → `http://localhost:8501`.
2. Prepare the files in `demo_data/` (see `reports/PROJECT_DEMO_GUIDE.md`).
3. Use your OS or browser capture tool:
   - Linux/Kali: `gnome-screenshot`, `spectacle`, `flameshot`, or `import -window root` (ImageMagick).
   - Windows: `Win + Shift + S`.
   - macOS: `Cmd + Shift + 4`.
   - Chrome DevTools: `Ctrl+Shift+P` → type *Screenshot* → choose *Capture full size screenshot*.
4. Save the PNGs here with these names (matching `reports/PRESENTATION_OUTLINE.md`):

| File | Page / state |
|---|---|
| `01_prediction.png` | Bug Prediction after uploading `demo_data/batch_prediction_sample.csv` |
| `02_risk.png` | Risk Analysis after uploading `demo_data/high_risk_examples.csv` |
| `03_priority.png` | Testing Priority ranked queue with download buttons |
| `04_evaluation.png` | Evaluation metrics table and a confusion matrix |
| `05_dataset.png` | Dataset Analysis showing 2,109 rows / 897 duplicates |
| `06_home.png` | Home page with navigation |

Do not edit, crop to hide results, or regenerate images artificially.
