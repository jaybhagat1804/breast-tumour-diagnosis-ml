# Task 4 summary: Streamlit application (input for report section 7)

Owner: Swapnil Ganguly · Code: `app/` · Run: `python -m streamlit run app/app.py` (from the repository root)
Screenshots: `reports/figures/app_*.png`

> The app shows the notice "Educational machine-learning project only. Not a clinical diagnostic tool" on every prediction page and in the sidebar.

## 1. What the app does
| Page | Features | Screenshot |
|---|---|---|
| 🏠 Overview | Problem statement, key results (test recall 41/42 = 97.6%, ROC-AUC 0.997, CV recall 0.968 ± 0.022), how the model works, how to read a prediction, dataset, limitations | `app_overview.png` |
| 🔍 Predict one case | 30 numeric inputs in three groups (mean / standard error / worst), each with its definition and training range as help text; one-click loading of any held-out test case, a random benign or malignant case, or the training medians. Output: predicted class at the tuned threshold, probability of malignancy, a probability bar showing the threshold and the uncertain band, the result at the 0.5 threshold for comparison, the true diagnosis when a test case is unchanged, and a per-feature explanation | `app_predict_case16.png`, `app_predict_explanation.png` |
| 📄 Batch prediction (CSV) | Template download, CSV upload, input checks, predictions with probability bars, filters (uncertain only / predicted malignant / errors only), scoring against true labels when the file has a `target` (0/1) or `diagnosis` (M/B) column, results download | `app_batch_testset.png`, `app_batch_template.png` |
| 📊 Model insights | Comparison table of all 12 candidate models + baseline, test-set results at both thresholds, confusion matrices, ROC / PR curves, threshold choice, the 11 non-zero model weights, key figures from Task 2 | `app_insights_comparison.png`, `app_insights_testset.png` |
| 🧭 Data explorer | Per-feature histogram by class (with the current Predict-page case marked), summary by class, univariate ROC-AUC and the feature's weight in the model; two-feature scatter plot; dataset overview | `app_explorer_histogram.png`, `app_explorer_scatter.png` |

## 2. How the prediction is made
* The saved `models/final_model.joblib` is the **full pipeline** (Yeo-Johnson `PowerTransformer` → L1 `LogisticRegression`, C = 0.3, balanced class weights). The app passes the 30 raw measurements and the pipeline does all preprocessing, exactly as in training.
* **Decision rule** (from `models/model_metadata.json`, never hard-coded): malignant if P(malignant) ≥ **0.31**; flagged **"uncertain, needs further review"** if 0.15 ≤ P < 0.70. In cross-validation that band held about 14% of cases but about 87% of the errors.
* **Explanation:** for the linear model, log-odds = intercept + Σ coefficientⱼ × zⱼ, where zⱼ is feature j after the Yeo-Johnson transform. The app shows each term coefficientⱼ × zⱼ as a bar (orange = towards malignant, blue = towards benign). The terms plus the intercept reproduce the model's probability exactly (checked to machine precision).

## 3. Input handling
* **Single case:** every input accepts 0 up to 3× the training maximum. Values outside the training range trigger a warning that the prediction is an extrapolation.
* **CSV upload:**
  * missing feature columns → clear error naming them, and nothing is predicted
  * rows with empty or non-numeric values → skipped and listed by row number
  * negative values → skipped
  * extra columns → ignored, and listed
  * unreadable or empty files → error message
  * rows outside the training range → counted and flagged
* **Start-up check:** the app compares the model's expected features with `src/config.py` and stops with an error if they differ.
* The model is loaded once (`st.cache_resource`), and data, metadata and report tables are cached (`st.cache_data`).

## 4. Verification
| Check | Result |
|---|---|
| Model reproduces Task 3 test results inside the app | TN 67 / FP 5 / FN 1 / TP 41 at threshold 0.31: recall 97.6%, precision 89.1%, accuracy 94.7% (Batch page, test-set example) |
| Errors vs uncertain band (test set) | **All 6 test errors fall inside the uncertain band**; 9 test cases are flagged in total |
| The one missed cancer (test case #16, P = 0.279) | Predicted benign, but **flagged "uncertain, needs further review"** |
| Explanation consistency | intercept + Σ contributions → exactly the model's probability |
| Bad inputs | messy CSV (text, blank, negative values), missing columns, junk and empty files all handled with messages |
| All pages, all 30 features in the explorer | Rendered without errors (headless smoke test of every page, plus manual testing) |
| Tested environment | Windows 11, Python 3.14.10, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.2, Streamlit 1.68.0 |

**Reproducibility check (what an examiner does):** clone the repository into a new folder → create a new virtual environment → `python -m pip install -r requirements.txt` → `python -m streamlit run app/app.py`. Versions are pinned to the ones the model was saved with; Python 3.12–3.14 is required (numpy 2.5 needs ≥ 3.12).

## 5. Design decisions
* **Threshold and uncertain band are read from the model metadata.** If the model is retrained, the app follows without code changes.
* **The probability bar, explanation bars and histogram are drawn in plain HTML.** In Streamlit 1.68, Altair charts were resized in ways that hid parts of them, so the app uses HTML for these, which renders the same everywhere. The scatter plot uses `st.scatter_chart` with one series per class and an explicit colour list (benign blue, malignant orange, as in every report figure).
* **Commands use `python -m pip` and `python -m streamlit`,** which also work on Windows machines where Smart App Control blocks the `.exe` launchers inside a virtual environment.

## 6. Limitations of the app
* Runs locally for one user. There is no login and nothing is stored, and uploaded files stay in memory only.
* The explanation method applies to linear models. If a non-linear model were deployed, the page shows a notice instead.
* The inputs must be measured the same way as in the WDBC study (digitised FNA images, same image-analysis features). The app cannot check this.
* Not clinically validated: an educational demonstration only.
