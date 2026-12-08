# Team Plan: Breast Tumour Diagnosis Classification

AIT511 Machine Learning · Project II · Problem 3.4 · **Deadline: Thursday 10 December 2026**

| Member | Task | Depends on | Target finish (IST) | Rubric part (marks) |
|---|---|---|---|---|
| **Jay Bhagat** | 1. Repo setup, dataset, problem formulation, EDA | none | Tue 8 Dec, 2 PM | Dataset + EDA (2) |
| **Ronak Soni** | 2. Preprocessing, feature engineering, PCA / clustering | Task 1 | Tue 8 Dec, 9 PM | Preprocessing + FE (2) |
| **Yug Sahani** | 3. Model experiments, tuning, final evaluation, saved model | Task 2 | Wed 9 Dec, 1 PM | Models + analysis (3) |
| **Swapnil Ganguly** | 4. Streamlit app, README, requirements, run test | Task 3 | Wed 9 Dec, 9 PM | Streamlit + demo (3) |
| **Everyone** | 5. Final report (PDF) and viva preparation | Tasks 1–4 | Thu 10 Dec, morning | Report + viva (5) |

The tasks run **strictly in order**: each one needs the files the previous one pushed. While you wait for your turn, clone the repo, set up your environment and read the earlier notebooks. **Anyone can be asked about any part in the viva.**

---

## Rules for the whole team

1. **Use the shared settings in `src/config.py`**: `target` 1 = malignant (positive class), `RANDOM_STATE = 42`, `CV_FOLDS = 5`. Do not change them without telling everyone.
2. **Never re-split the data.** Always use `load_train()` / `load_test()` from `src/data.py`.
3. **The test set is touched once**, by Task 3, for the final evaluation. All choices (preprocessing, models, hyper-parameters, threshold) are made with **stratified 5-fold CV on the training set**.
4. **Fit everything inside a scikit-learn `Pipeline`**, so scalers, transformers, PCA and feature filters learn only from the training folds and nothing leaks.
5. **Primary metric: recall on the malignant class.** Always report precision, F1, ROC-AUC and PR-AUC next to it, so a model cannot "win" by calling everything malignant.
6. **Colours used in every figure:** benign `#257de0` (blue), malignant `#f47230` (orange). Save report figures to `reports/figures/` with a number prefix (`07_…`, `08_…`).
7. **Each task ends with a short `reports/<task>_summary.md`** listing the decisions, the key numbers and the figures. These summaries become the report.
8. **Only edit your own task's files.** If you need to change an earlier file, tell its owner.

---

## Git workflow

### One-time setup

**Jay (repo owner):**
1. On GitHub, create a new repository `breast-tumour-diagnosis-ml`, **without** a README, .gitignore or licence (the project already has these files).
2. Go to Settings → Collaborators → *Add people*, and add Ronak, Yug and Swapnil. Each of them accepts the invitation from their email.

**Every member, on their own laptop:**
```bash
git clone https://github.com/jaybhagat1804/breast-tumour-diagnosis-ml.git
cd breast-tumour-diagnosis-ml
git config user.name  "Your Name"            # your own name, so the commits show who did what
git config user.email "you@example.com"      # the email of your GitHub account

python -m venv .venv
# Windows:          .venv\Scripts\activate
# macOS / Linux:    source .venv/bin/activate
pip install -r requirements.txt
```

### For your task
```bash
git pull                                   # 1. get the previous task's work first
# 2. do your task: notebooks/, src/, reports/ ...
git status                                 # 3. check what changed (no .venv, no junk)
git add .
git commit -m "Task N (Your Name): short description"
git push                                   # 4. publish
```
Then **message the next person** in the team group: "Task N pushed, you can start."

If `git push` is rejected because the remote has new commits, run `git pull --rebase` and push again.

### Getting Claude's help with your task
Open a chat with Claude, attach `TEAM_PLAN.md` and the `reports/*_summary.md` files from the earlier tasks (or a zip of the repo), and say:
*"I'm <name>, doing Task N from TEAM_PLAN.md. The earlier tasks are pushed. Build my part."*

---

## Task 1: Jay Bhagat · Repo setup, dataset, problem formulation, EDA

**Status: ✅ done (pushed by Jay).**

What's included:
* Repository structure, `README.md`, `.gitignore`, `requirements.txt`, this plan
* `src/config.py`: shared paths and constants · `src/data.py`: downloads WDBC from UCI, checks it, makes the frozen stratified 80/20 split
* `notebooks/01_eda.ipynb`: problem formulation, dataset justification, data quality, target distribution, skewness, outliers, feature–target relationships, multicollinearity, with an observation after every plot
* `reports/figures/01–06_*.png`, `reports/eda_summary.md`, `data/README.md` (source, licence, download log)

Steps for Jay:
1. Create the GitHub repo and add the collaborators (above).
2. Unzip the project, open a terminal **in the project folder**, create the venv and install the requirements.
3. `python -m src.data`: downloads from UCI and writes `data/raw/` and `data/processed/`. It should print `train: 455 rows | malignant 37.4%` and `test: 114 rows | malignant 36.8%`.
4. `jupyter notebook notebooks/01_eda.ipynb`, then **Kernel → Restart & Run All**. Read every observation; you will present this part.
5. Push (commands in the README "Task 1 push" section). Tell Ronak.

Handing over to Ronak: the summary table at the end of the notebook (section 10) and `reports/eda_summary.md`.

---

## Task 2: Ronak Soni · Preprocessing, feature engineering, dimensionality reduction, clustering

**Status: ✅ done (pushed by Ronak).** Results: `reports/preprocessing_summary.md`.

**Depends on:** Task 1 (`data/processed/*.csv`, EDA findings).
**Rubric:** Preprocessing and Feature Engineering (2 marks), plus the PCA/SVD and K-Means/GMM part of the model experiments.

**Create:**
* `src/preprocessing.py`: one function `build_preprocessor(variant)` that returns an unfitted scikit-learn `Pipeline`, plus any custom transformer. Variants to provide:
  * `"standard"`: `StandardScaler`
  * `"log_standard"`: `log1p` (via `FunctionTransformer`) + `StandardScaler`
  * `"power"`: `PowerTransformer(method="yeo-johnson")` (also standardises)
  * `"robust"`: `RobustScaler`
  * `"corr_filter"`: a custom `CorrelationFilter(threshold=0.95)` transformer, **fitted on training folds only**, followed by the best scaler
  * `"pca"`: best scaler + `PCA(n_components=0.95)`
* `notebooks/02_preprocessing.ipynb` with:
  1. **Justify each step from the EDA**: no imputation or encoding needed (and why); drop `id`; keep outliers (and why); scale; skew; collinearity.
  2. **Compare the variants with CV**: the same baseline model (e.g. `LogisticRegression(max_iter=5000)`), stratified 5-fold, scoring recall / precision / F1 / ROC-AUC. Save the table to `reports/preprocessing_comparison.csv`. Choose the default variant and justify it.
  3. **Feature selection**: does dropping the weak features (`texture_se`, `fractal_dimension_mean`, `smoothness_se`, `symmetry_se`) or the correlation filter change the CV scores? Also try L1-based selection (`SelectFromModel` with L1 logistic regression) and report which features survive.
  4. **Feature engineering (optional, keep only if CV improves)**: e.g. `worst / mean` ratios (how far the largest cells exceed the average). Explain the result either way.
  5. **PCA / SVD**: explained-variance curve; number of components for 90 / 95 / 99% variance; 2-D PCA scatter coloured by class; the top loadings of PC1 and PC2 (what they mean physically). Note that PCA is the SVD of the centred data matrix (`TruncatedSVD` gives the same result on centred data).
  6. **K-Means (k = 2) and GMM** on the preprocessed training data: choose GMM components with BIC (1–6); compare clusters with the true labels (adjusted Rand index, cluster-vs-class table). Explain how this supports the supervised task: how naturally separable the classes are. These methods do not replace the classifier.
  7. All figures saved as `reports/figures/07_*` to `12_*`.
* Add `DEFAULT_PREPROCESSOR = "<chosen variant>"` to `src/config.py`.
* `reports/preprocessing_summary.md`: decisions, CV table, PCA/clustering findings, figure list.

**Done when:** `from src.preprocessing import build_preprocessor` works for every variant, the notebook runs top to bottom, and the summary is written. Push. Tell Yug.

---

## Task 3: Yug Sahani · Model experiments, tuning, evaluation, saved model

**Status: ✅ done (Yug).** Results: `reports/modeling_summary.md`. Final model: L1 logistic regression (`C=0.3`, balanced), threshold 0.31; test recall 0.976 (41/42).

**Depends on:** Task 2 (`src/preprocessing.py`, `DEFAULT_PREPROCESSOR`).
**Rubric:** Variety of Models and Experimental Analysis (3 marks).

**Notes from Task 2 (read `reports/preprocessing_summary.md` first):**
* Use the preprocessing chosen per model family: `build_preprocessor(C.PREPROCESSOR_FOR["lda"])`, etc. That means `power` for LR and SVC, `l1_select` for LDA and Naive Bayes, and `none` for trees.
* scikit-learn 1.9 deprecates `penalty=`. Write L1 as `LogisticRegression(l1_ratio=1, solver="liblinear")` and L2 as the default (`l1_ratio=0`).
* With default settings, LR and SVC already reach CV recall ≈ 0.95 and F1 ≈ 0.96–0.97. Most remaining errors are ~34 atypical cases (benign-looking malignant tumours), so `class_weight="balanced"` and the threshold tuning are where recall can still improve.
* Task 2 used stratified 5-fold CV **repeated 5 times** for stable comparisons. Use plain 5-fold inside `GridSearchCV` (faster), and the repeated version for the final comparison table if time allows.
* Your figures start at number **13**.

**Create:** `src/models.py` (model + parameter-grid definitions), `notebooks/03_modeling.ipynb`, and the saved model.

1. **Validation:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the training set only, with `GridSearchCV` or `RandomizedSearchCV`. Each model is a `Pipeline(preprocessor → model)`.
2. **Scoring:** recall, precision, F1, **F2** (`make_scorer(fbeta_score, beta=2)`), ROC-AUC, PR-AUC (`average_precision`), accuracy. **Select on F2** (recall counts twice as much as precision, so the "everything malignant" model cannot win); break ties with ROC-AUC.
3. **Models, every one required by the brief:**
   * `DummyClassifier` (majority class): the baseline to beat
   * Logistic Regression **L2** and **L1** (`C`, `class_weight` none / balanced; L1 = `l1_ratio=1, solver="liblinear"`)
   * Gaussian **Naive Bayes** (`var_smoothing`); also try it on PCA inputs
   * **LDA** (`solver="lsqr"`, `shrinkage` none / "auto")
   * **Decision Tree** (`max_depth`, `min_samples_leaf`, `criterion`, `class_weight`)
   * **Random Forest** (`n_estimators`, `max_depth`, `max_features`, `min_samples_leaf`, `class_weight`)
   * **Gradient Boosting** (`n_estimators`, `learning_rate`, `max_depth`, `subsample`)
   * **SVC**, linear and RBF kernels (`C`, `gamma`, `class_weight`, `probability=True`)
   * at least two models on the `"pca"` preprocessing variant, to show whether PCA helps
4. **Consolidated comparison table** → `reports/model_comparison.csv`: model, preprocessing, best hyper-parameters, CV mean ± std of every metric, fit time, and **one line of observation per model**. Add a bar chart with error bars (`reports/figures/13_model_comparison.png`).
5. **Choose the final model from the CV evidence** and explain why, not only which score was highest. If two models are within one standard deviation, prefer the simpler or more interpretable one.
6. **Decision threshold:** use out-of-fold probabilities (`cross_val_predict(..., method="predict_proba")`) on the training set to pick the threshold that gives recall ≥ 0.98 with the best precision (or maximises F2). Record it.
7. **Final test evaluation, done once:** confusion matrix, accuracy, precision, recall, F1, ROC-AUC, PR-AUC, ROC and PR curves, at the 0.5 threshold **and** at the tuned threshold. Look at the false negatives one by one. Save `reports/test_metrics.json` and figures `14_*` to `16_*`.
8. **Interpretation:** coefficients (if linear) and/or permutation importance (`reports/figures/17_feature_importance.png`); note that correlated features share importance.
9. **Save for the app:**
   * `models/final_model.joblib`: the full fitted `Pipeline` (preprocessing + model)
   * `models/model_metadata.json`: model name, best parameters, threshold, feature order (`C.FEATURES`), CV metrics, test metrics, **scikit-learn version**, training date
10. `reports/modeling_summary.md`.

**Done when:** `joblib.load("models/final_model.joblib").predict_proba(X_test)` works in a fresh Python session. Push. Tell Swapnil.

---

## Task 4: Swapnil Ganguly · Streamlit app, README, requirements, run test

**Status: ✅ done (Swapnil).** Results: `reports/app_summary.md`, screenshots `reports/figures/app_*.png`. Run: `python -m streamlit run app/app.py`. Requirements pinned; Python 3.12–3.14.

**Depends on:** Task 3 (`models/final_model.joblib`, `models/model_metadata.json`, `reports/model_comparison.csv`, `reports/test_metrics.json`, figures).
**Rubric:** Streamlit Application and Demonstration (3 marks).

**Notes from Task 3 (read the hand-off section of `reports/modeling_summary.md` first):**
* `predict()` uses 0.5. Classify with `proba >= metadata["threshold"]` (0.31), and show the "uncertain, needs further review" message when `metadata["uncertain_band"][0] <= proba < metadata["uncertain_band"][1]` (0.15 to 0.70; this band holds 87% of the out-of-fold errors).
* The model was saved with **scikit-learn 1.9.1** (Python 3.14). scikit-learn 1.9.1 has no wheels for Python 3.10, so pin `scikit-learn==1.9.1` and change the README's Python note to 3.12+ (or whichever version you test the fresh clone on).
* Insight-page material: figures 13 (comparison), 15 (confusion matrices), 16 (ROC/PR), 17 (importance), plus `reports/model_comparison.csv` and `reports/test_metrics.json`.

**Create:** `app/app.py` (plus `app/utils.py` if useful). The brief requires every item marked ✔.

* **Overview page** ✔: the problem, dataset, intended use and limitations. Show the **"educational only, not a clinical diagnostic tool"** notice clearly.
* **Predict page** ✔:
  * enter the 30 features as sliders or number inputs in three expanders (mean / se / worst). Defaults are the training medians; ranges come from the training min/max (from `data/processed/train.csv`).
  * a "load an example from the test set" selector (also shows the true label), so the demo is quick
  * CSV upload for batch prediction, with a downloadable template
  * output ✔: predicted class, **probability of malignancy**, the threshold used, a probability bar, and a note when the case is close to the threshold
* **Model insights page** ✔: model-comparison table and chart, confusion matrix, ROC/PR curves, feature importance (read from `reports/`).
* **Data explorer page**: class balance and an interactive histogram of any feature by class.
* Load the model once with `@st.cache_resource` + `joblib.load`; check the feature order against the metadata. The saved pipeline uses classes from `src/preprocessing.py`, so run the app from the repository root and add the root folder to `sys.path` at the top of `app.py`.
* For uncertain cases (probability near the threshold), show a clear "uncertain, needs further review" message. Task 2 found that most errors come from a small group of atypical cases.
* Use the team colours (benign blue, malignant orange).

Also:
* **Pin `requirements.txt`** to the exact versions used (at least the same `scikit-learn` version as in `model_metadata.json`, or the saved model may not load).
* **README**: the "Run the app" section (`streamlit run app/app.py`), with Windows and macOS/Linux commands.
* **Fresh-clone test**: clone into a new folder, create a new venv, `pip install -r requirements.txt`, run the app, and fix anything that breaks. This is what the examiner will do.
* Screenshots of every page → `reports/figures/app_*.png` (needed for the report).
* Optional: deploy on Streamlit Community Cloud (needs the repo to be public; main file `app/app.py`). The brief only requires running locally.
* `reports/app_summary.md`.

**Done when:** a fresh clone runs the app with no errors and every page works. Push. Tell everyone.

---

## Task 5: Everyone · Final report and viva

To be planned once Tasks 1–4 are pushed. The `reports/*_summary.md` files and figures are the raw material. The report must cover the 9 items in section 5.7 of the brief, including the **consolidated model-comparison table** and the **best CV score of every model tried**. Before the viva, every member runs the app and reads all four notebooks.

---

## Submission checklist (brief section 5.8)

- [ ] Final report (PDF)
- [ ] Notebooks / source code for analysis, preprocessing, training, evaluation (`notebooks/`, `src/`)
- [ ] Streamlit app source (`app/`)
- [ ] Saved model + preprocessing pipeline (`models/final_model.joblib`)
- [ ] `requirements.txt` and `README.md` with setup and run instructions
- [ ] Dataset source link and instructions (`data/README.md`)
