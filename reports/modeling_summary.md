# Task 3 summary: model experiments, tuning and final evaluation (input for report sections 5 and 6)

Owner: Yug Sahani · Notebook: `notebooks/03_modeling.ipynb` · Code: `src/models.py`
Figures: `reports/figures/13_*` to `17_*` · Tables: `reports/model_comparison.csv`, `reports/hyperparameter_search.csv` (every candidate tried), `reports/test_metrics.json`
Saved model: `models/final_model.joblib` + `models/model_metadata.json`

**Validation:** every candidate is a `Pipeline(prep → clf)` with Task 2's preprocessing per family. Hyper-parameters are tuned by `GridSearchCV` / `RandomizedSearchCV` (40 draws for RF and GB) with stratified 5-fold CV on the 455 training rows. **Selection metric: F2** (recall weighted over precision), ties broken by ROC-AUC. The tuned pipelines are then re-scored on the same 25 splits (5-fold × 5 repeats) for the comparison table. The test set was opened once, after the model and threshold were fixed.

## 1. Model comparison (5 × 5 repeated CV, mean ± SD) — figure 13
| Model | Prep | Best hyper-parameters | Recall | Precision | F2 | ROC-AUC |
|---|---|---|---|---|---|---|
| SVC RBF + PCA | pca | C=3, gamma=0.01, balanced | 0.966 ± 0.026 | 0.969 ± 0.029 | **0.966 ± 0.023** | 0.994 |
| **Logistic Regression L1** | power | C=0.3, balanced | **0.968 ± 0.022** | 0.957 ± 0.034 | **0.966 ± 0.020** | 0.992 |
| SVC RBF | power | C=1, gamma=0.01, balanced | 0.962 ± 0.026 | 0.977 ± 0.028 | 0.965 ± 0.022 | 0.995 |
| SVC linear | power | C=0.3, balanced | 0.961 ± 0.030 | 0.964 ± 0.023 | 0.962 ± 0.025 | 0.994 |
| Gradient Boosting | none | 800 stumps (depth 1), lr=0.3, subsample=0.8 | 0.958 ± 0.030 | 0.972 ± 0.026 | 0.960 ± 0.023 | 0.994 |
| Logistic Regression L2 | power | C=3, balanced | 0.959 ± 0.024 | 0.965 ± 0.030 | 0.960 ± 0.020 | **0.995** |
| Logistic Regression L2 + PCA | pca | C=0.3, balanced | 0.959 ± 0.029 | 0.956 ± 0.028 | 0.958 ± 0.026 | 0.994 |
| Random Forest | none | 400 trees, min_leaf=2, sqrt, balanced | 0.947 ± 0.039 | 0.938 ± 0.042 | 0.945 ± 0.032 | 0.989 |
| LDA | l1_select | shrinkage=0.3 | 0.933 ± 0.036 | **0.991 ± 0.024** | 0.944 ± 0.030 | 0.993 |
| Gaussian Naive Bayes | l1_select | var_smoothing=1e-12 | 0.928 ± 0.036 | 0.949 ± 0.042 | 0.932 ± 0.031 | 0.987 |
| Decision Tree | none | depth=4, min_leaf=10, gini, balanced | 0.918 ± 0.055 | 0.890 ± 0.055 | 0.911 ± 0.044 | 0.964 |
| Gaussian NB + PCA | pca | var_smoothing=0.1 | 0.896 ± 0.053 | 0.944 ± 0.048 | 0.905 ± 0.044 | 0.985 |
| Dummy (majority) | none | none | 0.000 | 0.000 | 0.000 | 0.500 (accuracy 0.626) |

* **Seven models tie at the top** (F2 0.958–0.966; paired differences < 0.01 vs a paired SD of ≈ 0.02). They all *rank* cases almost perfectly (ROC-AUC ≥ 0.992).
* **Linear is enough.** Logistic regression matches the RBF SVC and gradient boosting. Boosting chose depth-1 stumps (an additive model) and the SVC chose a small gamma: the boundary is close to linear after the Yeo-Johnson transform.
* **LDA:** highest precision (0.991), recall only 0.933. **Naive Bayes:** hurt by correlated features. **Single tree:** weakest and most variable.
* **PCA never helps** (SVC +0.001, LR −0.002, NB −0.027 F2). This confirms Task 2.
* **The dummy** has accuracy 0.626 with recall 0, which shows why accuracy is not the selection metric.

## 2. Tuning and class weights (paired, same 25 splits)
* Tuning raised F2 for every model: +0.008 (LR L2) to +0.030 (GB, better in 23/25 splits).
* **Every model with a `class_weight` option chose `"balanced"`, and it is most of the gain.** Turning it off in the tuned model: L1 LR recall 0.968 → 0.949, RBF SVC 0.962 → 0.938, linear SVC 0.961 → 0.938, RF 0.947 → 0.928.
* Trees needed regularisation: default tree ROC-AUC 0.914 → 0.964 with `max_depth=4, min_samples_leaf=10`.

## 3. Final model: L1 logistic regression (`C=0.3`, `class_weight="balanced"`, Yeo-Johnson inputs)
Chosen from the tied top group because:
1. It is tied for the best F2 (paired Δ vs best = −0.0006) and has the **highest CV recall of all models (0.968)**.
2. It is the simplest and most interpretable: linear, and it uses **11 of 30 features**.
3. Its probabilities come from the model itself (log-loss); SVC needs Platt scaling on top.
4. It is fast and tiny (3 KB).

Cost: precision 0.957, about 2 points below the RBF SVC.

## 4. Decision threshold — figure 14
Out-of-fold probabilities on the training set (`cross_val_predict`, 5 shuffles averaged):

| Threshold | OOF recall | OOF precision | Missed cancers / 170 | False alarms / 285 |
|---|---|---|---|---|
| 0.50 (default; also ≈ the F2 optimum, 0.53) | 0.971 | 0.959 | 5 | 7 |
| **0.31** (rule: recall ≥ 0.98, best precision) | **0.982** | 0.856 | 3 | 28 |

* **Chosen: 0.31**, by the rule fixed in the team plan. It catches 2 more cancers for 21 more false alarms, a deliberate screening trade-off.
* `class_weight="balanced"` had already moved the F2-optimal threshold to ≈ 0.5.

## 5. Test set (114 rows: 42 malignant, 72 benign) — figures 15, 16
| | Threshold 0.5 | Threshold 0.31 |
|---|---|---|
| Confusion (TN / FP / FN / TP) | 71 / 1 / 1 / 41 | 67 / 5 / 1 / 41 |
| Recall (95% Wilson CI) | **0.976** (0.877–0.996) | **0.976** (0.877–0.996) |
| Precision | 0.976 | 0.891 |
| Specificity | 0.986 | 0.931 |
| Accuracy | 0.982 | 0.947 |
| F1 / F2 | 0.976 / 0.976 | 0.932 / 0.958 |
| ROC-AUC / PR-AUC | 0.997 / 0.996 | 0.997 / 0.996 |

* The test results are consistent with CV (CV recall 0.968 ± 0.022), with no sign of overfitting.
* On this test set the lower threshold gained no recall: the single missed cancer has P = 0.28, below both thresholds. We did not move the threshold to catch it, because that would be tuning on the test set.

**Errors, one by one:**
* **Missed cancer (test row 16, P = 0.28):** small and regular for a cancer. Worst area, radius and perimeter are at the 12th–14th percentile of training cancers, mean concave points at the 9th, texture at the 4th. K-Means puts it in the benign cluster. It is the "benign-looking malignant" type found in Task 2.
* **False alarms:** mostly small benign masses with very coarse texture (`texture_worst` at the 76th–97th percentile of cancers).
* **Atypical group:** test cases whose K-Means cluster disagrees with the label have an error rate of 25% (2/8), vs 3.8% (4/106) for the rest. This repeats Task 2 (23.5% vs 1.0%).
* **Uncertain band P(malignant) ∈ [0.15, 0.70)**, chosen on out-of-fold training data: 14% of cases, but 87% of errors (error rate 43% inside vs 1% outside). All 6 test errors fall inside it. It is saved in the metadata for the app.

## 6. Interpretation — figure 17
* **Non-zero coefficients** (log-odds per SD of the Yeo-Johnson feature):
  * towards malignant: `area_worst` +1.63, `concave_points_mean` +1.52, `area_se` +1.43, `texture_worst` +1.00, `concavity_worst` +0.55, `symmetry_worst` +0.49, `smoothness_worst` +0.34, `texture_mean` +0.28
  * small negative: `compactness_se` −0.34, `symmetry_se` −0.22, `fractal_dimension_se` −0.09. These are conditional adjustments, not protective effects.
* All 6 features that Task 2 found in every L1 fold are kept. Roughly one feature per measurement family survives.
* **Permutation importance** (out-of-fold, drop in ROC-AUC): `area_worst` 0.047, `concave_points_mean` 0.024, `area_se` 0.012, `texture_worst` 0.009, all others < 0.002.
* **Correlated features share importance:** `radius_worst` and `perimeter_worst` (EDA AUC 0.96–0.97) get zero weight because `area_worst` (r ≈ 0.98) carries the same information. Which twin survives is partly arbitrary.

## Hand-off to Task 4 (Swapnil)
* Load: `joblib.load("models/final_model.joblib")`. It is a full `Pipeline` (PowerTransformer → LogisticRegression). Input: a DataFrame with the 30 columns in the order `metadata["features"]` (= `C.FEATURES`). Output: `predict_proba(X)[:, 1]` = P(malignant).
* **Threshold:** `predict()` uses 0.5. Apply `metadata["threshold"]` (0.31) yourself: `malignant = proba >= 0.31`. Consider showing the 0.5 result too.
* **Uncertain message** when `0.15 <= proba < 0.70` (`metadata["uncertain_band"]`).
* The pipeline needs `src` importable: run from the repo root, with the root on `sys.path` (the pipeline itself only uses scikit-learn classes, but keep this in case the preprocessing changes).
* **Versions:** saved with **scikit-learn 1.9.1**, numpy 2.5.5, pandas 3.1.2, Python 3.14.7 (all in `metadata["versions"]`). Pin `scikit-learn==1.9.1` in `requirements.txt`. **scikit-learn 1.9.1 has no wheels for Python 3.10** (the newest there is 1.7.2), so the README's "Python 3.10–3.12" note needs to change (3.12 is confirmed to have 1.9.1 wheels).
* Figures for the insights page: 13 (comparison), 15 (confusion matrices), 16 (ROC / PR), 17 (importance). Tables: `reports/model_comparison.csv`, `reports/test_metrics.json`.
