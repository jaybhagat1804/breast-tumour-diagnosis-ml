# Task 2 summary: preprocessing, feature engineering, PCA and clustering (input for report section 4, and part of section 5)

Owner: Ronak Soni · Notebook: `notebooks/02_preprocessing.ipynb` · Code: `src/preprocessing.py`
Figures: `reports/figures/07_*` to `12_*` · Tables: `reports/preprocessing_comparison.csv`, `feature_selection_comparison.csv`, `pca_components_comparison.csv`

**Validation used throughout:** stratified 5-fold CV repeated 5 times (25 paired splits) on the 455-row training split. Defaults for all models; the test set is never loaded. Every preprocessing step sits inside a scikit-learn `Pipeline`, refitted on each set of training folds, so nothing leaks.

## 1. Preprocessing decisions
| Issue (from EDA) | Decision | Reason |
|---|---|---|
| No missing values / duplicates / categorical features | No imputation, de-duplication or encoding | Nothing to fix |
| `id` column | Never used | Identifier, no meaning |
| 13 exact zeros in concavity features | Kept | Real zeros, all benign |
| Outliers in 30% of rows, 66% malignant | Kept | They are the malignant signal; removing them biases the model towards "benign" |
| Scales differ ~10⁵× | Scale for LR, SVC, LDA, NB, PCA, K-Means, GMM; not for trees | Distance/penalty/variance-based methods need it |
| Skew (23/30 features \|skew\| > 1) | Yeo-Johnson `PowerTransformer` (`power`) | Chosen by CV (below) |
| Redundancy (21 pairs \|r\| > 0.9) | L1 selection for LDA / NB; all 30 features for the rest | Chosen by CV (below) |
| Mild imbalance (63/37) | No SMOTE; stratified CV; class weights and threshold tuning in Task 3 | Imbalance is mild |

## 2. Scaling (CV recall, default models) — figure 07
| Model | none | standard | log1p + standard | **power** | robust |
|---|---|---|---|---|---|
| Logistic Regression | 0.918 | 0.953 | 0.955 | 0.947 | 0.951 |
| Gaussian Naive Bayes | 0.895 | 0.902 | 0.915 | 0.912 | 0.902 |
| LDA (shrinkage) | 0.888 | 0.888 | 0.894 | **0.913** | 0.888 |
| SVC (RBF) | **0.799** | 0.948 | 0.948 | 0.948 | 0.945 |

* Scaling is essential (SVC 0.799 → 0.948).
* LDA is identical under every linear scaler, as theory predicts. Yeo-Johnson raises its recall by 2.5 points (better in 16 of 25 folds, worse in none).
* LR and SVC: the scalers are tied within noise (paired difference ≈ 0.01 or less).
* **Choice: `power` for every scale-sensitive model; `none` for trees.**

## 3. Feature selection and engineering (change in CV F1 vs all 30 features) — figures 08, 09
| Model | drop 4 weak | corr. filter (23) | **L1 select (~11)** | + worst/mean ratios (40) |
|---|---|---|---|---|
| Logistic Regression | −0.003 | +0.002 | +0.002 | +0.002 |
| Gaussian Naive Bayes | −0.001 | **−0.036** (22/25 folds worse) | **+0.016** (16/25 better) | +0.008 |
| LDA | −0.002 | +0.001 | **+0.016** (18/25 better; recall 0.913 → 0.936) | +0.002 |
| SVC | −0.003 | +0.003 | −0.005 | +0.002 |
| Random Forest | −0.001 | −0.000 | **−0.023** (18/25 worse) | +0.006 |

* L1 selection helps the generative models (LDA, NB), which suffer from redundant inputs. It hurts Random Forest.
* Dropping the univariately "weak" features never helps; L1 keeps `symmetry_se` (one of them) in 20 of 25 folds. Weak alone ≠ useless in combination.
* 6 features are kept by L1 in all 25 folds, one per measurement family: `concave_points_mean`, `concavity_worst`, `area_worst`, `texture_worst`, `smoothness_worst`, `symmetry_worst`.
* Engineered worst/mean ratios carry signal (size ratios AUC ≈ 0.89), but the gains are small, because the information is already in the existing columns.

## 4. PCA / SVD — figures 10, 11
* 6 components explain 90% of the variance, 9 explain 95%, 14 explain 99%. PC1 alone: 46.6%.
* PC1 (all 30 loadings positive) is an unsupervised "size and irregularity" axis. On its own it separates the classes with ROC-AUC 0.969.
* With 5 components, LR keeps CV F1 0.959 (vs 0.960 with all 30) and SVC 0.961 (vs 0.966).
* PCA equals the SVD of the centred data; verified numerically to about 1e-12.
* **Used for understanding and visualisation only**: no gain for LR/SVC, beaten by L1 selection for LDA/NB, and less interpretable.

## 5. Clustering (K-Means, GMM) — figure 12
* K-Means: the silhouette is highest at k = 2. The k = 2 clusters agree with the diagnosis on 92.5% of samples (ARI 0.72), with no labels used.
* GMM on 30 features with full covariance: BIC picks 1 component (495 parameters per component vs 455 samples, the curse of dimensionality).
* GMM on the 9 PCA components: BIC picks **2** components, matching the diagnosis on 95.4% of samples (ARI 0.82, the best).
* On the 34 samples where the K-Means cluster disagrees with the diagnosis, logistic regression's error rate is **23.5%** vs **1.0%** elsewhere, and 6 of its 8 false negatives are there. These are the atypical, benign-looking malignant cases that limit recall.

## Hand-off to Task 3 (Yug)
* Build every model as `Pipeline([("prep", build_preprocessor(C.PREPROCESSOR_FOR["<family>"])), ("clf", model)])`.
* scikit-learn 1.9: write L1 logistic regression as `LogisticRegression(l1_ratio=1, solver="liblinear")`; `penalty=` is deprecated.
* Expected starting point (default hyper-parameters): CV recall ≈ 0.95, F1 ≈ 0.96–0.97 for LR/SVC. The remaining errors sit in the ~34 atypical cases, so `class_weight="balanced"` and threshold tuning are where recall can still improve.
* The saved model contains classes from `src.preprocessing`, so `src` must be importable when the model is loaded (Task 4: run the app from the repository root).
* Report figures from Task 3 onwards start at number **13**.
