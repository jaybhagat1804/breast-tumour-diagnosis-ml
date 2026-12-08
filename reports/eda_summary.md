# Task 1 summary: dataset and EDA (input for report sections 1–3)

Owner: Jay Bhagat · Notebook: `notebooks/01_eda.ipynb` · Figures: `reports/figures/01_*` to `06_*`

## Problem formulation
* Binary classification: malignant (1) vs benign (0) breast mass, from 30 numeric nucleus measurements taken from an FNA image.
* Positive class = malignant. A false negative (missed malignancy) is the costly error, so **recall on the malignant class is the primary metric**, read together with precision, F1, ROC-AUC and PR-AUC.
* Educational exercise only; not a clinical diagnostic tool.

## Dataset
* WDBC, UCI ML Repository (DOI 10.24432/C5DW2B, CC BY 4.0). 569 rows, 30 numeric features + ID + diagnosis. 357 benign, 212 malignant.
* Chosen over Wisconsin Original (9 coarse ordinal scores, 16 missing values) and Mammographic Mass (5 predictors, one being the radiologist's BI-RADS judgement), because its 30 continuous, correlated features support a real comparison of scaling, feature selection, PCA and models.
* Frozen stratified 80/20 split (seed 42): train 455 (170 M / 285 B), test 114 (42 M / 72 B). All EDA that informs modelling uses the training split only.

## Key observations (training split)
| # | Observation | Number | Consequence |
|---|---|---|---|
| 1 | Clean data | 0 missing, 0 duplicates, 0 categorical, 0 constant | No imputation or encoding; drop `id` |
| 2 | 13 rows with concavity = concave points = 0 (all benign) | real zeros, not missing | Keep unchanged |
| 3 | Very different scales | `area_worst` max 4,254 vs `fractal_dimension_se` < 0.03 | Standardise for LR / SVC / PCA / K-Means |
| 4 | Mild class imbalance | 62.6% benign / 37.4% malignant (1.7 : 1) | Stratified CV, recall-focused metrics, try `class_weight="balanced"`; no SMOTE needed |
| 5 | Strong right skew | 23/30 features with \|skew\| > 1; `log1p` leaves 15, Yeo-Johnson leaves 0 | Yeo-Johnson `PowerTransformer` is the leading candidate |
| 6 | Many outliers, mostly malignant | 135/455 rows (30%) have an IQR outlier; 66% of those rows are malignant; 100% in `area_*`, `perimeter_se` | Keep outliers (they are the signal); reduce leverage with a transform |
| 7 | Very strong single features | univariate ROC-AUC 0.96–0.97 for `perimeter_worst`, `radius_worst`, `area_worst`, `concave_points_mean/worst` | Linear models should do well; differences between models will be small |
| 8 | Weak single features | `texture_se`, `fractal_dimension_mean`, `smoothness_se`, `symmetry_se`: AUC 0.44–0.51 | Feature-selection candidates; test with CV |
| 9 | Heavy multicollinearity | 21 pairs with \|r\| > 0.9; 24/30 features with VIF > 10 (up to ~4,100) | Regularised LR (L1/L2), LDA with shrinkage, PCA; read tree importances with care |

## Figures for the report
| File | Shows |
|---|---|
| `01_class_balance.png` | Class counts in the training split |
| `02_mean_feature_distributions.png` | Histograms of the 10 `_mean` features by class |
| `03_boxplots_by_class.png` | All 30 standardised features by class (outliers) |
| `04_univariate_auc.png` | Separating power of each single feature |
| `05_pairplot_top_features.png` | Pairwise view of 4 complementary features |
| `06_correlation_heatmap.png` | 30 × 30 correlation matrix |
