# Breast Tumour Diagnosis Classification

AIT511 Machine Learning · Course Project II · Problem 3.4

Classifies breast masses as **benign** or **malignant** from 30 numeric measurements of cell nuclei (Wisconsin Diagnostic Breast Cancer dataset). Models are compared with special attention to **recall / sensitivity** and false-negative errors, and the final model is served in a **Streamlit** app.

> ⚠️ **Educational machine-learning exercise only. This is not a clinical diagnostic tool and must not be used for medical decisions.**

**Team:** Jay Bhagat · Ronak Soni · Yug Sahani · Swapnil Ganguly
Who does what, and in which order: see [`TEAM_PLAN.md`](TEAM_PLAN.md).

## Progress

| Task | Owner | Status |
|---|---|---|
| 1. Repo, dataset, EDA | Jay Bhagat | ✅ done |
| 2. Preprocessing, feature engineering, PCA / clustering | Ronak Soni | ✅ done |
| 3. Models, tuning, evaluation | Yug Sahani | ✅ done |
| 4. Streamlit app, packaging | Swapnil Ganguly | ⏳ next |
| 5. Report | Everyone | ⏳ |

## Repository structure

```
breast-tumour-diagnosis-ml/
├── app/                      Streamlit app (Task 4)
├── data/
│   ├── README.md             dataset source, licence, columns
│   ├── raw/                  wdbc.csv + download_log.json
│   └── processed/            frozen train.csv / test.csv
├── models/                   saved pipeline + metadata (Task 3)
├── notebooks/
│   ├── 01_eda.ipynb          problem formulation + EDA (Task 1)
│   ├── 02_preprocessing.ipynb preprocessing, feature selection, PCA/SVD, K-Means/GMM (Task 2)
│   └── 03_modeling.ipynb     model comparison, tuning, threshold, test evaluation (Task 3)
├── reports/
│   ├── figures/              all figures used in the report
│   ├── *_comparison.csv      cross-validation result tables
│   └── *_summary.md          per-task summaries for the report
├── src/
│   ├── config.py             shared paths and constants (seed, CV folds, features, chosen preprocessing)
│   ├── data.py               download, check, split, load helpers
│   ├── preprocessing.py      build_preprocessor(variant): all preprocessing pipelines
│   └── models.py             candidate models + hyper-parameter grids (Task 3)
├── requirements.txt
└── TEAM_PLAN.md
```

## Setup

Requires Python 3.10–3.12.

```bash
git clone https://github.com/jaybhagat1804/breast-tumour-diagnosis-ml.git
cd breast-tumour-diagnosis-ml
python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The data is already in `data/` (UCI WDBC, CC BY 4.0). To download it again from UCI and rebuild the split:

```bash
python -m src.data --force
```

Details: [`data/README.md`](data/README.md).

## Notebooks

```bash
jupyter notebook
```

Run them in order: `01_eda` → `02_preprocessing` → `03_modeling`. Each one starts with a cell that finds the project root, so open them from the `notebooks/` folder.

## Run the app

*Added in Task 4.*

## Task 1 push (Jay, first time only)

From the project folder, after `python -m src.data` and re-running `01_eda.ipynb`:

```bash
git init
git add .
git commit -m "Task 1 (Jay Bhagat): repo setup, data pipeline, frozen split, EDA"
git branch -M main
git remote add origin https://github.com/jaybhagat1804/breast-tumour-diagnosis-ml.git
git push -u origin main
```

## Dataset citation

Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
