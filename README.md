# Breast Tumour Diagnosis Classification

AIT511 Machine Learning · Course Project II · Problem 3.4

Classifies breast masses as **benign** or **malignant** from 30 numeric measurements of cell nuclei (Wisconsin Diagnostic Breast Cancer dataset). Models are compared with special attention to **recall / sensitivity** and false-negative errors, and the final model is served in a **Streamlit** app.

> ⚠️ **Educational machine-learning exercise only. This is not a clinical diagnostic tool and must not be used for medical decisions.**

**Team Amigos:** Jay Bhagat · Ronak Soni · Yug Sahani · Swapnil Ganguly

📄 **Final report (PDF, 10 pages):** [`reports/final_report/Breast_Tumour_Diagnosis_Report.pdf`](reports/final_report/Breast_Tumour_Diagnosis_Report.pdf)

Who does what, and in which order: see [`TEAM_PLAN.md`](TEAM_PLAN.md).

## Progress

| Task | Owner | Status |
|---|---|---|
| 1. Repo, dataset, EDA | Jay Bhagat | ✅ done |
| 2. Preprocessing, feature engineering, PCA / clustering | Ronak Soni | ✅ done |
| 3. Models, tuning, evaluation | Yug Sahani | ✅ done |
| 4. Streamlit app, packaging | Swapnil Ganguly | ✅ done |
| 5. Report | Everyone | ✅ done |

## Repository structure

```
breast-tumour-diagnosis-ml/
├── .streamlit/config.toml    app colours (read when the app is started from the repo root)
├── app/                      Streamlit app (Task 4)
│   ├── app.py                entry point: page menu + start-up model check
│   ├── common.py             cached loading, prediction, threshold, explanations, input checks
│   └── views/                one file per page: overview, predict, batch, insights, explorer
├── data/
│   ├── README.md             dataset source, licence, columns
│   ├── raw/                  wdbc.csv + download_log.json
│   └── processed/            frozen train.csv / test.csv
├── models/                   final_model.joblib (full pipeline) + model_metadata.json (Task 3)
├── notebooks/
│   ├── 01_eda.ipynb          problem formulation + EDA (Task 1)
│   ├── 02_preprocessing.ipynb preprocessing, feature selection, PCA/SVD, K-Means/GMM (Task 2)
│   └── 03_modeling.ipynb     model comparison, tuning, threshold, test evaluation (Task 3)
├── reports/
│   ├── final_report/         final report PDF + LaTeX source (Overleaf)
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

Requires **Python 3.12, 3.13 or 3.14** (tested on Python 3.14.7 and 3.14.10). The package versions are pinned in `requirements.txt` to the ones the model was saved with (scikit-learn 1.9.1 needs Python ≥ 3.11, numpy 2.5 needs Python ≥ 3.12).

**Windows (PowerShell)**
```powershell
git clone https://github.com/jaybhagat1804/breast-tumour-diagnosis-ml.git
cd breast-tumour-diagnosis-ml
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

**macOS / Linux**
```bash
git clone https://github.com/jaybhagat1804/breast-tumour-diagnosis-ml.git
cd breast-tumour-diagnosis-ml
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The commands use `python -m pip` / `python -m streamlit` rather than `pip` / `streamlit`: this works even where Windows Smart App Control blocks the small `.exe` launchers inside the virtual environment.

## Data

The data is already in `data/` (UCI WDBC, CC BY 4.0). To download it again from UCI and rebuild the split:

```bash
python -m src.data --force
```

Details: [`data/README.md`](data/README.md).

## Notebooks

```bash
python -m jupyter notebook
```

Run them in order: `01_eda` → `02_preprocessing` → `03_modeling`. Each one starts with a cell that finds the project root, so open them from the `notebooks/` folder.

## Run the app

From the repository root, with the virtual environment active:

```bash
python -m streamlit run app/app.py
```

The app opens at http://localhost:8501 (if the terminal asks for an email address, just press Enter). Stop it with **Ctrl + C**.

| Page | What it does |
|---|---|
| 🏠 Overview | Problem, key results, how the model works, how to read a prediction, dataset, limitations |
| 🔍 Predict one case | 30 inputs (or a real test-set case), probability of malignancy, decision at the tuned threshold (0.31), "uncertain, needs review" warning for probabilities 0.15–0.70, and a per-feature explanation |
| 📄 Batch prediction (CSV) | Template download, CSV upload with input checks, predictions for every row, scoring when true labels are included, results download |
| 📊 Model insights | Comparison of all candidate models, test-set results at both thresholds, threshold choice, model weights, key preprocessing / PCA / clustering figures |
| 🧭 Data explorer | Per-feature histograms by class, two-feature scatter plot, dataset overview |

**Quick demo:** on *Predict one case* choose **test case #16**. This is the one cancer the model misses (P = 0.28), and the app flags it as *uncertain*. On *Batch prediction*, click **Use the 114-case test set**: recall 41/42, and all 6 errors fall in the uncertain band.

The app reads the model, metadata, data and figures from this repository, so it must be started from the repository root.

## Results in one place

Each task wrote a one-page summary for the report: [`eda_summary.md`](reports/eda_summary.md), [`preprocessing_summary.md`](reports/preprocessing_summary.md), [`modeling_summary.md`](reports/modeling_summary.md), [`app_summary.md`](reports/app_summary.md).
The final report brings them together: [`reports/final_report/`](reports/final_report/).

## Dataset citation

Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
