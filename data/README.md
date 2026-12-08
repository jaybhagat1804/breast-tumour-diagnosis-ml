# Data

**Dataset:** Breast Cancer Wisconsin (Diagnostic), "WDBC"
**Creators:** W. Wolberg, O. Mangasarian, N. Street, W. Street (University of Wisconsin; donated to UCI in 1995)
**Source:** UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
**Raw file:** https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data
**DOI:** 10.24432/C5DW2B
**Licence:** CC BY 4.0. Redistribution is allowed with attribution, so the files are kept in this repository.

## How the files here are made

```bash
python -m src.data            # download from UCI, check it, create the split
python -m src.data --force    # download again and rebuild the split
```

| File | What it is |
|---|---|
| `raw/wdbc.csv` | Original 569 × 32 table: `id`, `diagnosis` (M/B), 30 numeric features |
| `raw/download_log.json` | Download URL, access date (UTC), row/column count and SHA-256 of the file |
| `processed/train.csv` | 455 rows (80%), 30 features + `target` |
| `processed/test.csv` | 114 rows (20%), 30 features + `target`. **Frozen.** Used only once, for the final evaluation in Task 3. |

`target` = 1 for malignant (positive class), 0 for benign. The split is stratified with `random_state = 42` (see `src/config.py`).
The `id` column is an identifier and is not used as a feature.

## Columns

10 nucleus characteristics × 3 statistics = 30 features, computed from a digitised image of a fine-needle aspirate (FNA) of a breast mass:

* characteristics: `radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`, `concave_points`, `symmetry`, `fractal_dimension`
* statistics: `_mean`, `_se` (standard error), `_worst` (mean of the three largest values)

Example: `radius_mean`, `radius_se`, `radius_worst`.
