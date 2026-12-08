"""Shared helpers for the Streamlit app (Task 4, Swapnil Ganguly).

Everything the pages need lives here: loading the model, metadata and data (cached),
prediction with the tuned threshold, the "uncertain" band, per-case explanations,
input checks and the probability bar.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402

MODEL_PATH = C.MODELS_DIR / "final_model.joblib"
META_PATH = C.MODELS_DIR / "model_metadata.json"
FIG_DIR = C.FIG_DIR

# Team colours (same as every figure in the report)
COLORS = {"benign": "#257de0", "malignant": "#f47230"}
NEUTRAL = "#5b6b7f"
ZONE_COLORS = {"likely benign": "#d6e7fb", "uncertain": "#eeeeee", "likely malignant": "#fde0d0"}

DISCLAIMER = ("**Educational machine-learning project only (AIT511 Course Project II).** "
              "This is **not** a clinical diagnostic tool and must not be used for medical decisions.")

STAT_LABELS = {
    "mean": "Mean over all nuclei in the image",
    "se": "Standard error over the nuclei",
    "worst": "Worst = mean of the 3 largest values",
}
# Definitions from the UCI dataset description
FEATURE_HELP = {
    "radius": "mean distance from the centre to points on the perimeter",
    "texture": "standard deviation of grey-scale values",
    "perimeter": "perimeter of the nucleus",
    "area": "area of the nucleus",
    "smoothness": "local variation in radius lengths",
    "compactness": "perimeter² / area − 1.0",
    "concavity": "severity of concave portions of the contour",
    "concave_points": "number of concave portions of the contour",
    "symmetry": "symmetry of the nucleus",
    "fractal_dimension": "'coastline approximation' − 1",
}


# ---------------------------------------------------------------- loading (cached)
@st.cache_resource(show_spinner="Loading the model ...")
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata() -> dict:
    return json.loads(META_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_split(name: str) -> pd.DataFrame:
    """'train' or 'test' split from data/processed (30 features + target)."""
    return pd.read_csv(C.TRAIN_PATH if name == "train" else C.TEST_PATH)


@st.cache_data
def load_csv_report(filename: str) -> pd.DataFrame | None:
    path = C.REPORTS_DIR / filename
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def load_json_report(filename: str) -> dict | None:
    path = C.REPORTS_DIR / filename
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_data
def feature_stats() -> pd.DataFrame:
    """Training-set range and a sensible input step / display precision for every feature."""
    X = load_split("train")[C.FEATURES]
    stats = pd.DataFrame({"min": X.min(), "median": X.median(), "max": X.max()})
    magnitude = np.floor(np.log10(stats["median"].clip(lower=1e-6)))
    stats["step"] = 10.0 ** (magnitude - 1)
    stats["decimals"] = (3 - magnitude).clip(lower=1).astype(int)
    return stats


def model_problems() -> list[str]:
    """Sanity checks run at start-up: the model must expect exactly C.FEATURES, in order."""
    problems = []
    meta, model = load_metadata(), load_model()
    if meta.get("features") != C.FEATURES:
        problems.append("The feature list in model_metadata.json does not match src/config.py.")
    n_in = getattr(model, "n_features_in_", None)
    if n_in is not None and n_in != len(C.FEATURES):
        problems.append(f"The model expects {n_in} features, the app sends {len(C.FEATURES)}.")
    names = getattr(model, "feature_names_in_", None)
    if names is not None and list(names) != C.FEATURES:
        problems.append("The model's feature order differs from src/config.py.")
    return problems


# ---------------------------------------------------------------- prediction
def predict_proba(X: pd.DataFrame) -> np.ndarray:
    """P(malignant) for every row of X (columns: the 30 features, any order)."""
    return load_model().predict_proba(X[C.FEATURES])[:, 1]


def classify(p: float) -> dict:
    """Apply the tuned threshold and the uncertain band from the metadata to one probability."""
    meta = load_metadata()
    thr = meta["threshold"]
    lo, hi = meta["uncertain_band"]
    return {
        "probability": float(p),
        "threshold": thr,
        "label": "malignant" if p >= thr else "benign",
        "label_at_0_5": "malignant" if p >= 0.5 else "benign",
        "uncertain": bool(lo <= p < hi),
        "band": (lo, hi),
    }


def classify_many(p: np.ndarray) -> pd.DataFrame:
    meta = load_metadata()
    lo, hi = meta["uncertain_band"]
    return pd.DataFrame({
        "P(malignant)": np.round(p, 4),
        "prediction": np.where(p >= meta["threshold"], "malignant", "benign"),
        "uncertain": (p >= lo) & (p < hi),
    })


def contributions(row: pd.DataFrame) -> pd.DataFrame | None:
    """Per-feature contribution to the log-odds of 'malignant' for one case (linear models only).

    For logistic regression: log-odds = intercept + sum(coef_j * z_j), where z_j is feature j
    after the Yeo-Johnson transform. Each term coef_j * z_j is that feature's contribution.
    """
    model = load_model()
    clf = model[-1]
    if not hasattr(clf, "coef_"):
        return None
    z = np.asarray(model[:-1].transform(row[C.FEATURES]))[0]
    try:
        names = list(model[:-1].get_feature_names_out())
    except Exception:
        names = C.FEATURES
    coef = clf.coef_[0]
    out = pd.DataFrame({"feature": names, "value after transform": z, "coefficient": coef,
                        "contribution": coef * z})
    out = out[out["coefficient"] != 0].copy()
    out["direction"] = np.where(out["contribution"] >= 0, "towards malignant", "towards benign")
    return out.sort_values("contribution", key=np.abs, ascending=False).reset_index(drop=True)


def out_of_range(row: pd.Series) -> list[str]:
    """Features whose value lies outside the range seen in the training data."""
    s = feature_stats()
    return [f for f in C.FEATURES if row[f] < s.loc[f, "min"] or row[f] > s.loc[f, "max"]]


# ---------------------------------------------------------------- batch input
def true_labels(df: pd.DataFrame) -> pd.Series | None:
    """If the uploaded file carries labels ('target' 0/1 or 'diagnosis' M/B), return them as 0/1."""
    if "target" in df.columns:
        return pd.to_numeric(df["target"], errors="coerce")
    if "diagnosis" in df.columns:
        return df["diagnosis"].astype(str).str.strip().str.upper().map({"M": 1, "B": 0})
    return None


def validate_batch(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Check an uploaded table. Returns the usable rows and a report of what was wrong."""
    report = {"missing_columns": [c for c in C.FEATURES if c not in df.columns],
              "extra_columns": [c for c in df.columns if c not in C.FEATURES + ["target", "diagnosis", "id"]],
              "dropped_rows": [], "negative_rows": [], "out_of_range_rows": 0}
    if report["missing_columns"]:
        return df.iloc[0:0], report
    X = df[C.FEATURES].apply(pd.to_numeric, errors="coerce")
    bad = X.isna().any(axis=1)
    report["dropped_rows"] = [int(i) + 1 for i in np.where(bad)[0]]       # 1-based row numbers
    neg = (X < 0).any(axis=1) & ~bad
    report["negative_rows"] = [int(i) + 1 for i in np.where(neg)[0]]
    keep = ~bad & ~neg
    s = feature_stats()
    outside = ((X[keep] < s["min"]) | (X[keep] > s["max"])).any(axis=1)
    report["out_of_range_rows"] = int(outside.sum())
    return df.loc[keep].copy(), report


@st.cache_data
def template_csv() -> bytes:
    """Downloadable template: the 30 feature columns, filled with 3 real test cases."""
    test = load_split("test")
    rows = pd.concat([test[test[C.TARGET] == 0].head(2), test[test[C.TARGET] == 1].head(1)])
    return rows[C.FEATURES].to_csv(index=False).encode("utf-8")


# ---------------------------------------------------------------- visuals
# Drawn as plain HTML (rendered with st.markdown(..., unsafe_allow_html=True)) so they look the same
# in every Streamlit version and never depend on chart sizing.
def _pct(v: float) -> str:
    return f"{100 * v:.2f}%"


def probability_bar(p: float) -> str:
    """0-100% bar with the benign / uncertain / malignant zones, the decision threshold and this case."""
    meta = load_metadata()
    lo, hi = meta["uncertain_band"]
    thr = meta["threshold"]
    col = COLORS["malignant"] if p >= thr else COLORS["benign"]
    zones = [(0, lo, "likely benign"), (lo, hi, "uncertain"), (hi, 1, "likely malignant")]
    zone_divs = "".join(
        f'<div style="position:absolute;left:{_pct(a)};width:{_pct(b - a)};top:0;bottom:0;'
        f'background:{ZONE_COLORS[z]};"></div>' for a, b, z in zones)
    ticks = "".join(
        f'<span style="position:absolute;left:{_pct(t)};transform:translateX(-{_pct(t)});">{t:.0%}</span>'
        for t in (0, 0.25, 0.5, 0.75, 1))
    legend = "".join(
        f'<span style="margin-right:14px;white-space:nowrap;"><span style="display:inline-block;width:11px;'
        f'height:11px;background:{ZONE_COLORS[z]};border:1px solid #ccc;vertical-align:-1px;margin-right:4px;">'
        f'</span>{z}</span>' for _, _, z in zones)
    return (
        '<div style="font-size:0.78rem;color:#444;margin:4px 0 10px 0;">'
        f'<div style="position:relative;height:18px;"><span style="position:absolute;left:{_pct(thr)};'
        f'transform:translateX(-{_pct(thr)});white-space:nowrap;">threshold {thr:.2f} ┊</span></div>'
        '<div style="position:relative;height:28px;border:1px solid #d0d0d0;border-radius:5px;overflow:hidden;">'
        f'{zone_divs}'
        f'<div style="position:absolute;left:{_pct(thr)};top:0;bottom:0;border-left:2px dashed #191919;"></div>'
        f'<div style="position:absolute;left:calc({_pct(p)} - 2px);top:0;bottom:0;width:4px;background:{col};'
        'box-shadow:0 0 0 1px #ffffff;"></div></div>'
        f'<div style="position:relative;height:16px;margin-top:2px;">{ticks}</div>'
        f'<div style="position:relative;height:20px;"><span style="position:absolute;left:{_pct(p)};'
        f'transform:translateX(-{_pct(p)});white-space:nowrap;font-weight:700;color:{col};">'
        f'▲ this case: {p:.1%}</span></div>'
        f'<div style="margin-top:6px;">{legend}</div></div>'
    )


def contribution_chart(contrib: pd.DataFrame) -> str:
    """Diverging bars: each feature's contribution to the log-odds (orange = towards malignant, blue = benign)."""
    biggest = float(contrib["contribution"].abs().max()) or 1.0
    rows = []
    for _, r in contrib.iterrows():
        c = float(r["contribution"])
        width = 48 * abs(c) / biggest
        left = 50 if c >= 0 else 50 - width
        color = COLORS["malignant"] if c >= 0 else COLORS["benign"]
        rows.append(
            '<div style="display:flex;align-items:center;margin:4px 0;">'
            f'<div style="width:175px;text-align:right;padding-right:10px;font-size:0.8rem;">{r["feature"]}</div>'
            '<div style="position:relative;flex:1;height:20px;">'
            '<div style="position:absolute;left:50%;top:-4px;bottom:-4px;border-left:1px solid #9a9a9a;"></div>'
            f'<div style="position:absolute;left:{left:.2f}%;width:{width:.2f}%;top:3px;bottom:3px;'
            f'background:{color};border-radius:3px;"></div></div>'
            f'<div style="width:58px;text-align:right;font-size:0.8rem;color:#444;">{c:+.2f}</div></div>'
        )
    header = (
        '<div style="display:flex;font-size:0.75rem;color:#666;margin-bottom:2px;">'
        '<div style="width:175px;"></div><div style="flex:1;display:flex;">'
        f'<div style="flex:1;text-align:right;padding-right:8px;color:{COLORS["benign"]};">← towards benign</div>'
        f'<div style="flex:1;padding-left:8px;color:{COLORS["malignant"]};">towards malignant →</div></div>'
        '<div style="width:58px;text-align:right;">log-odds</div></div>'
    )
    return '<div style="margin:6px 0;">' + header + "".join(rows) + "</div>"


def disclaimer() -> None:
    st.warning(DISCLAIMER, icon="⚠️")
