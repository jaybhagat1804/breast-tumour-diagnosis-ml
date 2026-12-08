"""Data explorer page: the training data, one feature (or two) at a time."""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score

from common import C, COLORS, FEATURE_HELP, FIG_DIR, load_model, load_split


def _histogram(train: pd.DataFrame, feat: str, marker: float | None, bins: int = 30) -> str:
    """Grouped histogram by class, drawn in HTML (blue = benign, orange = malignant)."""
    vals = train[feat]
    edges = np.histogram_bin_edges(vals, bins=bins)
    nb = np.histogram(vals[train[C.TARGET] == 0], edges)[0]
    nm = np.histogram(vals[train[C.TARGET] == 1], edges)[0]
    top = max(nb.max(), nm.max(), 1)
    cols = "".join(
        '<div style="flex:1;display:flex;align-items:flex-end;gap:1px;height:100%;">'
        f'<div title="{lo_:.4g} to {hi_:.4g}: {b} benign" style="flex:1;height:{100 * b / top:.1f}%;'
        f'background:{COLORS["benign"]};border-radius:2px 2px 0 0;"></div>'
        f'<div title="{lo_:.4g} to {hi_:.4g}: {m} malignant" style="flex:1;height:{100 * m / top:.1f}%;'
        f'background:{COLORS["malignant"]};border-radius:2px 2px 0 0;"></div></div>'
        for b, m, lo_, hi_ in zip(nb, nm, edges[:-1], edges[1:]))
    span = edges[-1] - edges[0] or 1.0
    ticks = "".join(
        f'<span style="position:absolute;left:{100 * q:.1f}%;transform:translateX(-{100 * q:.1f}%);">'
        f'{edges[0] + q * span:.4g}</span>' for q in (0, 0.25, 0.5, 0.75, 1))
    mark = ""
    if marker is not None and edges[0] <= marker <= edges[-1]:
        x = 100 * (marker - edges[0]) / span
        mark = (f'<div style="position:absolute;left:{x:.1f}%;top:0;bottom:0;border-left:2px dashed #191919;"></div>'
                f'<div style="position:absolute;left:{x:.1f}%;top:-18px;transform:translateX(-{x:.1f}%);'
                f'font-size:0.75rem;white-space:nowrap;">▼ case on the Predict page ({marker:.4g})</div>')
    legend = (f'<span style="color:{COLORS["benign"]};">■</span> benign &nbsp; '
              f'<span style="color:{COLORS["malignant"]};">■</span> malignant &nbsp; '
              f'<span style="color:#666;">(tallest bar = {top} cases)</span>')
    return (
        '<div style="font-size:0.78rem;color:#444;margin:26px 0 8px 0;">'
        f'<div style="position:relative;display:flex;align-items:flex-end;gap:2px;height:230px;'
        f'border-bottom:1px solid #999;">{cols}{mark}</div>'
        f'<div style="position:relative;height:18px;margin-top:3px;">{ticks}</div>'
        f'<div style="text-align:center;margin-top:2px;">{feat}</div>'
        f'<div style="margin-top:6px;">{legend}</div></div>'
    )


def render() -> None:
    train = load_split("train")
    test = load_split("test")
    model = load_model()
    clf = model[-1]
    weights = dict(zip(model[:-1].get_feature_names_out(), clf.coef_[0])) if hasattr(clf, "coef_") else {}

    st.title("🧭 Data explorer")
    st.markdown("Explore the **455 training cases** (the 114 test cases are kept aside for evaluation). "
                "Blue = benign, orange = malignant.")

    tabs = st.tabs(["One feature", "Two features", "Dataset overview"])

    with tabs[0]:
        c1, c2 = st.columns([2, 1])
        stat = c2.radio("Statistic", C.STATS, horizontal=True, key="exp_stat",
                        format_func={"mean": "mean", "se": "standard error", "worst": "worst"}.get)
        base = c1.selectbox("Measurement", C.BASE_FEATURES, key="exp_base",
                            format_func=lambda b: b.replace("_", " "))
        feat = f"{base}_{stat}"
        st.caption(f"**{feat}**: {FEATURE_HELP[base]}.")
        marker = st.session_state.get("case_values", {}).get(feat)
        st.markdown(_histogram(train, feat, marker), unsafe_allow_html=True)

        y = train[C.TARGET]
        auc = roc_auc_score(y, train[feat])
        summary = train.groupby(train[C.TARGET].map(C.CLASS_NAMES))[feat].describe()[
            ["count", "mean", "25%", "50%", "75%", "min", "max"]]
        s1, s2 = st.columns([3, 2], gap="large")
        s1.dataframe(summary.round(4))
        w = weights.get(feat, 0.0)
        s2.metric("Separates the classes on its own (ROC-AUC)", f"{auc:.3f}",
                  help="0.5 = no signal, 1.0 = perfect separation; below 0.5 = higher values mean benign.")
        s2.metric("Weight in the final model", f"{w:+.2f}" if w else "0 (not used)",
                  help="L1 logistic-regression coefficient on the transformed feature. Correlated features can "
                       "get zero weight because another feature already carries their information.")

    with tabs[1]:
        c1, c2 = st.columns(2)
        fx = c1.selectbox("x-axis", C.FEATURES, index=C.FEATURES.index("perimeter_worst"), key="exp_x")
        fy = c2.selectbox("y-axis", C.FEATURES, index=C.FEATURES.index("concave_points_worst"), key="exp_y")
        if fx == fy:
            st.info("Choose two different features.")
        else:
            # One y-series per class with an explicit colour list: benign is always blue, malignant always orange
            plot = pd.DataFrame({fx: train[fx]})
            for code, name in C.CLASS_NAMES.items():
                plot[name] = train[fy].where(train[C.TARGET] == code)
            series, colours = ["benign", "malignant"], [COLORS["benign"], COLORS["malignant"]]
            try:
                st.scatter_chart(plot, x=fx, y=series, color=colours, x_label=fx, y_label=fy)
            except TypeError:                         # Streamlit without x_label / y_label
                st.scatter_chart(plot, x=fx, y=series, color=colours)
            r = np.corrcoef(train[fx], train[fy])[0, 1]
            st.caption(f"Blue = benign, orange = malignant. Correlation between the two features: r = {r:.2f}. "
                       "Try perimeter_worst vs concave_points_worst: the two classes are almost separated by a "
                       "straight line, which is why a linear model works so well here.")

    with tabs[2]:
        counts = pd.DataFrame({
            "benign": [int((train[C.TARGET] == 0).sum()), int((test[C.TARGET] == 0).sum())],
            "malignant": [int((train[C.TARGET] == 1).sum()), int((test[C.TARGET] == 1).sum())],
        }, index=["training set", "test set"])
        counts["total"] = counts.sum(axis=1)
        counts["malignant share"] = (counts["malignant"] / counts["total"]).map("{:.1%}".format)
        st.dataframe(counts)
        st.markdown("30 features = 10 nucleus measurements × 3 statistics (mean, standard error, worst). No missing "
                    "values. Split 80/20, stratified by diagnosis, with a fixed random seed (42).")
        for name, cap in [
            ("02_mean_feature_distributions.png", "The 10 'mean' features by diagnosis (from the EDA, Task 1)."),
            ("06_correlation_heatmap.png", "Correlations: radius, perimeter and area are almost the same measurement."),
        ]:
            if (FIG_DIR / name).exists():
                st.image(str(FIG_DIR / name), caption=cap)
