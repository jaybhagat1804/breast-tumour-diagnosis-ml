"""Model insights page: how the final model was chosen and how it performs (material from Tasks 2 and 3)."""
import json

import pandas as pd
import streamlit as st

from common import C, FIG_DIR, contribution_chart, load_csv_report, load_metadata, load_model


def _figure(name: str, caption: str) -> None:
    path = FIG_DIR / name
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.caption(f"(figure {name} not found in reports/figures)")


def _comparison_table(meta: dict) -> None:
    comp = load_csv_report("model_comparison.csv")
    if comp is None:
        st.info("reports/model_comparison.csv not found.")
        return
    table = pd.DataFrame({
        "model": ["★ " + m if k == meta.get("model_key") else m for k, m in zip(comp["key"], comp["model"])],
        "preprocessing": comp["preprocessing"],
        "recall": comp["recall_mean"], "± recall": comp["recall_sd"],
        "precision": comp["precision_mean"], "F2": comp["f2_mean"], "± F2": comp["f2_sd"],
        "ROC-AUC": comp["roc_auc_mean"],
        "best hyper-parameters": comp["best_params"].map(
            lambda s: ", ".join(f"{k}={v}" for k, v in json.loads(s).items()) if isinstance(s, str) and s.startswith("{") else s),
        "observation": comp["observation"],
    })
    bar = lambda label: st.column_config.ProgressColumn(label, min_value=0.0, max_value=1.0, format="%.3f")
    st.dataframe(table, hide_index=True, column_config={
        "recall": bar("recall"), "precision": bar("precision"), "F2": bar("F2"), "ROC-AUC": bar("ROC-AUC"),
        "± recall": st.column_config.NumberColumn("± recall", format="%.3f"),
        "± F2": st.column_config.NumberColumn("± F2", format="%.3f"),
    })
    st.caption("Mean ± SD over the same 25 splits (stratified 5-fold CV repeated 5 times) on the 455 training "
               "cases. ★ = final model. F2 counts recall twice as much as precision.")


def _test_table(meta: dict) -> pd.DataFrame:
    t, d = meta["test_metrics"]["threshold_tuned"], meta["test_metrics"]["threshold_0.5"]
    rows = [("Recall (sensitivity)", "recall"), ("Precision", "precision"), ("Specificity", "specificity"),
            ("Accuracy", "accuracy"), ("F1", "f1"), ("F2", "f2"), ("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc")]
    out = pd.DataFrame({"metric": [r[0] for r in rows],
                        f"threshold {t['threshold']:.2f} (app)": [round(t[r[1]], 3) for r in rows],
                        "threshold 0.50": [round(d[r[1]], 3) for r in rows]})
    counts = pd.DataFrame({"metric": ["Missed cancers (FN)", "False alarms (FP)", "Correct malignant (TP)",
                                      "Correct benign (TN)"],
                           f"threshold {t['threshold']:.2f} (app)": [t["fn"], t["fp"], t["tp"], t["tn"]],
                           "threshold 0.50": [d["fn"], d["fp"], d["tp"], d["tn"]]})
    return pd.concat([out, counts], ignore_index=True)


def render() -> None:
    meta = load_metadata()
    model = load_model()
    t = meta["test_metrics"]["threshold_tuned"]
    cv = meta["cv_metrics"]

    st.title("📊 Model insights")
    st.markdown(f"Final model: **{meta['model_name']}** "
                f"({', '.join(f'{k} = {v}' for k, v in meta['best_params'].items())}), on "
                f"**{meta['preprocessing']}**-transformed inputs, with decision threshold **{meta['threshold']:.2f}**.")

    m = st.columns(4)
    m[0].metric("CV recall", f"{cv['recall']['mean']:.3f} ± {cv['recall']['sd']:.3f}")
    m[1].metric("CV F2", f"{cv['f2']['mean']:.3f} ± {cv['f2']['sd']:.3f}")
    m[2].metric("Test recall", f"{t['recall']:.3f} ({t['tp']}/{t['tp'] + t['fn']})")
    m[3].metric("Test ROC-AUC", f"{t['roc_auc']:.3f}")

    tabs = st.tabs(["Model comparison", "Test-set results", "Decision threshold", "What the model uses",
                    "Preprocessing, PCA and clustering"])

    with tabs[0]:
        st.markdown("Twelve candidate models (plus a majority-class baseline) were tuned with grid or randomised "
                    "search and compared on the same cross-validation splits. The selection metric was **F2**, "
                    "with ties broken by ROC-AUC.")
        _comparison_table(meta)
        _figure("13_model_comparison.png", "Cross-validated scores of every candidate (mean ± SD).")
        st.markdown(
            "**Why L1 logistic regression?** Seven models are statistically tied at the top (F2 differences "
            "below 0.01, against a fold-to-fold SD of about 0.02). Among them, L1 logistic regression has the "
            "**highest recall**, is the **simplest and most interpretable** (linear, 11 of 30 features), and gives "
            "probabilities directly, without the extra calibration an SVC needs.")

    with tabs[1]:
        st.markdown("The 114-case test set was used **once**, after the model and threshold were fixed.")
        c1, c2 = st.columns([1, 1], gap="large")
        c1.table(_test_table(meta).set_index("metric"))
        with c2:
            _figure("15_test_confusion_matrices.png", "Confusion matrices on the test set at both thresholds.")
        _figure("16_test_curves.png", "ROC and precision-recall curves on the test set.")
        st.markdown(
            "* **Missed cancer (test case #16, P = 0.28):** a small, regular malignant tumour with little texture variation that "
            "looks benign on most measurements. It falls in the **uncertain band**, so the app flags it for review.\n"
            "* **All test errors fall inside the uncertain band** (0.15 to 0.70). Try it on the *Batch prediction* "
            "page with the test-set example.")

    with tabs[2]:
        lo, hi = meta["uncertain_band"]
        oof = meta["oof_metrics_at_threshold"]
        st.markdown(
            f"The default 0.5 threshold treats both errors as equally bad. Here a **missed cancer is worse than a "
            f"false alarm**, so the threshold was lowered using out-of-fold predictions on the training set "
            f"(never the test set). The rule: **highest precision with recall ≥ 0.98**, which gives "
            f"**{meta['threshold']:.2f}**.")
        st.dataframe(pd.DataFrame({
            "threshold": [oof["0.5"]["threshold"], oof["tuned"]["threshold"]],
            "out-of-fold recall": [round(oof["0.5"]["recall"], 3), round(oof["tuned"]["recall"], 3)],
            "out-of-fold precision": [round(oof["0.5"]["precision"], 3), round(oof["tuned"]["precision"], 3)],
            "missed cancers (of 170)": [oof["0.5"]["false_neg"], oof["tuned"]["false_neg"]],
            "false alarms (of 285)": [oof["0.5"]["false_pos"], oof["tuned"]["false_pos"]],
        }), hide_index=True)
        _figure("14_threshold_selection.png", "Recall and precision as the threshold changes (out-of-fold, training set).")
        st.markdown(f"**Uncertain band ({lo:.2f} to {hi:.2f}):** chosen the same way. It contains about 14% of "
                    f"training cases but about 87% of the out-of-fold errors, so predictions in this range are "
                    f"shown with a 'needs further review' warning.")

    with tabs[3]:
        clf = model[-1]
        if hasattr(clf, "coef_"):
            coef = pd.DataFrame({"feature": list(model[:-1].get_feature_names_out()), "contribution": clf.coef_[0]})
            coef = coef[coef["contribution"] != 0].sort_values("contribution", key=abs, ascending=False)
            st.markdown(f"The L1 penalty keeps **{len(coef)} of the 30 features**. Each bar is the change in "
                        f"log-odds of 'malignant' for a one-SD increase of the (Yeo-Johnson transformed) feature.")
            st.markdown(contribution_chart(coef), unsafe_allow_html=True)
            st.caption("Correlated features share information: radius_worst and perimeter_worst have zero weight "
                       "because area_worst (r ≈ 0.98) already carries the same signal. Small negative weights are "
                       "adjustments given the other features, not protective effects.")
        _figure("17_feature_importance.png", "Coefficients and permutation importance (drop in ROC-AUC).")

    with tabs[4]:
        st.markdown("Results from Task 2 that shaped the final pipeline (details in notebooks/02_preprocessing.ipynb).")
        for name, cap in [
            ("07_scaler_comparison.png", "Scaling is essential for distance/penalty-based models; Yeo-Johnson helps LDA most."),
            ("08_feature_selection.png", "L1 feature selection helps LDA and Naive Bayes; dropping weak features never helps."),
            ("11_pca_scatter_and_loadings.png", "PC1 (46.6% of variance) separates the classes almost alone (ROC-AUC 0.969)."),
            ("12_clustering.png", "K-Means and GMM recover the two diagnoses without labels; the 'atypical' cases are where errors concentrate."),
        ]:
            _figure(name, cap)
