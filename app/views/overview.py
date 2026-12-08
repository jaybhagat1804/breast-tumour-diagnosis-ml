"""Overview page: problem, model, how to read a prediction, dataset, limitations."""
import streamlit as st

from common import C, disclaimer, load_csv_report, load_metadata, load_model


def render() -> None:
    meta = load_metadata()
    model = load_model()
    tuned = meta["test_metrics"]["threshold_tuned"]
    cv = meta["cv_metrics"]
    thr = meta["threshold"]
    lo, hi = meta["uncertain_band"]
    clf = model[-1]
    n_used = int((clf.coef_ != 0).sum()) if hasattr(clf, "coef_") else len(C.FEATURES)
    comparison = load_csv_report("model_comparison.csv")
    n_candidates = int((comparison["key"] != "dummy").sum()) if comparison is not None else None

    st.title("🔬 Breast Tumour Diagnosis Classifier")
    st.markdown("Predicts whether a breast mass is **benign** or **malignant** from 30 measurements of "
                "the cell nuclei in a fine-needle aspirate (FNA) image.")
    disclaimer()

    cols = st.columns(4)
    cols[0].metric("Cancers caught on the test set", f"{tuned['tp']} of {tuned['tp'] + tuned['fn']}",
                   help="Recall on the 114 held-out test cases, at the app's decision threshold.")
    cols[1].metric("Test recall", f"{tuned['recall']:.1%}",
                   help="Share of malignant cases the model flags as malignant.")
    cols[2].metric("Test ROC-AUC", f"{tuned['roc_auc']:.3f}",
                   help="How well the model ranks malignant cases above benign ones (1.0 = perfect).")
    cols[3].metric("Cross-validated recall", f"{cv['recall']['mean']:.3f} ± {cv['recall']['sd']:.3f}",
                   help="Mean ± SD over 5 × 5 repeated stratified cross-validation on the training set.")

    st.divider()
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.subheader("How to use this app")
        st.markdown(
            "* **🔍 Predict one case**: enter the 30 measurements (or load a real example from the test set) "
            "and get the probability of malignancy with an explanation.\n"
            "* **📄 Batch prediction (CSV)**: upload a CSV with many cases and download the predictions.\n"
            "* **📊 Model insights**: how the final model was chosen, and how it performs on the test set.\n"
            "* **🧭 Data explorer**: explore the training data feature by feature."
        )

        st.subheader("How the model works")
        params = meta["best_params"]
        st.markdown(
            f"1. The 30 inputs are de-skewed and standardised with a **Yeo-Johnson power transform**.\n"
            f"2. An **L1-regularised logistic regression** (C = {params.get('C')}, "
            f"class weights = {params.get('class_weight')}) combines them. The L1 penalty keeps only "
            f"**{n_used} of the 30 features**, so the model stays simple and explainable.\n"
            f"3. It was chosen from **{n_candidates or 'several'} candidate models** (logistic regression, LDA, "
            f"Naive Bayes, decision tree, random forest, gradient boosting, SVC, with and without PCA) using "
            f"5 × 5 repeated cross-validation and the **F2 score**, which counts recall twice as much as precision."
        )

        st.subheader("How to read a prediction")
        st.markdown(
            f"* The model outputs a **probability of malignancy** between 0 and 1.\n"
            f"* A case is called **malignant when the probability is ≥ {thr:.2f}**, not 0.5. Missing a cancer is "
            f"worse than a false alarm, so this lower threshold was chosen on cross-validation to catch at least "
            f"98% of cancers in the training data, at the cost of more false alarms.\n"
            f"* Cases with a probability between **{lo:.2f} and {hi:.2f}** are flagged **uncertain, needs further "
            f"review**. This band holds about 14% of training cases but about 87% of the model's errors."
        )

    with right:
        st.subheader("Dataset")
        st.markdown(
            "**Breast Cancer Wisconsin (Diagnostic)**, UCI Machine Learning Repository "
            "([link](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), "
            "DOI 10.24432/C5DW2B, CC BY 4.0).\n\n"
            "* 569 samples: 357 benign, 212 malignant\n"
            "* 30 features: 10 nucleus measurements (radius, texture, perimeter, area, smoothness, compactness, "
            "concavity, concave points, symmetry, fractal dimension) × 3 statistics (mean, standard error, worst)\n"
            "* Stratified split: 455 training / 114 test samples"
        )

        st.subheader("Limitations")
        st.markdown(
            f"* **Small dataset** (569 samples) from a single institution (University of Wisconsin, early 1990s). "
            f"Performance on other populations is unknown.\n"
            f"* The measurements must be computed **the same way as in the original study** (digitised FNA images "
            f"and the same image-analysis software). Values from other methods are not comparable.\n"
            f"* **The model makes mistakes.** On the test set it missed {tuned['fn']} of "
            f"{tuned['tp'] + tuned['fn']} cancers and raised {tuned['fp']} false alarms. Errors concentrate in "
            f"atypical cases, which is why uncertain predictions are flagged.\n"
            f"* Probabilities come from a model trained on a small sample. Read them as a risk ranking, not as an "
            f"exact clinical probability.\n"
            f"* **Not clinically validated.** For learning purposes only."
        )

    st.divider()
    st.caption("AIT511 Machine Learning · Course Project II · Team: Jay Bhagat (data and EDA) · Ronak Soni "
               "(preprocessing, PCA, clustering) · Yug Sahani (models and evaluation) · Swapnil Ganguly (app)")
