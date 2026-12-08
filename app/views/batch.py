"""Batch page: upload a CSV of cases -> checked inputs, predictions, optional scoring, downloadable results."""
import numpy as np
import pandas as pd
import streamlit as st

from common import (C, classify_many, disclaimer, load_metadata, load_split, predict_proba, template_csv,
                    true_labels, validate_batch)


def _use_test_set() -> None:
    st.session_state["batch_source"] = "test"


def _read_upload(upload) -> pd.DataFrame | None:
    try:
        upload.seek(0)                             # read from the start on every rerun
        return pd.read_csv(upload)
    except Exception as err:                       # not a CSV, empty file, wrong encoding ...
        st.error(f"Could not read **{upload.name}** as a CSV file: {err}")
        return None


def render() -> None:
    meta = load_metadata()
    thr = meta["threshold"]
    lo, hi = meta["uncertain_band"]

    st.title("📄 Batch prediction (CSV)")
    st.markdown("Upload a CSV file with one case per row and the **30 feature columns** (same names as in the "
                "template). Optional columns: `id`, and a true label as `target` (1 = malignant, 0 = benign) or "
                "`diagnosis` (M / B). If a label is present, the app also scores its predictions.")
    disclaimer()

    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Download a template CSV (3 real cases)", data=template_csv(),
                       file_name="breast_tumour_template.csv", mime="text/csv")
    c2.button("📂 Use the 114-case test set as an example", on_click=_use_test_set,
              help="Loads data/processed/test.csv, which includes the true labels.")

    upload = st.file_uploader("Upload a CSV file", type=["csv"])

    # -------- choose the input table
    if upload is not None:
        raw, source = _read_upload(upload), upload.name
        if raw is None:
            return
    elif st.session_state.get("batch_source") == "test":
        raw, source = load_split("test"), "test set (data/processed/test.csv)"
    else:
        st.info("Upload a CSV file, or click **Use the 114-case test set as an example**.")
        return

    st.markdown(f"**Input:** {source}: {len(raw)} rows × {raw.shape[1]} columns")

    # -------- check it
    clean, report = validate_batch(raw)
    if report["missing_columns"]:
        st.error(f"**{len(report['missing_columns'])} required column(s) are missing:** "
                 f"{', '.join(report['missing_columns'])}. Download the template to see the expected format.")
        return
    if report["dropped_rows"]:
        st.warning(f"Skipped **{len(report['dropped_rows'])} row(s)** with empty or non-numeric values: "
                   f"rows {', '.join(map(str, report['dropped_rows'][:20]))}"
                   f"{' ...' if len(report['dropped_rows']) > 20 else ''}.")
    if report["negative_rows"]:
        st.warning(f"Skipped **{len(report['negative_rows'])} row(s)** with negative values (all measurements "
                   f"must be ≥ 0): rows {', '.join(map(str, report['negative_rows'][:20]))}.")
    if report["extra_columns"]:
        st.caption(f"Ignored columns: {', '.join(report['extra_columns'])}")
    if clean.empty:
        st.error("No usable rows left after the checks.")
        return
    if report["out_of_range_rows"]:
        st.info(f"{report['out_of_range_rows']} row(s) have at least one value outside the range seen in "
                f"training. Their predictions are extrapolations.", icon="📏")

    # -------- predict
    p = predict_proba(clean)
    res = classify_many(p)
    res.insert(0, "row", (clean.index + 1).to_numpy())
    if "id" in clean.columns:
        res.insert(1, "id", clean["id"].to_numpy())
    y = true_labels(clean)
    has_labels = y is not None and y.notna().all()
    if has_labels:
        y = y.astype(int).to_numpy()
        res["true diagnosis"] = np.where(y == 1, "malignant", "benign")
        res["correct"] = (res["prediction"] == res["true diagnosis"])

    # -------- summary
    st.subheader("Results")
    m = st.columns(4)
    m[0].metric("Cases predicted", len(res))
    m[1].metric("Predicted malignant", int((res["prediction"] == "malignant").sum()))
    m[2].metric("Predicted benign", int((res["prediction"] == "benign").sum()))
    m[3].metric("Uncertain (needs review)", int(res["uncertain"].sum()),
                help=f"Probability between {lo:.2f} and {hi:.2f}.")

    if has_labels:
        pred = (res["prediction"] == "malignant").to_numpy().astype(int)
        tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
        st.markdown(f"**Scored against the true labels** (threshold {thr:.2f}):")
        s = st.columns(4)
        s[0].metric("Recall (cancers caught)",
                    f"{tp}/{tp + fn} ({tp / (tp + fn):.1%})" if tp + fn else "n/a")
        s[1].metric("Precision", f"{tp / (tp + fp):.1%}" if tp + fp else "n/a")
        s[2].metric("Accuracy", f"{(tp + tn) / len(y):.1%}")
        s[3].metric("Errors in the uncertain band", f"{int((~res['correct'] & res['uncertain']).sum())} of "
                                                     f"{int((~res['correct']).sum())}")
        cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["true benign", "true malignant"],
                          columns=["predicted benign", "predicted malignant"])
        st.table(cm)

    # -------- table
    views = ["all rows", "uncertain only", "predicted malignant"] + (["errors only"] if has_labels else [])
    if st.session_state.get("batch_view") not in views:   # e.g. "errors only" kept from a labelled file
        st.session_state["batch_view"] = views[0]
    view = st.radio("Show", views, horizontal=True, key="batch_view")
    shown = res
    if view == "uncertain only":
        shown = res[res["uncertain"]]
    elif view == "predicted malignant":
        shown = res[res["prediction"] == "malignant"]
    elif view == "errors only":
        shown = res[~res["correct"]]
    st.dataframe(
        shown, hide_index=True,
        column_config={"P(malignant)": st.column_config.ProgressColumn(
            "P(malignant)", min_value=0.0, max_value=1.0, format="%.3f",
            help=f"Called malignant when ≥ {thr:.2f}")},
    )
    st.caption(f"{len(shown)} of {len(res)} rows shown. 'row' is the row number in the uploaded file "
               f"(1 = first data row).")

    out = clean.copy()
    out["P(malignant)"] = res["P(malignant)"].to_numpy()
    out["prediction"] = res["prediction"].to_numpy()
    out["uncertain"] = res["uncertain"].to_numpy()
    st.download_button("⬇️ Download the predictions (CSV)", data=out.to_csv(index=False).encode("utf-8"),
                       file_name="predictions.csv", mime="text/csv")
