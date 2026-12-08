"""Predict page: one case -> probability of malignancy, class at the tuned threshold,
uncertain-case warning and a per-feature explanation."""
import numpy as np
import pandas as pd
import streamlit as st

from common import (C, FEATURE_HELP, STAT_LABELS, classify, contribution_chart, contributions, disclaimer,
                    feature_stats, load_model, load_split, out_of_range, predict_proba, probability_bar)

KEY = "inp_{}"          # session-state key of each number input


# ---------------------------------------------------------------- input state
# The current case is kept in st.session_state["case_values"] (not tied to a widget), so it survives
# switching to other pages; the number-input widgets are re-filled from it when the page is shown again.
def _init_state() -> None:
    if "case_values" not in st.session_state:
        st.session_state["case_values"] = {f: float(v) for f, v in feature_stats()["median"].items()}
        st.session_state["case_source"] = {"kind": "median"}
    for f in C.FEATURES:
        if KEY.format(f) not in st.session_state:
            st.session_state[KEY.format(f)] = st.session_state["case_values"][f]


def _set_case(values: pd.Series, source: dict) -> None:
    vals = {f: float(values[f]) for f in C.FEATURES}
    st.session_state["case_values"] = vals
    st.session_state["case_source"] = {**source, "values": vals}
    for f in C.FEATURES:
        st.session_state[KEY.format(f)] = vals[f]


def _load_test_case(idx: int) -> None:
    test = load_split("test")
    _set_case(test.iloc[idx], {"kind": "test", "index": int(idx), "target": int(test[C.TARGET].iloc[idx])})


def _on_select() -> None:
    if st.session_state.get("example_idx") is not None:
        _load_test_case(st.session_state["example_idx"])


def _load_random(target: int) -> None:
    test = load_split("test")
    idx = int(np.random.default_rng().choice(np.where(test[C.TARGET] == target)[0]))
    st.session_state["example_idx"] = idx
    _load_test_case(idx)


def _load_median() -> None:
    _set_case(feature_stats()["median"], {"kind": "median"})


def _is_unchanged(source: dict, current: dict) -> bool:
    saved = source.get("values")
    return saved is not None and all(np.isclose(saved[f], current[f]) for f in C.FEATURES)


# ---------------------------------------------------------------- page
def render() -> None:
    _init_state()
    test = load_split("test")
    stats = feature_stats()

    st.title("🔍 Predict one case")
    st.markdown("Enter the 30 measurements of one FNA sample, or start from a real case of the **held-out test set** "
                "(the model never saw these cases during training).")
    disclaimer()

    # -------- example loader
    with st.container(border=True):
        st.markdown("**Start from an example** (you can then edit any value below)")
        c1, c2, c3, c4 = st.columns([3.2, 1.2, 1.2, 1.4])
        c1.selectbox(
            "Test-set case", list(range(len(test))), key="example_idx", on_change=_on_select,
            index=None, placeholder="Choose a test-set case ...",
            format_func=lambda i: f"Test case #{i}  ·  true diagnosis: {C.CLASS_NAMES[int(test[C.TARGET].iloc[i])]}",
            label_visibility="collapsed",
        )
        c2.button("🎲 Random benign", on_click=_load_random, args=(0,))
        c3.button("🎲 Random malignant", on_click=_load_random, args=(1,))
        c4.button("↺ Training medians", on_click=_load_median, help="Set every feature to its training-set median")

    left, right = st.columns([3, 2], gap="large")

    # -------- 30 inputs, in three groups
    with left:
        st.subheader("Measurements")
        for i, stat in enumerate(C.STATS):
            with st.expander(f"**{stat.upper()}**: {STAT_LABELS[stat]}", expanded=(i == 0)):
                cols = st.columns(2)
                for j, base in enumerate(C.BASE_FEATURES):
                    f = f"{base}_{stat}"
                    s = stats.loc[f]
                    cols[j % 2].number_input(
                        base.replace("_", " "),
                        min_value=0.0, max_value=float(s["max"]) * 3, step=float(s["step"]),
                        format=f"%.{int(s['decimals'])}f", key=KEY.format(f),
                        help=f"{FEATURE_HELP[base]}. Training range: {s['min']:.{int(s['decimals'])}f} to "
                             f"{s['max']:.{int(s['decimals'])}f} (median {s['median']:.{int(s['decimals'])}f}).",
                    )

    current = {f: float(st.session_state[KEY.format(f)]) for f in C.FEATURES}
    st.session_state["case_values"] = current
    row = pd.DataFrame([current])[C.FEATURES]
    p = float(predict_proba(row)[0])
    r = classify(p)

    # -------- result
    with right:
        st.subheader("Prediction")
        with st.container(border=True):
            if r["label"] == "malignant":
                st.markdown("## :orange[● Malignant]")
            else:
                st.markdown("## :blue[● Benign]")
            st.metric("Probability of malignancy", f"{p:.1%}")
            st.markdown(probability_bar(p), unsafe_allow_html=True)
            lo, hi = r["band"]
            if r["uncertain"]:
                st.warning(f"**Uncertain: needs further review.** The probability lies between {lo:.2f} and "
                           f"{hi:.2f}. In cross-validation this band held about 14% of cases but about 87% of the "
                           f"model's errors.", icon="⚠️")
            else:
                st.success(f"**Clear-cut case.** The probability is outside the uncertain band "
                           f"({lo:.2f} to {hi:.2f}), where the model is rarely wrong.", icon="✅")
            st.caption(f"Called malignant when the probability is ≥ **{r['threshold']:.2f}** (a recall-oriented "
                       f"threshold). At the usual 0.5 threshold this case would be called **{r['label_at_0_5']}**.")

        source = st.session_state.get("case_source", {})
        if source.get("kind") == "test":
            truth = C.CLASS_NAMES[source["target"]]
            if _is_unchanged(source, current):
                correct = "✅ correct" if truth == r["label"] else "❌ wrong"
                st.info(f"**True diagnosis of test case #{source['index']}: {truth}** (prediction {correct}).")
            else:
                st.info(f"Started from test case #{source['index']} (true diagnosis: {truth}), but some values "
                        f"were edited.")
        outside = out_of_range(row.iloc[0])
        if outside:
            st.warning(f"**{len(outside)} value(s) outside the range seen in training:** "
                       f"{', '.join(outside)}. The prediction is an extrapolation; treat it with extra caution.",
                       icon="📏")

    # -------- explanation
    st.divider()
    st.subheader("Why this prediction?")
    contrib = contributions(row)
    if contrib is None:
        st.info("Per-feature explanations are only available for linear models.")
        return
    clf = load_model()[-1]
    log_odds = float(clf.intercept_[0] + contrib["contribution"].sum())
    st.markdown(
        f"The model adds up one **contribution per feature**: coefficient × value after the Yeo-Johnson "
        f"transform. **Orange bars push towards malignant, blue bars towards benign.** The L1 penalty gave "
        f"weight to only **{len(contrib)} of the 30 features**; the other {30 - len(contrib)} do not affect "
        f"the result.  \nlog-odds = intercept ({clf.intercept_[0]:+.2f}) + sum of contributions "
        f"({contrib['contribution'].sum():+.2f}) = **{log_odds:+.2f}** → probability **{p:.1%}**."
    )
    c1, c2 = st.columns([3, 2], gap="large")
    c1.markdown(contribution_chart(contrib), unsafe_allow_html=True)
    c2.dataframe(contrib[["feature", "contribution", "coefficient", "value after transform"]].round(3),
                 hide_index=True)
