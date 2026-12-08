"""Breast Tumour Diagnosis: Streamlit app (Task 4, Swapnil Ganguly).

Run from the repository root:

    python -m streamlit run app/app.py

Educational machine-learning project only. Not a clinical diagnostic tool.
"""
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
for path in (str(ROOT), str(APP_DIR)):          # so `src`, `common` and `views` can be imported
    if path not in sys.path:
        sys.path.insert(0, path)

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Breast Tumour Diagnosis", page_icon="🔬", layout="wide")

from common import load_metadata, model_problems  # noqa: E402
from views import batch, explorer, insights, overview, predict  # noqa: E402

# Stop early, with a clear message, if the saved model and the app disagree about the inputs
problems = model_problems()
if problems:
    st.error("The saved model does not match the app:\n\n" + "\n".join(f"* {p}" for p in problems))
    st.stop()

pages = [
    st.Page(overview.render, title="Overview", icon="🏠", url_path="overview", default=True),
    st.Page(predict.render, title="Predict one case", icon="🔍", url_path="predict"),
    st.Page(batch.render, title="Batch prediction (CSV)", icon="📄", url_path="batch"),
    st.Page(insights.render, title="Model insights", icon="📊", url_path="insights"),
    st.Page(explorer.render, title="Data explorer", icon="🧭", url_path="explorer"),
]
navigation = st.navigation(pages)

with st.sidebar:
    meta = load_metadata()
    st.caption(f"Model: **{meta['model_name']}**  \nDecision threshold: **{meta['threshold']:.2f}**")
    st.caption("⚠️ Educational project, not for clinical use.")

navigation.run()
