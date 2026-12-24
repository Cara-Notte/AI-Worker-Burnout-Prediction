"""Interactive demo of the three-feature burnout model.

Run: streamlit run app.py
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
import streamlit as st

import burnout

ROOT = Path(__file__).resolve().parent
SATISFACTION = "job_satisfaction_1_5"
REPLACED_TASKS = "ai_replaces_my_tasks_pct"
AI_HOURS = "hours_with_ai_assistance_daily"
FEATURES = [SATISFACTION, REPLACED_TASKS, AI_HOURS]


@st.cache_resource
def load_model():
    """Fit on the same training split as the published experiment."""
    df, _ = burnout.load_data(burnout.DEFAULT_DATA)
    X, y = burnout.make_features(df)
    X_train, _, y_train, _ = train_test_split(X[FEATURES], y, test_size=.2, random_state=burnout.SEED)
    return burnout.make_linear_model(X_train).fit(X_train, y_train), X_train, y_train


@st.cache_data
def load_typical_error() -> float:
    study = json.loads((ROOT / "reports" / "experiment.json").read_text(encoding="utf-8"))["feature_study"]
    row = next(r for r in study["metrics"] if r["feature_set"] == "Forward-selected")
    return row["cv_mae_mean"]


st.set_page_config(page_title="Burnout score explorer")
st.title("Burnout score explorer")
st.write("Move the sliders to see how a linear model trained on one public dataset responds.")
st.warning("This is a portfolio demo, not a health assessment. The dataset's origin and its burnout "
           "scale are unverified, so the score says nothing about a real person.")

model, X_train, y_train = load_model()
typical_error = load_typical_error()


def slider(label: str, feature: str, step: float, fmt: str) -> float:
    values = X_train[feature]
    default = round(round(float(values.median()) / step) * step, 1)
    return st.slider(label, float(values.min()), float(values.max()), default, step, format=fmt)


satisfaction = slider("Job satisfaction (1 to 5)", SATISFACTION, .1, "%.1f")
replaced_tasks = slider("Share of tasks replaced by AI", REPLACED_TASKS, 1., "%.0f%%")
ai_hours = slider("Hours of AI assistance per day", AI_HOURS, .1, "%.1f")

inputs = pd.DataFrame([[satisfaction, replaced_tasks, ai_hours]], columns=FEATURES)
prediction = float(model.predict(inputs)[0])
average = float(y_train.mean())

difference = round(prediction - average, 1)
if difference == 0:
    st.metric("Predicted burnout score", f"{prediction:.1f}", "Same as the dataset average",
              delta_color="off", delta_arrow="off")
else:
    st.metric("Predicted burnout score", f"{prediction:.1f}",
              f"{difference:+.1f} vs. dataset average of {average:.1f}", delta_color="inverse")
st.caption(f"Predictions were off by {typical_error:.1f} points on average in cross-validation. "
           f"Scores in the training data range from {y_train.min():.0f} to {y_train.max():.0f}.")

with st.expander("How this works"):
    st.write("Feature selection inside cross-validation kept these three of 18 inputs, and the smaller "
             "model scored slightly better than the full one. The relationships are associations within "
             "this dataset. They do not show that AI use causes burnout.")
