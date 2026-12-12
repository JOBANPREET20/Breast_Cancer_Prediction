import json
import os
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from streamlit_option_menu import option_menu

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🎗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "saved_models", "model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "saved_models", "metrics.json")
DATA_PATH = os.path.join(BASE_DIR, "dataset", "breast_cancer.csv")

TASK = "classification"
TARGET = "diagnosis"
POSITIVE_TEXT = 'Tumor is likely MALIGNANT ⚠️'
NEGATIVE_TEXT = 'Tumor is likely BENIGN ✅'
POSITIVE_IS_GOOD = False
PROBA_LABEL = 'Malignancy probability'

# Input form definition: one entry per model feature.
FEATURES = [
    {
        "name": "mean_radius",
        "label": "Mean Radius",
        "group": "Mean Values",
        "type": "number",
        "min": 6.0,
        "max": 29.0,
        "value": 13.0,
        "step": 1.0,
        "format": "%.0f"
    },
    {
        "name": "mean_texture",
        "label": "Mean Texture",
        "group": "Mean Values",
        "type": "number",
        "min": 9.0,
        "max": 40.0,
        "value": 19.0,
        "step": 1.0,
        "format": "%.0f"
    },
    {
        "name": "mean_perimeter",
        "label": "Mean Perimeter",
        "group": "Mean Values",
        "type": "number",
        "min": 43.0,
        "max": 189.0,
        "value": 86.0,
        "step": 1.0,
        "format": "%.0f"
    },
    {
        "name": "mean_area",
        "label": "Mean Area",
        "group": "Mean Values",
        "type": "number",
        "min": 140.0,
        "max": 2510.0,
        "value": 550.0,
        "step": 10.0,
        "format": "%.0f"
    },
    {
        "name": "mean_smoothness",
        "label": "Mean Smoothness",
        "group": "Mean Values",
        "type": "number",
        "min": 0.052,
        "max": 0.164,
        "value": 0.096,
        "step": 0.001,
        "format": "%.3f"
    },
    {
        "name": "mean_compactness",
        "label": "Mean Compactness",
        "group": "Mean Values",
        "type": "number",
        "min": 0.019,
        "max": 0.346,
        "value": 0.093,
        "step": 0.001,
        "format": "%.3f"
    },
    {
        "name": "mean_concavity",
        "label": "Mean Concavity",
        "group": "Mean Values",
        "type": "number",
        "min": 0.0,
        "max": 0.427,
        "value": 0.062,
        "step": 0.001,
        "format": "%.3f"
    },
    {
        "name": "mean_concave_points",
        "label": "Mean Concave Points",
        "group": "Mean Values",
        "type": "number",
        "min": 0.0,
        "max": 0.202,
        "value": 0.034,
        "step": 0.001,
        "format": "%.3f"
    },
    {
        "name": "mean_symmetry",
        "label": "Mean Symmetry",
        "group": "Mean Values",
        "type": "number",
        "min": 0.1,
        "max": 0.31,
        "value": 0.18,
        "step": 0.01,
        "format": "%.2f"
    },
    {
        "name": "mean_fractal_dimension",
        "label": "Mean Fractal Dimension",
        "group": "Mean Values",
        "type": "number",
        "min": 0.049,
        "max": 0.098,
        "value": 0.062,
        "step": 0.001,
        "format": "%.3f"
    },
    {
        "name": "radius_error",
        "label": "Radius Error",
        "group": "Standard Error",
        "type": "number",
        "min": 0.11,
        "max": 2.88,
        "value": 0.32,
        "step": 0.01,
        "format": "%.2f"
    },
    {
        "name": "texture_error",
        "label": "Texture Error",
        "group": "Standard Error",
        "type": "number",
        "min": 0.3,
        "max": 4.9,
        "value": 1.1,
        "step": 0.1,
        "format": "%.1f"
    },
    {
        "name": "perimeter_error",
        "label": "Perimeter Error",
        "group": "Standard Error",
        "type": "number",
        "min": 0.7,
        "max": 22.0,
        "value": 2.3,
        "step": 0.1,
        "format": "%.1f"
    },
    {
        "name": "area_error",
        "label": "Area Error",
        "group": "Standard Error",
        "type": "number",
        "min": 6.0,
        "max": 543.0,
        "value": 25.0,
        "step": 1.0,
        "format": "%.0f"
    },
    {
        "name": "smoothness_error",
        "label": "Smoothness Error",
        "group": "Standard Error",
        "type": "number",
        "min": 0.0017,
        "max": 0.0312,
        "value": 0.0064,
        "step": 0.0001,
        "format": "%.4f"
    },
    {
        "name": "compactness_error",
        "label": "Compactness Error",
        "group": "Standard Error",
        "type": "number",
        "min": 0.002,
        "max": 0.136,
        "value": 0.02,
        "step": 0.001,
        "format": "%.3f"
    },
    {
        "name": "concavity_error",
        "label": "Concavity Error",
        "group": "Standard Error",
        "type": "number",
        "min": 0.0,
        "max": 0.396,
        "value": 0.026,
        "step": 0.001,
        "format": "%.3f"
    },
    {
        "name": "concave_points_error",
        "label": "Concave Points Error",
        "group": "Standard Error",
        "type": "number",
        "min": 0.0,
        "max": 0.053,
        "value": 0.011,
        "step": 0.001,
        "format": "%.3f"
    },
    {
        "name": "symmetry_error",
        "label": "Symmetry Error",
        "group": "Standard Error",
        "type": "number",
        "min": 0.007,
        "max": 0.079,
        "value": 0.019,
        "step": 0.001,
        "format": "%.3f"
    },
    {
        "name": "fractal_dimension_error",
        "label": "Fractal Dimension Error",
        "group": "Standard Error",
        "type": "number",
        "min": 0.0008,
        "max": 0.0299,
        "value": 0.0032,
        "step": 0.0001,
        "format": "%.4f"
    },
    {
        "name": "worst_radius",
        "label": "Worst Radius",
        "group": "Worst Values",
        "type": "number",
        "min": 7.0,
        "max": 37.0,
        "value": 15.0,
        "step": 1.0,
        "format": "%.0f"
    },
    {
        "name": "worst_texture",
        "label": "Worst Texture",
        "group": "Worst Values",
        "type": "number",
        "min": 12.0,
        "max": 50.0,
        "value": 25.0,
        "step": 1.0,
        "format": "%.0f"
    },
    {
        "name": "worst_perimeter",
        "label": "Worst Perimeter",
        "group": "Worst Values",
        "type": "number",
        "min": 50.0,
        "max": 252.0,
        "value": 98.0,
        "step": 1.0,
        "format": "%.0f"
    },
    {
        "name": "worst_area",
        "label": "Worst Area",
        "group": "Worst Values",
        "type": "number",
        "min": 180.0,
        "max": 4260.0,
        "value": 690.0,
        "step": 10.0,
        "format": "%.0f"
    },
    {
        "name": "worst_smoothness",
        "label": "Worst Smoothness",
        "group": "Worst Values",
        "type": "number",
        "min": 0.07,
        "max": 0.23,
        "value": 0.13,
        "step": 0.01,
        "format": "%.2f"
    },
    {
        "name": "worst_compactness",
        "label": "Worst Compactness",
        "group": "Worst Values",
        "type": "number",
        "min": 0.02,
        "max": 1.06,
        "value": 0.21,
        "step": 0.01,
        "format": "%.2f"
    },
    {
        "name": "worst_concavity",
        "label": "Worst Concavity",
        "group": "Worst Values",
        "type": "number",
        "min": 0.0,
        "max": 1.26,
        "value": 0.23,
        "step": 0.01,
        "format": "%.2f"
    },
    {
        "name": "worst_concave_points",
        "label": "Worst Concave Points",
        "group": "Worst Values",
        "type": "number",
        "min": 0.0,
        "max": 0.291,
        "value": 0.1,
        "step": 0.001,
        "format": "%.3f"
    },
    {
        "name": "worst_symmetry",
        "label": "Worst Symmetry",
        "group": "Worst Values",
        "type": "number",
        "min": 0.15,
        "max": 0.67,
        "value": 0.28,
        "step": 0.01,
        "format": "%.2f"
    },
    {
        "name": "worst_fractal_dimension",
        "label": "Worst Fractal Dimension",
        "group": "Worst Values",
        "type": "number",
        "min": 0.055,
        "max": 0.208,
        "value": 0.08,
        "step": 0.001,
        "format": "%.3f"
    }
]

st.markdown(
    """
<style>
    :root {
        --primary-color: #e84393;
        --secondary-color: #fd79a8;
    }
    .main .block-container { padding-top: 1rem; }
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(135deg, #e84393 0%, #fd79a8 100%);
        color: white;
        text-align: center;
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1);
    }
    .sub-header {
        font-size: 1.6rem;
        color: var(--primary-color);
        border-bottom: 2px solid var(--secondary-color);
        padding-bottom: 0.4rem;
        margin: 1rem 0;
    }
    .explanation-box {
        background: linear-gradient(135deg, #f5f7fa 0%, #e4e8f0 100%);
        padding: 1.2rem;
        border-radius: 10px;
        margin-bottom: 1.2rem;
        border-left: 5px solid var(--primary-color);
        color: #2d3436;
    }
    .prediction-result {
        font-size: 1.5rem;
        font-weight: bold;
        padding: 1.2rem;
        border-radius: 10px;
        margin-top: 1rem;
        text-align: center;
        color: #2d3436;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .bad-result { background: linear-gradient(135deg, #ff9a9e 0%, #fad0c4 100%); }
    .good-result { background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%); }
    .value-result { background: linear-gradient(135deg, #a1c4fd 0%, #c2e9fb 100%); }
    .stButton button {
        background: linear-gradient(135deg, #e84393 0%, #fd79a8 100%);
        color: white;
        font-weight: bold;
        border: none;
        padding: 0.6rem 2rem;
        border-radius: 2rem;
        transition: all 0.3s ease;
    }
    .stButton button:hover { transform: translateY(-2px); color: white; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_metrics():
    with open(METRICS_PATH) as f:
        return json.load(f)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


def render_input(feature):
    if feature["type"] == "number":
        return st.number_input(
            feature["label"],
            min_value=feature["min"],
            max_value=feature["max"],
            value=feature["value"],
            step=feature["step"],
            format=feature.get("format"),
            key=feature["name"],
        )
    options = feature["options"]
    if isinstance(options, dict):
        choice = st.selectbox(feature["label"], list(options), key=feature["name"])
        return options[choice]
    return st.selectbox(feature["label"], options, index=feature.get("index", 0), key=feature["name"])


def render_form():
    values = {}
    groups = list(dict.fromkeys(f.get("group") for f in FEATURES))
    containers = st.tabs(groups) if groups != [None] else [st.container()]
    for group, container in zip(groups, containers):
        with container:
            cols = st.columns(3)
            group_features = [f for f in FEATURES if f.get("group") == group]
            for i, feature in enumerate(group_features):
                with cols[i % 3]:
                    values[feature["name"]] = render_input(feature)
    return pd.DataFrame([values])[[f["name"] for f in FEATURES]]


def show_prediction(model, input_df):
    probability = float(model.predict_proba(input_df)[0][1])
    positive = probability >= 0.5
    css = "good-result" if positive == POSITIVE_IS_GOOD else "bad-result"
    message = POSITIVE_TEXT if positive else NEGATIVE_TEXT
    st.markdown(f'<div class="prediction-result {css}">{message}</div>', unsafe_allow_html=True)
    st.write("")
    st.metric(PROBA_LABEL, f"{probability:.1%}")
    st.progress(probability)


def prediction_page():
    st.markdown('<div class="main-header">🎗️ Breast Cancer Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="explanation-box">Classify a breast tumor as benign or malignant from digitized fine needle aspirate (FNA) measurements. Fill in the details below and click '
        "<b>Predict</b>.</div>",
        unsafe_allow_html=True,
    )
    model = load_model()
    input_df = render_form()
    if st.button("Predict"):
        show_prediction(model, input_df)
        with st.expander("Input summary"):
            st.dataframe(input_df.T.rename(columns={0: "value"}), use_container_width=True)


def insights_page():
    st.markdown('<div class="main-header">📊 Data & Model Insights</div>', unsafe_allow_html=True)
    df = load_dataset()
    info = load_metrics()

    st.markdown('<div class="sub-header">Model Performance</div>', unsafe_allow_html=True)
    cols = st.columns(len(info["metrics"]))
    for col, (name, value) in zip(cols, info["metrics"].items()):
        col.metric(name, f"{value:,.4f}" if abs(value) < 10 else f"{value:,.0f}")
    st.caption(f"Evaluated on a held-out test set of {info['test_size']} rows ({info['train_size']} used for training).")

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="sub-header">Feature Importance</div>', unsafe_allow_html=True)
        importance = pd.Series(info["feature_importance"]).sort_values().tail(15)
        fig, ax = plt.subplots(figsize=(6, max(3, 0.35 * len(importance))))
        importance.plot.barh(ax=ax, color="#e84393")
        ax.set_xlabel("Permutation importance")
        st.pyplot(fig)
    with right:
        st.markdown('<div class="sub-header">Target Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        if TASK == "classification":
            sns.countplot(x=df[TARGET].astype(str), ax=ax, color="#fd79a8")
        else:
            sns.histplot(df[TARGET], bins=40, kde=True, ax=ax, color="#fd79a8")
        ax.set_xlabel(TARGET)
        st.pyplot(fig)

    st.markdown('<div class="sub-header">Correlation Heatmap</div>', unsafe_allow_html=True)
    numeric = df.select_dtypes("number")
    fig, ax = plt.subplots(figsize=(min(16, 1 + 0.6 * numeric.shape[1]), min(12, 1 + 0.45 * numeric.shape[1])))
    sns.heatmap(numeric.corr(), cmap="coolwarm", center=0, annot=numeric.shape[1] <= 12, fmt=".2f", ax=ax)
    st.pyplot(fig)

    st.markdown('<div class="sub-header">Dataset Preview</div>', unsafe_allow_html=True)
    st.write(f"{df.shape[0]:,} rows × {df.shape[1]} columns")
    st.dataframe(df.head(100), use_container_width=True)
    with st.expander("Summary statistics"):
        st.dataframe(df.describe(include="all").T, use_container_width=True)


def about_page():
    st.markdown('<div class="main-header">ℹ️ About</div>', unsafe_allow_html=True)
    st.markdown(
        """
### 🎗️ Breast Cancer Prediction

Classify a breast tumor as benign or malignant from digitized fine needle aspirate (FNA) measurements.

**Dataset:** [Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) — 569 records.

**Model:** Random Forest Classifier inside a scikit-learn `Pipeline` (median/most-frequent imputation, scaling and one-hot encoding).

**Pages:**
- **Prediction** — enter values and get an instant prediction
- **Insights** — model metrics, feature importance, charts and the dataset

⚠️ *This app is for educational purposes only and is not medical advice.*
"""
    )


with st.sidebar:
    selected = option_menu(
        "Breast Cancer Prediction",
        ["Prediction", "Insights", "About"],
        icons=["heart-pulse", "bar-chart-line", "info-circle"],
        menu_icon="cpu",
        default_index=0,
    )

if selected == "Prediction":
    prediction_page()
elif selected == "Insights":
    insights_page()
else:
    about_page()
