"""Task 1 demonstration interface for FaceInvest's tabular-only MLP."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

from train_model import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TabularMLP

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"


@st.cache_resource
def load_tabular_model():
    """Load the exact Task 1 model and preprocessing artifacts."""
    with open(MODELS_DIR / "metadata.pkl", "rb") as file:
        metadata = pickle.load(file)
    with open(MODELS_DIR / "preprocessor.pkl", "rb") as file:
        preprocessor = pickle.load(file)
    model = TabularMLP(metadata["input_size"])
    model.load_state_dict(torch.load(MODELS_DIR / "best_tabular_mlp.pth", weights_only=True))
    model.eval()
    return model, preprocessor, metadata


def predict(features):
    """Make one prediction using only the Task 1 tabular feature columns."""
    model, preprocessor, metadata = load_tabular_model()
    columns = metadata["numeric_features"] + metadata["categorical_features"]
    transformed = preprocessor.transform(pd.DataFrame([features], columns=columns)).astype(np.float32)
    with torch.no_grad():
        logit = model(torch.from_numpy(transformed))
    return float(torch.sigmoid(logit).item())


st.set_page_config(page_title="FaceInvest Task 1", layout="wide")
st.title("FaceInvest: Tabular MLP Prediction")
st.caption("Assignment Task 1 demo: numeric and categorical features only. This interface does not analyze text or face images.")

try:
    _, _, metadata = load_tabular_model()
except (FileNotFoundError, OSError, pickle.UnpicklingError, RuntimeError) as error:
    st.error(f"Task 1 artifacts could not be loaded: {error}")
    st.stop()

with st.form("task_1_prediction"):
    st.subheader("Campaign Inputs")
    left, middle, right = st.columns(3)
    with left:
        goal = st.number_input("Funding goal (USD)", min_value=1.0, value=10000.0, step=500.0)
        campaign_days = st.number_input("Campaign duration (days)", min_value=1.0, max_value=90.0, value=30.0)
        prep_days = st.number_input("Preparation duration (days)", min_value=0.0, max_value=2000.0, value=30.0)
    with middle:
        blurb_length = st.number_input("Blurb length (characters)", min_value=0.0, value=110.0)
        name_length = st.number_input("Project-name length (characters)", min_value=0.0, value=35.0)
        blurb_word_count = st.number_input("Blurb word count", min_value=0.0, value=18.0)
    with right:
        image_pixels = st.number_input("Detected face-crop area (pixels)", min_value=0.0, value=4500.0)
        is_man = st.selectbox("Inferred gender in supplied dataset", [0.0, 1.0], format_func=lambda value: "Woman (0)" if value == 0 else "Man (1)")
        country = st.selectbox("Country", ["US", "GB"])
        category = st.selectbox("Technology subcategory", ["Apps", "Camera Equipment", "DIY Electronics", "Hardware", "Robots", "Software", "Sound", "Space Exploration", "Wearables", "Web"])
    submitted = st.form_submit_button("Predict success probability", use_container_width=True)

if submitted:
    features = {
        "log_usd_goal": float(np.log1p(goal)),
        "campaign_duration_days": float(campaign_days),
        "prep_duration_days": float(prep_days),
        "blurb_length": float(blurb_length),
        "name_length": float(name_length),
        "blurb_word_count": float(blurb_word_count),
        "image_pixels": float(image_pixels),
        "is_man": float(is_man),
        "country": country,
        "category_name": category,
    }
    probability = predict(features)
    st.metric("Estimated success probability", f"{probability:.1%}")
    st.progress(probability)
    st.caption("This is a statistical estimate from Task 1's historical-data model, not a funding recommendation or a judgement about a person.")

with st.expander("What this demo uses"):
    st.write("The model is a PyTorch MLP trained on the Task 1 numeric and categorical columns. It uses no raw project text and no raw face image. Task 2 and Task 3 are evaluated separately to measure those modalities fairly.")
    st.write(f"Saved Task 1 validation AUC: {metadata['best_val_auc']:.3f}; final test AUC: {metadata['test_auc']:.3f}.")
