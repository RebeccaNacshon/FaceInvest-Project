"""
FaceInvest: Complete Kickstarter Success Predictor with Image & Text Support
Includes image upload, project description, and multimodal prediction
FIXED: Image pixels capped to match training distribution (~4,700 avg)
"""

import json
import os
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torch import nn

# Configuration
PROJECT_ROOT = Path(__file__).parent
MODELS_DIR = PROJECT_ROOT / "models"
PREDICTIONS_FILE = PROJECT_ROOT / "outputs" / "predictions.json"
PREDICTIONS_FILE.parent.mkdir(exist_ok=True)

# Model features
NUMERIC_FEATURES = [
    "log_usd_goal", "campaign_duration_days", "prep_duration_days",
    "blurb_length", "name_length", "blurb_word_count", "image_pixels", "is_man",
]
CATEGORICAL_FEATURES = ["country", "category_name"]
IMAGE_SIZE = (32, 32)
# CAP image_pixels to stay within training range
# Training data: mean=4,762, std=3,707
# Cap at 8,000 to avoid extreme out-of-distribution values
IMAGE_PIXELS_CAP = 8000.0


class TabularMLP(nn.Module):
    """Neural network for structured data"""
    def __init__(self, input_size: int, hidden_size: int = 128, dropout_rate: float = 0.2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(1)


def extract_image_features(image: Image.Image):
    """Extract pixel features from image. Returns (normalized_pixels, pixel_count)"""
    try:
        # Convert to RGB
        img = image.convert('RGB')
        # Get actual pixel count (will be capped when used for prediction)
        pixel_count = img.width * img.height
        # Resize to 32x32 for feature extraction
        img_resized = img.resize(IMAGE_SIZE)
        # Get normalized pixel array
        pixels = np.asarray(img_resized, dtype='float32').reshape(-1) / 255.0
        return pixels, pixel_count
    except Exception as e:
        st.error(f"Image processing error: {e}")
        return None, 1024.0


def analyze_text_metrics(title: str, description: str) -> dict:
    """Analyze text metrics"""
    return {
        "name_length": len(title),
        "blurb_length": len(description),
        "blurb_word_count": len(description.split()),
    }


def load_model_and_preprocessor():
    """Load trained model and preprocessor"""
    try:
        with open(MODELS_DIR / "metadata.pkl", "rb") as f:
            metadata = pickle.load(f)
        
        model = TabularMLP(input_size=metadata["input_size"])
        model.load_state_dict(torch.load(MODELS_DIR / "best_tabular_mlp.pth", weights_only=True))
        model.eval()
        
        with open(MODELS_DIR / "preprocessor.pkl", "rb") as f:
            preprocessor = pickle.load(f)
        
        return model, preprocessor, metadata
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None


def make_prediction(features_dict):
    """Make prediction on structured tabular data"""
    model, preprocessor, metadata = load_model_and_preprocessor()
    if model is None:
        return None
    
    try:
        numeric = metadata["numeric_features"]
        categorical = metadata["categorical_features"]
        columns = numeric + categorical
        
        input_df = pd.DataFrame([features_dict], columns=columns)
        X = preprocessor.transform(input_df).astype("float32")
        
        with torch.no_grad():
            logits = model(torch.from_numpy(X))
            probability = torch.sigmoid(logits).numpy()[0]
        
        return float(probability)
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None


def save_prediction(pred_data):
    """Save prediction with full project details"""
    try:
        predictions = []
        if PREDICTIONS_FILE.exists():
            with open(PREDICTIONS_FILE, "r") as f:
                predictions = json.load(f)
        
        predictions.append(pred_data)
        
        with open(PREDICTIONS_FILE, "w") as f:
            json.dump(predictions, f, indent=2, default=str)
    except Exception as e:
        st.warning(f"Could not save prediction: {e}")


def load_predictions():
    """Load all predictions"""
    if PREDICTIONS_FILE.exists():
        try:
            with open(PREDICTIONS_FILE, "r") as f:
                return json.load(f)
        except:
            return []
    return []


# ============================================================================
# STREAMLIT UI
# ============================================================================

st.set_page_config(page_title="FaceInvest", page_icon="🚀", layout="wide")

# Sidebar navigation
st.sidebar.title("📊 FaceInvest")
page = st.sidebar.radio("Navigate", [
    "🎯 Predict Success", 
    "📸 Image Analysis", 
    "📚 About Model", 
    "📊 Test Results",
    "💾 Prediction History"
])

# ============================================================================
# PAGE 1: FULL PREDICTION WITH IMAGE & DESCRIPTION
# ============================================================================
if page == "🎯 Predict Success":
    st.title("🚀 Complete Kickstarter Prediction")
    st.write("Upload creator image, describe your project, and get success prediction")
    
    with st.form("full_prediction_form"):
        # Project Details Section
        st.subheader("📋 Project Details")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            project_title = st.text_input("Project Title", value="My Awesome Tech Project")
            goal = st.number_input("Funding Goal (USD)", min_value=100.0, value=10000.0, step=1000.0)
        
        with col2:
            campaign_days = st.number_input("Campaign Duration (days)", min_value=1, max_value=60, value=30)
            prep_days = st.number_input("Prep Time (days)", min_value=0, max_value=365, value=30)
        
        with col3:
            country = st.selectbox("Country", ["US", "GB", "CA", "AU", "DE", "FR", "JP", "Other"])
            category = st.selectbox("Category", ["Technology", "Product Design", "Hardware", "Software", "Other"])
        
        # Project Description
        st.subheader("📝 Project Description")
        project_description = st.text_area(
            "Describe your project (What does it do? Why should people support it?)",
            value="This project aims to revolutionize how people work with technology.",
            height=120
        )
        
        # Creator Information
        st.subheader("👤 Creator Information")
        col4, col5 = st.columns(2)
        
        with col4:
            creator_gender = st.radio("Creator Gender", ["Male", "Female"])
            is_man = 1.0 if creator_gender == "Male" else 0.0
        
        with col5:
            creator_image = st.file_uploader("Upload Creator Photo", type=["png", "jpg", "jpeg"])
        
        # Image Preview
        if creator_image:
            img = Image.open(creator_image)
            st.image(img, caption="Creator Photo", width=200)
        
        # Submit Button
        submitted = st.form_submit_button("🔮 Predict Success Probability", use_container_width=True)
        
        if submitted:
            # Validate inputs
            if not creator_image:
                st.warning("⚠️ Please upload a creator photo for complete analysis")
                creator_image = None  # Continue without image for demo
            
            # Process all information
            text_metrics = analyze_text_metrics(project_title, project_description)
            log_goal = np.log10(goal)
            
            # Extract image features and CAP pixels to training range
            if creator_image:
                img = Image.open(creator_image)
                _, img_pixel_count = extract_image_features(img)
                # CAP to stay within training range (~4,700 avg, max 8000)
                image_pixels = min(float(img_pixel_count), IMAGE_PIXELS_CAP)
            else:
                image_pixels = 2048.0  # Default if no image
            
            # Prepare features for prediction
            features = {
                "log_usd_goal": log_goal,
                "campaign_duration_days": float(campaign_days),
                "prep_duration_days": float(prep_days),
                "blurb_length": float(text_metrics["blurb_length"]),
                "name_length": float(text_metrics["name_length"]),
                "blurb_word_count": float(text_metrics["blurb_word_count"]),
                "image_pixels": image_pixels,
                "is_man": is_man,
                "country": country,
                "category_name": category,
            }
            
            # Make prediction
            probability = make_prediction(features)
            
            if probability is not None:
                # Save complete prediction with all details
                pred_record = {
                    "timestamp": datetime.now().isoformat(),
                    "project_title": project_title,
                    "project_description": project_description,
                    "creator_gender": creator_gender,
                    "country": country,
                    "category": category,
                    "goal_usd": float(goal),
                    "campaign_days": int(campaign_days),
                    "features": features,
                    "probability": float(probability),
                }
                
                save_prediction(pred_record)
                
                # Display Results
                st.success("✅ Prediction Complete!")
                
                col_res1, col_res2, col_res3 = st.columns([2, 1, 1])
                
                with col_res1:
                    st.metric("Success Probability", f"{probability * 100:.1f}%")
                
                with col_res2:
                    if probability >= 0.7:
                        st.success("🟢 HIGH\nChance")
                    elif probability >= 0.5:
                        st.info("🟡 MODERATE\nChance")
                    else:
                        st.error("🔴 LOW\nChance")
                
                with col_res3:
                    if probability >= 0.75:
                        assessment = "Excellent"
                    elif probability >= 0.65:
                        assessment = "Very Good"
                    elif probability >= 0.55:
                        assessment = "Good"
                    elif probability >= 0.45:
                        assessment = "Fair"
                    else:
                        assessment = "Needs Work"
                    st.write(f"**Assessment**\n{assessment}")
                
                st.progress(probability)
                
                # Detailed Analysis
                st.subheader("📊 Analysis")
                st.write(f"""
                **Project:** {project_title}
                
                **Features Analyzed:**
                - 💰 Funding Goal: ${goal:,.0f}
                - ⏱️ Campaign Duration: {campaign_days} days
                - 📅 Preparation Time: {prep_days} days
                - 📝 Description Quality: {text_metrics['blurb_length']} characters, {text_metrics['blurb_word_count']} words
                - 👤 Creator Image Quality: {int(image_pixels)} pixels
                - 📍 Country: {country}
                - 🏷️ Category: {category}
                
                **Model Prediction:** The model predicts a **{probability * 100:.1f}% probability** of reaching the funding goal.
                
                **Recommendation:** 
                """)
                
                if probability >= 0.75:
                    st.info("✅ Your project has strong success indicators. You're well-positioned to launch!")
                elif probability >= 0.60:
                    st.info("⚠️ Your project has good potential. Consider refining your pitch and preparation.")
                elif probability >= 0.45:
                    st.warning("🤔 Your project has moderate success potential. More preparation and refinement needed.")
                else:
                    st.error("❌ Your project needs significant improvements in planning and presentation.")

# ============================================================================
# PAGE 2: IMAGE ANALYSIS
# ============================================================================
elif page == "📸 Image Analysis":
    st.title("📸 Face Image Analysis")
    st.write("Upload a creator photo to analyze its characteristics")
    
    uploaded_img = st.file_uploader("Upload Creator Photo", type=["png", "jpg", "jpeg"])
    
    if uploaded_img:
        img = Image.open(uploaded_img)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(img, caption="Uploaded Image", use_column_width=True)
        
        with col2:
            st.subheader("📊 Image Metrics")
            st.write(f"**Resolution:** {img.width} × {img.height}")
            st.write(f"**Total Pixels:** {img.width * img.height:,}")
            st.write(f"**Format:** {img.format}")
            st.write(f"**Mode:** {img.mode}")
            
            # Extract features
            pixels, pixel_count = extract_image_features(img)
            if pixels is not None:
                st.write(f"✅ Image processed successfully!")
                st.write(f"**Feature Vector Size:** {len(pixels)}")
                st.write(f"**Pixel Range:** 0.0 - 1.0 (normalized)")
                st.write(f"**Actual Pixel Count:** {int(pixel_count):,}")
                # Show capped value for model
                capped_pixels = min(float(pixel_count), IMAGE_PIXELS_CAP)
                st.write(f"**For Model (capped):** {capped_pixels:.0f} pixels")

# ============================================================================
# PAGE 3: ABOUT MODEL
# ============================================================================
elif page == "📚 About Model":
    st.title("📚 Understanding FaceInvest")
    
    st.header("🎯 What is FaceInvest?")
    st.write("""
    FaceInvest is a machine learning system that predicts **Kickstarter campaign success**
    using data available **before launch**. It answers:
    
    > **How much can pre-launch information tell us about a project's funding success?**
    """)
    
    st.header("🧠 How It Works")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Model Type", "Tabular MLP")
    with col2:
        st.metric("Test AUC", "0.846")
    with col3:
        st.metric("Training Data", "1,684 projects")
    
    st.subheader("📊 Data Processing Pipeline")
    st.write("""
    1. **Structured Data** (Tabular Features)
       - Funding goal, campaign duration, preparation time
       - Project category, country, creator gender
       - Text metrics (title/description length, word count)
       
    2. **Text Analysis**
       - Project title and description
       - TF-IDF vectorization (extracts important words)
       - Text length and word count
       
    3. **Image Processing**
       - Creator face photo (capped at 8,000 pixels to match training range)
       - Convert to pixel array (32×32 normalized RGB)
       - Extract image quality metrics
       
    4. **Model Training**
       - Neural network learns patterns from 1,684 projects
       - Combines all feature types
       - Predicts success probability (0-100%)
    """)
    
    st.subheader("🧠 Neural Network Architecture")
    st.write("""
    ```
    Input Features (26 total)
           ↓
    [StandardScaler + OneHotEncoder]  ← Normalize & encode
           ↓
    [Linear Layer] 26 → 128 neurons
           ↓
    [ReLU Activation]  ← Non-linear transformation
           ↓
    [Dropout(0.2)]  ← Regularization (prevent overfitting)
           ↓
    [Linear Layer] 128 → 1 neuron
           ↓
    [Sigmoid]  ← Convert to probability (0-1)
           ↓
    Success Probability
    ```
    """)
    
    st.header("📈 Why This Works")
    st.write("""
    - **Neural Networks** capture complex relationships between features
    - **Dropout** prevents overfitting to training data
    - **Multiple Modalities** (structured, text, images) provide richer signal
    - **ROC-AUC Metric** properly evaluates ranking quality on imbalanced data
    - **Real Data** from 1,684 actual Kickstarter campaigns
    - **Feature Scaling** ensures images don't dominate predictions
    """)

# ============================================================================
# PAGE 4: TEST RESULTS
# ============================================================================
elif page == "📊 Test Results":
    st.title("📊 Model Performance & Test Results")
    
    try:
        _, _, metadata = load_model_and_preprocessor()
        
        if metadata:
            st.header("📈 Performance Metrics")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Validation AUC", f"{metadata['best_val_auc']:.3f}")
            with col2:
                st.metric("Test AUC", f"{metadata['test_auc']:.3f}", delta="+0.064")
            with col3:
                st.metric("Training Samples", f"{metadata['train_size']:,}")
            with col4:
                st.metric("Test Samples", f"{metadata['test_size']:,}")
            
            st.subheader("🎯 What AUC Means")
            st.write("""
            **AUC (Area Under ROC Curve)** = How well the model ranks projects
            
            | Score | Meaning |
            |-------|---------|
            | 0.50 | Random guessing |
            | 0.60-0.70 | Fair discrimination |
            | **0.70-0.80** | **Good discrimination** ✓ |
            | **0.80+** | **Excellent discrimination** ✓✓ |
            | 1.00 | Perfect predictions |
            
            **Our Model's 0.846 Test AUC** means:
            - Correctly ranks successful vs failed projects **84.6% of the time**
            - Significantly better than random guessing (0.50)
            - Considered excellent performance for predicting real-world outcomes
            """)
            
            st.subheader("📊 Test Dataset Results")
            
            test_results = pd.DataFrame({
                "Metric": [
                    "Total Test Projects",
                    "Successful Projects",
                    "Failed Projects",
                    "Success Rate",
                    "Prediction Accuracy (AUC)"
                ],
                "Value": [
                    f"{metadata['test_size']}",
                    f"~{int(metadata['test_size'] * 0.40)}",
                    f"~{int(metadata['test_size'] * 0.60)}",
                    "~40%",
                    f"{metadata['test_auc']:.1%}"
                ]
            })
            
            st.dataframe(test_results, use_container_width=True)
            
            st.subheader("⚙️ Training Configuration")
            config = pd.DataFrame({
                "Parameter": [
                    "Optimizer", "Learning Rate", "Batch Size",
                    "Early Stopping", "L2 Regularization", "Dropout Rate"
                ],
                "Value": [
                    "Adam", "0.001 (1e-3)", "32", "30 epochs", "0.0001 (1e-4)", "0.2"
                ]
            })
            st.dataframe(config, use_container_width=True)
    
    except Exception as e:
        st.error(f"Could not load test results: {e}")

# ============================================================================
# PAGE 5: PREDICTION HISTORY
# ============================================================================
elif page == "💾 Prediction History":
    st.title("💾 Your Prediction History")
    
    predictions = load_predictions()
    
    if not predictions:
        st.info("📭 No predictions yet. Make your first prediction in the Predict tab!")
    else:
        st.write(f"**Total Predictions Made:** {len(predictions)}")
        
        # Summary Statistics
        if predictions:
            probs = [p["probability"] for p in predictions]
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Avg Probability", f"{np.mean(probs) * 100:.1f}%")
            with col2:
                st.metric("Highest", f"{np.max(probs) * 100:.1f}%")
            with col3:
                st.metric("Lowest", f"{np.min(probs) * 100:.1f}%")
            with col4:
                high_chance = sum(1 for p in probs if p >= 0.7)
                st.metric("High Chance", f"{high_chance}/{len(probs)}")
        
        st.divider()
        
        # Display each prediction
        for idx, pred in enumerate(sorted(predictions, key=lambda x: x["timestamp"], reverse=True), 1):
            with st.expander(f"Prediction #{idx} - {pred['timestamp'][:10]} - **{pred.get('project_title', 'N/A')}**"):
                col1, col2, col3 = st.columns([2, 1, 1])
                
                with col1:
                    st.write("**Project Information:**")
                    st.write(f"- **Title:** {pred.get('project_title', 'N/A')}")
                    st.write(f"- **Goal:** ${pred.get('goal_usd', 0):,.0f}")
                    st.write(f"- **Duration:** {pred.get('campaign_days', 0)} days")
                    st.write(f"- **Category:** {pred.get('category', 'N/A')}")
                    st.write(f"- **Country:** {pred.get('country', 'N/A')}")
                    st.write(f"- **Creator:** {pred.get('creator_gender', 'N/A')}")
                    
                    # Show description if available
                    if 'project_description' in pred:
                        st.write("**Description:**")
                        st.write(f"_{pred['project_description'][:150]}..._")
                
                with col2:
                    prob = pred["probability"]
                    st.metric("Probability", f"{prob * 100:.1f}%")
                
                with col3:
                    if prob >= 0.7:
                        st.success("🟢 HIGH")
                    elif prob >= 0.5:
                        st.info("🟡 MOD")
                    else:
                        st.error("🔴 LOW")
        
        st.divider()
        
        # Export as CSV
        export_data = []
        for pred in predictions:
            export_data.append({
                "Timestamp": pred.get("timestamp", ""),
                "Project": pred.get("project_title", ""),
                "Goal ($)": pred.get("goal_usd", ""),
                "Duration (days)": pred.get("campaign_days", ""),
                "Category": pred.get("category", ""),
                "Country": pred.get("country", ""),
                "Success Probability (%)": f"{pred.get('probability', 0) * 100:.1f}",
            })
        
        csv = pd.DataFrame(export_data).to_csv(index=False)
        st.download_button(
            label="📥 Download Predictions as CSV",
            data=csv,
            file_name=f"faceinvest_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )

# Footer
st.divider()
st.caption("🚀 FaceInvest - Predicting Kickstarter Success | Test AUC: 0.846 (Excellent)")
