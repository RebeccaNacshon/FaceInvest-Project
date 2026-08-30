"""Test version of FaceInvest app - simplified for debugging"""

import streamlit as st
from pathlib import Path
import os

st.set_page_config(page_title="FaceInvest", page_icon="🚀", layout="wide")

st.title("🚀 FaceInvest - Kickstarter Success Predictor")
st.write("Testing if the app loads correctly...")

# Test basic functionality
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Test AUC", "0.846")
with col2:
    st.metric("Projects", "1,684")
with col3:
    st.metric("Status", "✅ Ready")

st.divider()

st.subheader("📋 Test Form")
with st.form("test_form"):
    goal = st.number_input("Funding Goal (USD)", min_value=100, value=10000)
    days = st.number_input("Campaign Days", min_value=1, value=30)
    
    submitted = st.form_submit_button("Test Prediction")
    
    if submitted:
        st.success(f"✅ Form works! Goal: ${goal:,}, Days: {days}")

st.divider()

# Test sidebar
st.sidebar.title("📊 FaceInvest")
page = st.sidebar.radio("Navigate", ["Home", "About", "History"])

if page == "Home":
    st.info("You selected: Home")
elif page == "About":
    st.info("You selected: About")
elif page == "History":
    st.info("You selected: History")
