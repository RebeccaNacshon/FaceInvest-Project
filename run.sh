#!/bin/bash
# FaceInvest Quick Start Guide

echo "🚀 FaceInvest - Kickstarter Success Predictor"
echo "=============================================="
echo ""

# Check if conda is installed
if ! command -v conda &> /dev/null; then
    echo "❌ Conda not found. Please install Miniconda first."
    echo "   Visit: https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

echo "✓ Conda found"
echo ""

# Navigate to project directory
PROJECT_DIR="/Users/rebeccanacshonov/anaconda_projects/AI10/AI/faceinvest"
cd "$PROJECT_DIR" || exit 1
echo "✓ Changed to: $PROJECT_DIR"
echo ""

# Create/activate conda environment
echo "Setting up conda environment..."
if conda env list | grep -q "^AI10"; then
    echo "✓ AI10 environment exists, updating..."
    conda env update -n AI10 -f environment.yml --prune -q
else
    echo "✓ Creating AI10 environment..."
    conda env create -f environment.yml -q
fi

echo ""
echo "✓ Environment ready!"
echo ""

# Train model if not already done
if [ ! -f "models/best_tabular_mlp.pth" ]; then
    echo "🔄 Training model (this takes ~2-3 minutes)..."
    conda run -n AI10 python train_model.py
    echo "✓ Model trained and saved!"
    echo ""
fi

# Launch app
echo "🚀 Launching Streamlit app..."
echo "   App will open at: http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

conda run -n AI10 streamlit run app.py
