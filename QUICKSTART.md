# 🚀 FaceInvest Quick Start Guide

Get up and running with FaceInvest in just a few minutes!

## Prerequisites

- **Python 3.8+** (comes with Miniconda/Anaconda)
- **Miniconda or Anaconda** installed ([download here](https://docs.conda.io/en/latest/miniconda.html))
- **~2 GB disk space** for the environment

## Option 1: Automated Setup (Recommended)

### macOS / Linux

```bash
# 1. Navigate to the project directory
cd /Users/rebeccanacshonov/anaconda_projects/AI10/AI/faceinvest

# 2. Make the script executable
chmod +x run.sh

# 3. Run the automated setup
./run.sh
```

The script will:
- ✅ Set up the conda environment
- ✅ Train the model (if not already trained)
- ✅ Launch the Streamlit app

### Windows

```bash
# 1. Open Command Prompt or PowerShell
# 2. Navigate to the project directory
cd C:\path\to\faceinvest

# 3. Run the commands manually (see Option 2 below)
```

---

## Option 2: Manual Setup (Step-by-Step)

### Step 1: Set Up Conda Environment

```bash
# Navigate to project directory
cd /Users/rebeccanacshonov/anaconda_projects/AI10/AI/faceinvest

# Create environment from file
conda env create -f environment.yml

# Activate environment
conda activate AI10
```

**If you already have AI10 environment**, update it:
```bash
conda env update -n AI10 -f environment.yml --prune
conda activate AI10
```

### Step 2: Train the Model (First Time Only)

```bash
conda activate AI10
python train_model.py
```

Expected output:
```
Loading data...
Train=1684, Validation=361, Test=361
...
Training Complete!
============================================================
Validation AUC: 0.782
Test AUC:       0.846
============================================================
```

✅ This creates three files in the `models/` directory:
- `best_tabular_mlp.pth` (neural network weights)
- `preprocessor.pkl` (feature preprocessing)
- `metadata.pkl` (model metrics)

### Step 3: Launch the App

```bash
conda activate AI10
streamlit run app.py
```

The app will automatically open at: **http://localhost:8501**

If it doesn't open automatically, paste that URL in your browser.

---

## Using the App

### 🎯 Predict Tab
1. Fill in your project details:
   - Title and description
   - Funding goal (USD)
   - Campaign duration (days)
   - Creator information
   - Country and category
2. Click **"Predict Success Probability"**
3. Get instant prediction with detailed explanation

### 📚 About Model
Learn the complete machine learning theory:
- Model architecture and design
- Mathematical equations
- Features and their meanings
- Why this approach works

### 📈 Model Performance
View detailed metrics:
- Validation and test AUC
- Hyperparameters
- Performance comparison
- ROC-AUC explanation

### 💾 Predictions History
Access all your previous predictions:
- View with timestamps
- See exact features used
- Download as CSV

---

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'streamlit'"

**Solution**: Make sure conda environment is activated
```bash
conda activate AI10
python -m pip install streamlit
```

### Issue: "FileNotFoundError: models/best_tabular_mlp.pth"

**Solution**: The model hasn't been trained yet
```bash
python train_model.py
```

### Issue: "Streamlit app won't start"

**Solution**: Clear Streamlit cache
```bash
streamlit cache clear
streamlit run app.py
```

### Issue: "permission denied: ./run.sh"

**Solution**: Make script executable
```bash
chmod +x run.sh
./run.sh
```

---

## Expected Performance

When you run the app, you should see:

✅ **Model loads in <5 seconds**
✅ **Predictions appear instantly**
✅ **App runs smoothly with no errors**
✅ **Predictions saved automatically**

Test prediction example:
- Input: $10,000 goal, 30 days, Technology, US
- Output: ~94% success probability

---

## Project Structure

```
faceinvest/
├── app.py                    # Main Streamlit app
├── train_model.py            # Training script
├── run.sh                     # Automated launcher
├── environment.yml           # Dependencies
├── README.md                 # Full documentation
├── QUICKSTART.md            # This file
│
├── models/                   # (Created after first training)
│   ├── best_tabular_mlp.pth
│   ├── preprocessor.pkl
│   └── metadata.pkl
│
├── data/raw/AI Eng/          # Original dataset
│   ├── projects_technology.csv
│   └── faces/
│
└── outputs/                  # (Created when you make predictions)
    └── predictions.json
```

---

## Next Steps

1. **Make your first prediction** 🎯
2. **Explore the "About Model" tab** to understand the ML theory 📚
3. **Check Model Performance** to see detailed metrics 📈
4. **Review Prediction History** to track your predictions 💾
5. **Read the full README.md** for deep dives 📖

---

## Requirements

- Python 3.8+
- 2 GB RAM (minimum)
- 500 MB disk space (for models and cache)
- Internet connection (first time setup only)

---

## Support

### Check the Full README
```bash
cat README.md
```

### Run model training manually
```bash
python train_model.py --help
```

### Verify installation
```bash
python -c "import torch, pandas, streamlit; print('✓ All packages installed')"
```

---

## Performance Benchmarks

On a typical laptop:
- **Model training**: 1-3 minutes (CPU/GPU)
- **App startup**: 5-10 seconds
- **Single prediction**: <1 second
- **Historical predictions**: <1 second

---

Happy predicting! 🚀
