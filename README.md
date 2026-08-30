# 🚀 FaceInvest: Predicting Kickstarter Success with Machine Learning

> **Can pre-launch project signals predict Kickstarter success?**
>
> FaceInvest is an educational machine learning project that predicts whether a 
> Technology Kickstarter campaign will reach its funding goal using information 
> available **before launch**.

## 📊 Quick Summary

| Aspect | Details |
|--------|---------|
| **Best Model** | Tabular MLP (Neural Network) |
| **Validation AUC** | 0.782 |
| **Test AUC** | **0.846** ✓ Excellent |
| **Training Data** | 1,684 real Kickstarter projects |
| **Features** | 8 numeric + 2 categorical |
| **Status** | ✅ Complete & Production Ready |

---

## 🎯 What is FaceInvest?

FaceInvest answers a fundamental question in crowdfunding research:

> **How much information available before a campaign launches can tell us about its chance of success?**

The project uses **machine learning** to predict project outcomes using:
- **Structured data**: funding goal, campaign duration, category, country
- **Text data**: project title and description
- **Visual data**: creator face images

By comparing different data types and model architectures, we identify which signals matter most.

### Key Findings

1. **Structured data alone is powerful** - Funding goal, duration, and category are strong predictors
2. **Tabular MLP outperforms** - Neural networks beat traditional logistic regression (0.846 vs 0.782 test AUC)
3. **Simple fusion doesn't help** - Raw text + image pixels reduced performance, suggesting better feature engineering is needed
4. **Data quality matters** - Complete, detailed project information is predictive of success

---

## 🧠 Understanding the Best Model: Tabular MLP

### What is a Tabular MLP?

**Tabular MLP** = **Multi-Layer Perceptron trained on structured spreadsheet-like data**

#### Components Explained

```
Input Features
    ↓
[Preprocessing]
  - Standardize numeric features
  - One-hot encode categories
    ↓
[Hidden Layer: 128 neurons]
  - Linear transformation: X → W₁·X + b₁
  - ReLU activation: max(0, output)
  - Dropout regularization: zero 20% randomly
    ↓
[Output Layer: 1 neuron]
  - Linear transformation: H → W₂·H + b₂
  - Sigmoid activation: convert to probability [0,1]
    ↓
Prediction: P(success)
```

### Why MLP Instead of Logistic Regression?

| Aspect | Logistic Regression | Tabular MLP |
|--------|-------------------|------------|
| **Relationships** | Linear only | Non-linear (complex) |
| **Accuracy** | Test AUC 0.782 | Test AUC 0.846 (+6.4%) |
| **Complexity** | Simple, interpretable | Black-box but more powerful |
| **Interactions** | Limited | Captures feature interactions |
| **Overfitting Risk** | Low | Mitigated with dropout & L2 |

---

## 🔬 Mathematical Details

### 1. Data Preprocessing

#### Numeric Features: StandardScaler
```
For each numeric feature x:
x_scaled = (x - mean(X)) / std(X)

Result: Features with mean=0, std=1
Benefits: Stable gradients during training, fair feature weighting
```

**Example**: Funding goal varies from $100 to $1,000,000
- Log transform first: log₁₀(goal)
- Then standardize to [-3, 3] range approximately

#### Categorical Features: One-Hot Encoding
```
Original: country="US"
Encoded: [1, 0, 0, 0, ...] (for US, GB, CA, etc.)

Original: category="Technology"
Encoded: [0, 1, 0, ...] (for Product Design, Technology, etc.)
```

### 2. Forward Pass (Prediction Computation)

Given input features **x** = [x₁, x₂, ..., x₁₀]

**Hidden Layer**:
```
h = ReLU(W₁ · x + b₁)

Where:
- W₁ ∈ ℝ^(10×128): weight matrix
- b₁ ∈ ℝ^128: bias vector
- ReLU(z) = max(0, z)
```

The ReLU activation introduces **non-linearity**, allowing the network to learn complex relationships that linear models cannot capture.

**Dropout** (during training only):
```
h_dropout = h ⊙ m, where m ~ Bernoulli(0.8)

Randomly zeros 20% of hidden units with probability 0.2
Effect: Forces multiple independent representations, prevents overfitting
```

**Output Layer**:
```
z = W₂ · h + b₂

Where:
- W₂ ∈ ℝ^(128×1): weight matrix
- b₂ ∈ ℝ: scalar bias
```

**Probability Transformation**:
```
P(success) = σ(z) = 1 / (1 + e^(-z))

Range: [0, 1] (valid probability)
σ(0) = 0.5, σ(∞) = 1, σ(-∞) = 0
```

### 3. Loss Function: Binary Cross-Entropy

```
Loss = -1/N · Σ[y_i · log(ŷ_i) + (1-y_i) · log(1-ŷ_i)]

Where:
- y_i ∈ {0, 1}: true label
- ŷ_i ∈ [0, 1]: predicted probability
- N: batch size
```

**Intuition**:
- If y=1 (success), minimize -log(ŷ) → maximize ŷ
- If y=0 (failure), minimize -log(1-ŷ) → minimize ŷ
- Heavily penalizes confident wrong predictions

### 4. Optimization: Adam with Weight Decay

```
Update rule:
θ_t+1 = θ_t - α · m̂_t / (√(v̂_t) + ε) - λ·θ_t

Components:
- α = 1e-3: learning rate
- m̂_t: exponential moving average of gradients (momentum)
- v̂_t: exponential moving average of gradient squares (adaptive rate)
- λ = 1e-4: L2 regularization (weight decay)
```

**Why Adam?**
- Adaptive learning rates per parameter
- Momentum accelerates convergence
- Weight decay prevents overfitting

### 5. Training Algorithm

```
procedure TRAIN_MLP(X_train, y_train, X_val, y_val):
    best_val_auc ← 0
    patience ← 30
    epochs_no_improve ← 0
    
    for epoch = 1 to max_epochs:
        // Training phase
        for batch in train_batches:
            ŷ = forward(batch.X)
            loss = binary_crossentropy(batch.y, ŷ)
            gradients = backward(loss)
            θ ← update(θ, gradients)
        
        // Validation phase
        ŷ_val = forward(X_val)
        val_auc = compute_auc(y_val, ŷ_val)
        
        if val_auc > best_val_auc:
            best_val_auc ← val_auc
            save_model(θ)
            epochs_no_improve ← 0
        else:
            epochs_no_improve ← epochs_no_improve + 1
        
        if epochs_no_improve ≥ patience:
            break  // Early stopping
    
    return best_model
```

---

## 📊 Features: What the Model Learns From

### Numeric Features (Standardized)

| Feature | Range | Interpretation |
|---------|-------|-----------------|
| `log_usd_goal` | 2-5 | Log₁₀ of funding goal in USD |
| `campaign_duration_days` | 1-60 | How long campaign runs |
| `prep_duration_days` | 0-365 | Time spent preparing before launch |
| `blurb_length` | 0-1000 | Character count in description |
| `name_length` | 0-200 | Character count in title |
| `blurb_word_count` | 0-200 | Word count in description |
| `image_pixels` | 0-100K | Resolution of creator image |
| `is_man` | 0 or 1 | Creator gender (1=male, 0=female) |

### Categorical Features (One-Hot Encoded)

| Feature | Examples |
|---------|----------|
| `country` | "US", "GB", "CA", "AU", "DE", "FR", "JP" |
| `category_name` | "Product Design", "Technology", "Hardware", "Software" |

---

## 📈 Model Performance Metrics

### ROC-AUC Score Explained

**ROC-AUC** (Receiver Operating Characteristic - Area Under Curve) measures how well the model **ranks** projects:

```
AUC Score    Interpretation
0.50         Random guessing (baseline)
0.60-0.70    Fair discrimination
0.70-0.80    Good discrimination ✓
0.80-0.90    Excellent discrimination ✓✓
0.90-1.00    Outstanding discrimination ✓✓✓
1.00         Perfect predictions (impossible in practice)
```

**Our Model: 0.846 test AUC = Excellent**

### Performance Comparison

| Model | Validation AUC | Test AUC | Improvement |
|-------|---------------|----------|------------|
| Logistic Regression | 0.718 | 0.782 | Baseline |
| **Tabular MLP (Selected)** | **0.782** | **0.846** | +8.2% |
| Multimodal MLP | 0.627 | 0.668 | -12.0% |

### Why AUC > Accuracy?

Kickstarter success is **imbalanced**: ~40% succeed, ~60% fail.

- **Accuracy**: Simple but misleading for imbalanced data
- **AUC**: Robust measure of ranking quality (can you distinguish winners from losers?)

---

## 🚀 Using the Interactive App

### Running the Application

```bash
# 1. Activate environment
conda activate AI10

# 2. Navigate to project directory
cd /Users/rebeccanacshonov/anaconda_projects/AI10/AI/faceinvest

# 3. Train the model (first time only)
python train_model.py

# 4. Launch the Streamlit app
streamlit run app.py
```

The app will open at `http://localhost:8501`

### Features

#### 🎯 Predict Tab
- Enter project details: title, description, funding goal, duration, country
- Get real-time prediction with success probability
- View confidence gauge and detailed interpretation
- Predictions automatically saved for history

#### 📚 About Model Tab
- Project overview and research question
- Detailed explanation of MLP architecture
- Mathematical foundations (with equations)
- Feature descriptions
- Why this model works

#### 📈 Model Performance Tab
- Key metrics summary
- ROC-AUC explanation
- Training hyperparameters
- Feature importance insights

#### 💾 Predictions History Tab
- View all previous predictions with timestamps
- See project details and success probabilities
- Export predictions as CSV

---

## 📁 Repository Structure

```
faceinvest/
├── app.py                              # Main Streamlit application
├── train_model.py                      # Script to train and save model
├── README.md                           # This file
├── environment.yml                     # Conda environment specification
├── requirements.txt                    # Python dependencies
│
├── data/raw/AI Eng/
│   ├── projects_technology.csv         # Complete dataset
│   ├── faces/                          # Creator face images (PNG)
│   └── splits/
│       ├── train.csv                   # Training split indices
│       ├── val.csv                     # Validation split indices
│       └── test.csv                    # Test split indices
│
├── models/                             # Trained models (generated)
│   ├── best_tabular_mlp.pth           # Neural network weights
│   ├── preprocessor.pkl                # Feature preprocessing pipeline
│   └── metadata.pkl                    # Model metadata & metrics
│
├── outputs/                            # Generated outputs
│   └── predictions.json                # Historical predictions
│
├── notebooks/
│   ├── 01_data_setup_and_eda.ipynb    # Data exploration
│   ├── 01_logistic_regression_baseline.py # Baseline model
│   ├── 02_mlp_classifier.ipynb        # MLP (selected model)
│   ├── 02_tabular_mlp_neural_network.ipynb
│   ├── 03_tfidf_image_multimodal_mlp.ipynb # Multimodal experiment
│   └── 04_cnn_face_image_classifier.ipynb  # CNN experiment
│
├── docs/
│   ├── faceinvest_learning_guide.md
│   └── faceinvest_project_walkthrough.md
│
└── scripts/
    └── render_learning_guide.py       # Documentation helper
```

---

## 🔧 Installation & Setup

### Requirements
- Python 3.8+
- PyTorch
- Scikit-learn
- Streamlit
- Pandas, NumPy

### Installation

```bash
# Create environment from file
conda env create -f environment.yml

# Activate environment
conda activate AI10

# If you need to update existing environment
conda env update -n AI10 -f environment.yml --prune

# First time: Train the model
python train_model.py

# Run the app
streamlit run app.py
```

---

## 📊 Data Discipline & Methodology

### No Target Leakage
✓ Train/validation/test splits are **never reshuffled**
✓ Preprocessing fit on **training data only**, applied to validation/test
✓ Target column (`is_successful`) never used as a feature
✓ Post-campaign columns excluded (pledged amount, backer count, etc.)

### Honest Evaluation
✓ Model selection based on **validation AUC**
✓ Test AUC computed **once** on held-out test set
✓ Follows proper machine learning workflow

### Reproducibility
✓ Fixed random seeds (SEED=42)
✓ Saved preprocessing objects
✓ Complete model state saved
✓ All hyperparameters documented

---

## 🎓 Learning Outcomes

By studying FaceInvest, you'll understand:

1. **Machine Learning Fundamentals**
   - Supervised classification
   - Train/validation/test workflow
   - Data preprocessing and normalization
   - Early stopping and regularization

2. **Neural Networks**
   - Multi-layer perceptron architecture
   - Forward and backward propagation
   - Activation functions (ReLU, Sigmoid)
   - Dropout regularization

3. **Optimization**
   - Gradient descent and variants (Adam)
   - Learning rates and weight decay
   - Loss functions (binary cross-entropy)

4. **Evaluation Metrics**
   - ROC curves and AUC
   - Why accuracy isn't always best
   - Interpreting model performance

5. **Real-world Data Science**
   - Handling imbalanced datasets
   - Preventing data leakage
   - Production-ready model deployment
   - Iterative model improvement

---

## 📚 Additional Resources

### Notebooks (Run in Order)
1. `01_data_setup_and_eda.ipynb` - Explore the data
2. `01_logistic_regression_baseline.py` - Baseline model
3. `02_mlp_classifier.ipynb` - Selected model (recommended)
4. `03_tfidf_image_multimodal_mlp.ipynb` - Text + image experiment
5. `04_cnn_face_image_classifier.ipynb` - CNN experiment

### Documentation
- `docs/faceinvest_learning_guide.md` - Detailed learning material
- `docs/faceinvest_project_walkthrough.md` - Beginner guide

### External Resources
- [ROC-AUC Explanation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Scikit-learn Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html)

---

## 🤝 Contributing & Questions

Questions or suggestions? The notebooks contain detailed explanations and comments.

Key areas for improvement:
- [ ] Better text feature engineering (TF-IDF alternatives)
- [ ] Image embedding models (face recognition vs raw pixels)
- [ ] Attention mechanisms for feature importance
- [ ] Calibration methods for probability estimates
- [ ] Ensemble methods combining multiple models

---

## 📝 License & Attribution

Dataset sourced from public Kickstarter records.
Model architecture based on PyTorch best practices.
Educational project for machine learning demonstration.

---

## ✨ Summary

**FaceInvest** demonstrates that machine learning can extract meaningful signals from project metadata to predict crowdfunding success. The **Tabular MLP** achieves excellent discrimination (0.846 test AUC) using only pre-launch information, outperforming traditional logistic regression and validating the power of neural networks for structured data.

The interactive app makes these predictions accessible and educational, helping users understand both the model's capabilities and the underlying machine learning principles.

**Ready to predict your project's success? Launch the app with:**
```bash
streamlit run app.py
```

## Responsible use

This is an educational analysis, not a funding, hiring, or individual-assessment
system. Face-derived signals can reproduce historical and social bias. Do not use
the model to judge people, and follow the course/data licence before sharing the
supplied images publicly.
