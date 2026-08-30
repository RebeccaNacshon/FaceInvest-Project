"""Minimal end-to-end FaceInvest example.

This file is the first, deliberately simple machine-learning experiment. It
uses only numbers already present in the project table. Read it from top to
bottom: each section completes one stage of the ML workflow.
"""
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

# __file__ is the location of this Python file. The file is in notebooks/, so
# parents[1] moves up to the faceinvest project folder. Building paths this way
# is safer than typing a path that only works from one current directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "AI Eng" / "projects_technology.csv"

# Load the table into a pandas DataFrame. project_id identifies a project; it is
# not a measurement, so keep it as text instead of letting pandas parse it as a
# number. Each row is one Kickstarter project and each column is one attribute.
df = pd.read_csv(DATA_PATH, dtype={"project_id": str})

# The supplied split column tells us which rows may be used at each stage.
# Training rows teach the model, validation rows help us choose a model, and
# test rows are saved for the final honest check.
train = df[df["split"] == "train"]
val = df[df["split"] == "val"]
test = df[df["split"] == "test"]

# These are the input columns (features). The model will use them to estimate
# the target: is_successful. We intentionally do not include outcome columns
# such as pledged money or backer count, because they are known only after the
# campaign ends and would reveal the answer (target leakage).
feats = ["log_usd_goal", "campaign_duration_days", "prep_duration_days",
         "blurb_length", "name_length", "blurb_word_count", "is_man"]

# X means input features and y means the answer we want to predict. The model
# expects numeric arrays, so to_numpy(float) converts pandas columns to arrays.
Xtr, ytr = train[feats].to_numpy(float), train["is_successful"].to_numpy()
Xva, yva = val[feats].to_numpy(float),   val["is_successful"].to_numpy()
Xte, yte = test[feats].to_numpy(float),  test["is_successful"].to_numpy()

# Features can use very different units (for example, dollars versus days).
# StandardScaler learns the mean and spread from training data only, then puts
# every feature on a comparable scale. Reusing this same scaler for validation
# and test prevents information from those sets leaking into training.
scaler = StandardScaler().fit(Xtr)

# Logistic regression is a useful baseline: it turns a weighted combination of
# the features into a probability between 0 and 1. max_iter gives its optimizer
# enough attempts to find the best weights; balanced weights help if classes
# are not equally common.
clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
    scaler.transform(Xtr), ytr
)

# predict_proba(... ) returns two probabilities per row: class 0 and class 1.
# [:, 1] selects the probability of success, which ROC-AUC needs for ranking.
# We inspect validation first. Test is printed here for the baseline record,
# but later model decisions must be made from validation AUC only.
print(f"Train n={len(ytr)}, Val n={len(yva)}, Test n={len(yte)}")
print(f"Val  AUC: {roc_auc_score(yva, clf.predict_proba(scaler.transform(Xva))[:,1]):.3f}")
print(f"Test AUC: {roc_auc_score(yte, clf.predict_proba(scaler.transform(Xte))[:,1]):.3f}")
