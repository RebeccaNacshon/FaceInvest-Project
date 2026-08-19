"""Minimal end-to-end FaceInvest example.

Trains a logistic regression on a handful of tabular features and prints the
test ROC-AUC. Replace the feature set with your own to try face embeddings,
TF-IDF text, etc.
"""
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent

df = pd.read_csv(HERE / "projects_technology.csv", dtype={"project_id": str})
train = df[df["split"] == "train"]
val = df[df["split"] == "val"]
test = df[df["split"] == "test"]

feats = ["log_usd_goal", "campaign_duration_days", "prep_duration_days",
         "blurb_length", "name_length", "blurb_word_count", "is_man"]
Xtr, ytr = train[feats].to_numpy(float), train["is_successful"].to_numpy()
Xva, yva = val[feats].to_numpy(float),   val["is_successful"].to_numpy()
Xte, yte = test[feats].to_numpy(float),  test["is_successful"].to_numpy()

scaler = StandardScaler().fit(Xtr)
clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
    scaler.transform(Xtr), ytr
)

print(f"Train n={len(ytr)}, Val n={len(yva)}, Test n={len(yte)}")
print(f"Val  AUC: {roc_auc_score(yva, clf.predict_proba(scaler.transform(Xva))[:,1]):.3f}")
print(f"Test AUC: {roc_auc_score(yte, clf.predict_proba(scaler.transform(Xte))[:,1]):.3f}")
