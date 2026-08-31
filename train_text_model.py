"""Task 2: train a text-only TF-IDF plus MLP classifier on name and blurb."""

import copy
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent
CSV_PATH = PROJECT_ROOT / "data" / "raw" / "AI Eng" / "projects_technology.csv"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "final_metrics.json"


class TextMLP(nn.Module):
    """A small MLP that receives TF-IDF text vectors only."""

    def __init__(self, input_size: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1)
        )

    def forward(self, features):
        return self.network(features).squeeze(1)


def joined_text(frame):
    return (frame["name"].fillna("") + " " + frame["blurb"].fillna("")).tolist()


def bootstrap_interval(labels, scores, samples=1000):
    generator = np.random.default_rng(SEED)
    values = []
    for _ in range(samples):
        indices = generator.integers(0, len(labels), len(labels))
        if np.unique(labels[indices]).size == 2:
            values.append(roc_auc_score(labels[indices], scores[indices]))
    return [round(float(value), 3) for value in np.percentile(values, [2.5, 97.5])]


def update_metrics(metrics):
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    existing = json.loads(OUTPUT_PATH.read_text()) if OUTPUT_PATH.exists() else {}
    existing["task_2_text_tfidf_mlp"] = metrics
    OUTPUT_PATH.write_text(json.dumps(existing, indent=2) + "\n")


def train_text_model():
    """Fit vectorizer on train only, tune on validation, test the selected model once."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    frame = pd.read_csv(CSV_PATH, dtype={"project_id": str})
    train = frame.loc[frame["split"] == "train"]
    validation = frame.loc[frame["split"] == "val"]
    test = frame.loc[frame["split"] == "test"]

    vectorizer = TfidfVectorizer(max_features=300, ngram_range=(1, 2), min_df=2)
    features = {
        "train": vectorizer.fit_transform(joined_text(train)).toarray().astype(np.float32),
        "validation": vectorizer.transform(joined_text(validation)).toarray().astype(np.float32),
        "test": vectorizer.transform(joined_text(test)).toarray().astype(np.float32),
    }
    labels = {
        name: split["is_successful"].to_numpy(dtype=np.float32)
        for name, split in [("train", train), ("validation", validation), ("test", test)]
    }
    loaders = {
        name: DataLoader(
            TensorDataset(torch.from_numpy(features[name]), torch.from_numpy(labels[name])),
            batch_size=32,
            shuffle=name == "train",
        )
        for name in features
    }
    model = TextMLP(features["train"].shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_function = nn.BCEWithLogitsLoss()
    best_state, best_auc, best_epoch, stale_epochs = None, 0.0, 0, 0

    def predict(data_loader):
        model.eval()
        labels_out, logits_out = [], []
        with torch.no_grad():
            for batch_features, batch_labels in data_loader:
                logits_out.extend(model(batch_features).numpy())
                labels_out.extend(batch_labels.numpy())
        return np.asarray(labels_out), np.asarray(logits_out)

    for epoch in range(1, 81):
        model.train()
        for batch_features, batch_labels in loaders["train"]:
            optimizer.zero_grad()
            loss = loss_function(model(batch_features), batch_labels)
            loss.backward()
            optimizer.step()
        validation_labels, validation_logits = predict(loaders["validation"])
        validation_auc = roc_auc_score(validation_labels, validation_logits)
        validation_accuracy = accuracy_score(validation_labels, validation_logits >= 0)
        print(f"Epoch {epoch:02d}: val_auc={validation_auc:.3f}, val_accuracy={validation_accuracy:.3f}")
        if validation_auc > best_auc:
            best_state, best_auc, best_epoch, stale_epochs = copy.deepcopy(model.state_dict()), validation_auc, epoch, 0
        else:
            stale_epochs += 1
            if stale_epochs == 12:
                break

    model.load_state_dict(best_state)
    test_labels, test_logits = predict(loaders["test"])
    test_auc = roc_auc_score(test_labels, test_logits)
    metrics = {
        "model": "TF-IDF (name + blurb) + PyTorch MLP",
        "validation_auc": round(float(best_auc), 3),
        "test_auc": round(float(test_auc), 3),
        "test_auc_95_ci": bootstrap_interval(test_labels, test_logits),
        "best_epoch": best_epoch,
    }
    MODELS_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODELS_DIR / "text_tfidf_mlp.pth")
    with open(MODELS_DIR / "text_tfidf_vectorizer.pkl", "wb") as file:
        pickle.dump(vectorizer, file)
    update_metrics(metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    train_text_model()