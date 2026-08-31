"""Task 1: train the required tabular-only PyTorch MLP baseline."""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "AI Eng"
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "final_metrics.json"

CSV_PATH = DATA_DIR / "projects_technology.csv"

# Features used in the best model
NUMERIC_FEATURES = [
    "log_usd_goal",
    "campaign_duration_days",
    "prep_duration_days",
    "blurb_length",
    "name_length",
    "blurb_word_count",
    "image_pixels",
    "is_man",
]
CATEGORICAL_FEATURES = ["country", "category_name"]


class TabularMLP(nn.Module):
    """Multi-Layer Perceptron for structured project data."""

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


def bootstrap_interval(labels, scores, samples=1000):
    """Estimate a 95% ROC-AUC interval by resampling final test predictions."""
    generator = np.random.default_rng(SEED)
    values = []
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    for _ in range(samples):
        indices = generator.integers(0, len(labels), len(labels))
        if np.unique(labels[indices]).size == 2:
            values.append(roc_auc_score(labels[indices], scores[indices]))
    return [round(float(value), 3) for value in np.percentile(values, [2.5, 97.5])]


def train_model():
    """Train and save the best model with preprocessing pipeline."""

    print("Loading data...")
    df = pd.read_csv(CSV_PATH, dtype={"project_id": str})

    # Split data
    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "val"].copy()
    test = df[df["split"] == "test"].copy()

    print(f"Train={len(train)}, Validation={len(val)}, Test={len(test)}")

    # Filter features that exist in the data
    numeric = [col for col in NUMERIC_FEATURES if col in df.columns]
    categorical = [col for col in CATEGORICAL_FEATURES if col in df.columns]
    columns = numeric + categorical

    print(f"Using numeric features: {numeric}")
    print(f"Using categorical features: {categorical}")

    # Create preprocessing pipeline - fit on training data only
    print("\nFitting preprocessing pipeline...")
    preprocessor = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ]
    )

    # Fit on training data only (no data leakage)
    X_train = preprocessor.fit_transform(train[columns]).astype("float32")
    X_val = preprocessor.transform(val[columns]).astype("float32")
    X_test = preprocessor.transform(test[columns]).astype("float32")

    y_train = train["is_successful"].to_numpy(dtype="float32")
    y_val = val["is_successful"].to_numpy(dtype="float32")
    y_test = test["is_successful"].to_numpy(dtype="float32")

    # Create datasets and dataloaders
    train_dataset = TensorDataset(
        torch.from_numpy(X_train), torch.from_numpy(y_train)
    )
    val_dataset = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    test_dataset = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # Initialize model
    print("\nInitializing model...")
    model = TabularMLP(input_size=X_train.shape[1], hidden_size=128, dropout_rate=0.2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_function = nn.BCEWithLogitsLoss()

    # Training with early stopping
    print("Training model with early stopping...")
    best_val_auc = 0.0
    best_epoch = 0
    patience = 30
    epochs_no_improve = 0
    max_epochs = 300

    for epoch in range(1, max_epochs + 1):
        # Training
        model.train()
        total_loss = 0.0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = loss_function(logits, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Validation
        model.eval()
        with torch.no_grad():
            val_logits = []
            val_targets = []
            for X_batch, y_batch in val_loader:
                val_logits.extend(model(X_batch).numpy())
                val_targets.extend(y_batch.numpy())

            val_auc = roc_auc_score(val_targets, val_logits)

            if epoch % 20 == 0:
                print(f"Epoch {epoch:3d}: validation AUC={val_auc:.3f}")

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_epoch = epoch
                epochs_no_improve = 0
                # Save best model
                best_model_state = model.state_dict().copy()
            else:
                epochs_no_improve += 1

        # Early stopping
        if epochs_no_improve >= patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    # Restore best model
    model.load_state_dict(best_model_state)
    print(f"\nBest validation AUC: {best_val_auc:.3f} (Epoch {best_epoch})")

    # Evaluate on test set
    model.eval()
    with torch.no_grad():
        test_logits = []
        test_targets = []
        for X_batch, y_batch in test_loader:
            test_logits.extend(model(X_batch).numpy())
            test_targets.extend(y_batch.numpy())

        test_auc = roc_auc_score(test_targets, test_logits)
        print(f"Test AUC: {test_auc:.3f}")

    # Save model and preprocessing
    print("\nSaving model and preprocessing...")
    model_path = MODELS_DIR / "best_tabular_mlp.pth"
    preprocessor_path = MODELS_DIR / "preprocessor.pkl"
    metadata_path = MODELS_DIR / "metadata.pkl"

    torch.save(model.state_dict(), model_path)
    print(f"✓ Saved model to {model_path}")

    with open(preprocessor_path, "wb") as f:
        pickle.dump(preprocessor, f)
    print(f"✓ Saved preprocessor to {preprocessor_path}")

    metadata = {
        "numeric_features": numeric,
        "categorical_features": categorical,
        "input_size": X_train.shape[1],
        "best_val_auc": float(best_val_auc),
        "test_auc": float(test_auc),
        "train_size": len(train),
        "val_size": len(val),
        "test_size": len(test),
    }

    with open(metadata_path, "wb") as f:
        pickle.dump(metadata, f)
    print(f"✓ Saved metadata to {metadata_path}")

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    final_metrics = json.loads(OUTPUT_PATH.read_text()) if OUTPUT_PATH.exists() else {}
    final_metrics["task_1_tabular_mlp"] = {
        "model": "Tabular-only PyTorch MLP",
        "features": numeric + categorical,
        "validation_auc": round(float(best_val_auc), 3),
        "test_auc": round(float(test_auc), 3),
        "test_auc_95_ci": bootstrap_interval(test_targets, test_logits),
        "best_epoch": best_epoch,
    }
    OUTPUT_PATH.write_text(json.dumps(final_metrics, indent=2) + "\n")
    print(f"✓ Saved Task 1 metrics to {OUTPUT_PATH}")

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Validation AUC: {best_val_auc:.3f}")
    print(f"Test AUC:       {test_auc:.3f}")
    print("=" * 60)


if __name__ == "__main__":
    train_model()
