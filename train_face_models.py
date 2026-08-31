"""Task 3: compare a scratch CNN with frozen VGGFace2-pretrained FaceNet."""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from facenet_pytorch import InceptionResnetV1
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "AI Eng"
CSV_PATH = DATA_DIR / "projects_technology.csv"
FACES_DIR = DATA_DIR / "faces"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "final_metrics.json"


class ScratchFaceCNN(nn.Module):
    """Task 3a: a small CNN trained from random initialization on face crops only."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(64, 1)

    def forward(self, images):
        return self.classifier(self.features(images).flatten(1)).squeeze(1)


class EmbeddingHead(nn.Module):
    """Task 3b: classifier trained on frozen FaceNet embeddings only."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, embeddings):
        return self.network(embeddings).squeeze(1)


def load_images(frame, size, facenet_normalization=False):
    """Load only face files and apply the normalization for the selected model."""
    data = []
    for project_id in frame["project_id"].astype(str):
        with Image.open(FACES_DIR / f"{project_id}.png") as image:
            pixels = np.asarray(image.convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
        if facenet_normalization:
            pixels = (pixels - 0.5) / 0.5
        data.append(np.transpose(pixels, (2, 0, 1)))
    return np.stack(data).astype(np.float32)


def bootstrap_interval(labels, scores, samples=1000):
    generator = np.random.default_rng(SEED)
    values = []
    for _ in range(samples):
        indices = generator.integers(0, len(labels), len(labels))
        if np.unique(labels[indices]).size == 2:
            values.append(roc_auc_score(labels[indices], scores[indices]))
    return [round(float(value), 3) for value in np.percentile(values, [2.5, 97.5])]


def train_head(model, train_loader, validation_loader, test_loader, label):
    """Train one face-only classifier, select by validation AUC, then test once."""
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_function = nn.BCEWithLogitsLoss()
    best_state, best_auc, best_epoch, stale_epochs = None, 0.0, 0, 0

    def predict(data_loader):
        model.eval()
        labels, logits = [], []
        with torch.no_grad():
            for features, targets in data_loader:
                logits.extend(model(features).numpy())
                labels.extend(targets.numpy())
        return np.asarray(labels), np.asarray(logits)

    for epoch in range(1, 81):
        model.train()
        for features, targets in train_loader:
            optimizer.zero_grad()
            loss = loss_function(model(features), targets)
            loss.backward()
            optimizer.step()
        validation_labels, validation_logits = predict(validation_loader)
        validation_auc = roc_auc_score(validation_labels, validation_logits)
        validation_accuracy = accuracy_score(validation_labels, validation_logits >= 0)
        print(f"{label} epoch {epoch:02d}: val_auc={validation_auc:.3f}, val_accuracy={validation_accuracy:.3f}")
        if validation_auc > best_auc:
            best_state, best_auc, best_epoch, stale_epochs = copy.deepcopy(model.state_dict()), validation_auc, epoch, 0
        else:
            stale_epochs += 1
            if stale_epochs == 12:
                break

    model.load_state_dict(best_state)
    test_labels, test_logits = predict(test_loader)
    return model, {
        "validation_auc": round(float(best_auc), 3),
        "test_auc": round(float(roc_auc_score(test_labels, test_logits)), 3),
        "test_auc_95_ci": bootstrap_interval(test_labels, test_logits),
        "best_epoch": best_epoch,
    }


def loader(features, labels, shuffle=False):
    return DataLoader(TensorDataset(torch.from_numpy(features), torch.from_numpy(labels)), batch_size=32, shuffle=shuffle)


def update_metrics(scratch_metrics, pretrained_metrics):
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    existing = json.loads(OUTPUT_PATH.read_text()) if OUTPUT_PATH.exists() else {}
    existing["task_3a_face_scratch_cnn"] = scratch_metrics
    existing["task_3b_face_pretrained_facenet"] = pretrained_metrics
    OUTPUT_PATH.write_text(json.dumps(existing, indent=2) + "\n")


def train_face_models():
    """Run both mandatory face-only models with the provided fixed data splits."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    frame = pd.read_csv(CSV_PATH, dtype={"project_id": str})
    splits = {name: frame.loc[frame["split"] == code] for name, code in [("train", "train"), ("validation", "val"), ("test", "test")]}
    labels = {name: split["is_successful"].to_numpy(dtype=np.float32) for name, split in splits.items()}

    print("Loading 64x64 face tensors for Task 3a...")
    scratch_images = {name: load_images(split, 64) for name, split in splits.items()}
    scratch_model, scratch_metrics = train_head(
        ScratchFaceCNN(),
        loader(scratch_images["train"], labels["train"], True),
        loader(scratch_images["validation"], labels["validation"]),
        loader(scratch_images["test"], labels["test"]),
        "scratch_cnn",
    )
    MODELS_DIR.mkdir(exist_ok=True)
    torch.save(scratch_model.state_dict(), MODELS_DIR / "face_scratch_cnn.pth")

    print("Loading 160x160 face tensors and extracting frozen VGGFace2 FaceNet embeddings...")
    facenet = InceptionResnetV1(pretrained="vggface2").eval()
    embeddings = {}
    for name, split in splits.items():
        image_loader = DataLoader(torch.from_numpy(load_images(split, 160, True)), batch_size=32)
        chunks = []
        with torch.no_grad():
            for images in image_loader:
                chunks.append(facenet(images).numpy())
        embeddings[name] = np.concatenate(chunks).astype(np.float32)
    pretrained_model, pretrained_metrics = train_head(
        EmbeddingHead(),
        loader(embeddings["train"], labels["train"], True),
        loader(embeddings["validation"], labels["validation"]),
        loader(embeddings["test"], labels["test"]),
        "frozen_facenet",
    )
    torch.save(pretrained_model.state_dict(), MODELS_DIR / "face_facenet_head.pth")
    scratch_metrics["model"] = "Scratch CNN on 64x64 face crops"
    pretrained_metrics["model"] = "Frozen FaceNet (VGGFace2) embeddings + trained MLP head"
    update_metrics(scratch_metrics, pretrained_metrics)
    print(json.dumps({"scratch": scratch_metrics, "pretrained": pretrained_metrics}, indent=2))


if __name__ == "__main__":
    train_face_models()