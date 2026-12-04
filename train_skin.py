from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import label_binarize
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from skin_model import CLASS_NAMES, build_skin_model


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw" / "ham10000"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"


class HamDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, image_paths: dict[str, Path], transform):
        self.rows = rows.reset_index(drop=True)
        self.image_paths = image_paths
        self.transform = transform
        self.class_to_id = {name: index for index, name in enumerate(CLASS_NAMES)}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        from PIL import Image

        row = self.rows.iloc[index]
        image_id = str(row["image_id"])
        with Image.open(self.image_paths[image_id]) as image:
            image = image.convert("RGB")
            return self.transform(image), self.class_to_id[str(row["dx"])]


def find_images() -> dict[str, Path]:
    paths = {
        image.stem: image
        for image in DATA_DIR.rglob("*.jpg")
    }
    if not paths:
        raise FileNotFoundError(
            f"Aucune image .jpg trouvée sous {DATA_DIR}. Déposez-y les dossiers HAM10000."
        )
    return paths


def train(epochs: int) -> dict[str, float]:
    metadata_path = DATA_DIR / "HAM10000_metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Métadonnées absentes: {metadata_path}")
    rows = pd.read_csv(metadata_path).dropna(subset=["image_id", "dx", "lesion_id"])
    rows = rows[rows["dx"].isin(CLASS_NAMES)].copy()
    image_paths = find_images()
    rows = rows[rows["image_id"].astype(str).isin(image_paths)].reset_index(drop=True)
    if rows["dx"].nunique() != len(CLASS_NAMES):
        raise ValueError("Le CSV HAM10000 ne contient pas les sept classes attendues.")

    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, valid_idx = next(split.split(rows, groups=rows["lesion_id"]))
    train_rows, valid_rows = rows.iloc[train_idx], rows.iloc[valid_idx]

    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    valid_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    train_loader = DataLoader(
        HamDataset(train_rows, image_paths, train_transform),
        batch_size=32,
        shuffle=True,
        num_workers=0,
    )
    valid_loader = DataLoader(
        HamDataset(valid_rows, image_paths, valid_transform),
        batch_size=32,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_skin_model(pretrained=True).to(device)
    class_counts = train_rows["dx"].value_counts()
    weights = torch.tensor(
        [len(train_rows) / (len(CLASS_NAMES) * class_counts[name]) for name in CLASS_NAMES],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        print(f"Époque {epoch + 1}/{epochs}, perte moyenne: {total_loss / len(train_loader):.4f}")

    model.eval()
    true_labels: list[int] = []
    probabilities: list[np.ndarray] = []
    with torch.no_grad():
        for images, labels in valid_loader:
            output = model(images.to(device))
            probabilities.extend(torch.softmax(output, dim=1).cpu().numpy())
            true_labels.extend(labels.numpy())

    y_true = np.asarray(true_labels)
    scores = np.asarray(probabilities)
    y_pred = scores.argmax(axis=1)
    binary_y = label_binarize(y_true, classes=np.arange(len(CLASS_NAMES)))
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc_ovr_weighted": float(roc_auc_score(y_true, scores, multi_class="ovr", average="weighted")),
        "auprc_macro": float(average_precision_score(binary_y, scores, average="macro")),
        "validation_groups": int(valid_rows["lesion_id"].nunique()),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), MODEL_DIR / "skin_ham10000.pt")
    (MODEL_DIR / "skin_ham10000.json").write_text(
        json.dumps({"classes": CLASS_NAMES}, indent=2),
        encoding="utf-8",
    )
    (REPORT_DIR / "skin_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraîner le classificateur d’images HAM10000.")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs doit être supérieur ou égal à 1.")
    print(json.dumps(train(args.epochs), indent=2))
