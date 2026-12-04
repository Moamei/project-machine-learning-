from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

from train_models import RAW_DIR, REPORT_DIR, model_suite, remove_duplicate_records


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "data_sources.json"


def target_column(frame: pd.DataFrame, candidates: list[str], dataset_id: str) -> str:
    normalized = {str(column).strip().casefold(): column for column in frame.columns}
    for candidate in candidates:
        if candidate.casefold() in normalized:
            return normalized[candidate.casefold()]
    raise ValueError(
        f"{dataset_id}: colonne cible introuvable. Colonnes disponibles: "
        f"{', '.join(map(str, frame.columns))}. Corrigez data_sources.json."
    )


def compute_metrics(y_true: pd.Series, predicted: np.ndarray, scores: np.ndarray, classes: np.ndarray) -> dict[str, float]:
    result = {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, predicted, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_true, predicted, average="weighted", zero_division=0)),
    }
    if len(classes) == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, scores[:, 1]))
        result["auprc"] = float(
            average_precision_score(y_true, scores[:, 1], pos_label=classes[1])
        )
    else:
        binary_y = label_binarize(y_true, classes=classes)
        result["roc_auc"] = float(
            roc_auc_score(y_true, scores, multi_class="ovr", average="weighted", labels=classes)
        )
        result["auprc"] = float(
            average_precision_score(binary_y, scores, average="weighted")
        )
    return result


def run_benchmark() -> pd.DataFrame:
    sources = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    skipped: list[str] = []

    for source in sources:
        dataset_id = source["id"]
        if source.get("input_type") == "images":
            continue
        path = RAW_DIR / source["file"]
        if not path.exists():
            missing.append(f"{dataset_id}: {path.relative_to(ROOT)}")
            continue

        frame = pd.read_csv(path, na_values=["?", "NA", ""])
        target = target_column(frame, source["target_candidates"], dataset_id)
        frame = frame.dropna(subset=[target]).reset_index(drop=True)
        x = frame.drop(columns=[target])
        y = frame[target]
        if y.dtype == object:
            y = y.astype(str).str.strip()
        if dataset_id == "D2":
            y = pd.to_numeric(y, errors="coerce").gt(0).astype(int)
        elif dataset_id == "D6":
            y = y.astype(str).eq("1").astype(int)
        elif dataset_id == "D12":
            y = y.astype(str).str.casefold().str.startswith("ckd").astype(int)
        frame_mask = y.notna()
        x, y = x.loc[frame_mask].reset_index(drop=True), y.loc[frame_mask].reset_index(drop=True)
        try:
            x, y, duplicates_removed = remove_duplicate_records(x, y)
        except ValueError as exc:
            skipped.append(f"{dataset_id}: {exc}")
            continue
        if y.nunique() < 2:
            skipped.append(f"{dataset_id}: moins de deux classes")
            continue
        if y.value_counts().min() < 2:
            skipped.append(f"{dataset_id}: une classe a moins de deux lignes")
            continue

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.25,
            random_state=42,
            stratify=y,
        )
        for model_name, estimator in model_suite().items():
            estimator.fit(x_train, y_train)
            predicted = estimator.predict(x_test)
            scores = estimator.predict_proba(x_test)
            row = {
                "dataset_id": dataset_id,
                "dataset": source["name"],
                "disease": source["disease"],
                "model": model_name,
                "target": target,
                "rows": len(x),
                "duplicate_rows_removed": duplicates_removed,
                **compute_metrics(y_test, predicted, scores, estimator.classes_),
            }
            rows.append(row)
        print(f"Évalué {dataset_id}: {len(frame)} lignes.")

    skin_metrics_path = REPORT_DIR / "skin_metrics.json"
    if skin_metrics_path.exists():
        skin = json.loads(skin_metrics_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "dataset_id": "D15",
                "dataset": "Skin Cancer MNIST: HAM10000",
                "disease": "skin",
                "model": "ResNet18 (images)",
                "target": "dx",
                "accuracy": skin["accuracy"],
                "precision": skin["precision_weighted"],
                "recall": skin["recall_weighted"],
                "f1": skin["f1_weighted"],
                "roc_auc": skin["roc_auc_ovr_weighted"],
                "auprc": skin["auprc_macro"],
            }
        )
    else:
        skipped.append("D15 HAM10000: résultats image absents; lancez train_skin.py après avoir fourni les images")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "dataset_benchmark.csv"
    result = pd.DataFrame(rows)
    result.to_csv(report_path, index=False)
    print(f"\nRapport calculé sur {result['dataset_id'].nunique() if not result.empty else 0}/16 datasets: {report_path.relative_to(ROOT)}")
    if missing:
        print("Données à fournir/télécharger:")
        print("\n".join(f"  - {item}" for item in missing))
    if skipped:
        print("Datasets non évalués:")
        print("\n".join(f"  - {item}" for item in skipped))
    return result


if __name__ == "__main__":
    results = run_benchmark()
    if not results.empty:
        print(results.to_string(index=False))
