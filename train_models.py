from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from download_uci_data import download_uci_datasets


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

PREDICTORS: dict[str, dict[str, Any]] = {
    "heart": {
        "dataset_id": "D2",
        "target": "num",
        "categorical_features": ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"],
        "positive": lambda values: pd.to_numeric(values, errors="coerce").gt(0),
        "label": "Cardiopathie (jeu UCI Heart Disease)",
        "source": "UCI Heart Disease, dataset 45",
        "positive_description": "num > 0 dans le jeu source",
        "positive_label": "Classe cardiaque positive du jeu (num > 0)",
        "negative_label": "Classe cardiaque négative du jeu (num = 0)",
    },
    "liver": {
        "dataset_id": "D6",
        "target": "Selector",
        "categorical_features": ["Gender"],
        "positive": lambda values: pd.to_numeric(values, errors="coerce").eq(1),
        "label": "Maladie du foie (ILPD)",
        "source": "UCI ILPD, dataset 225",
        "positive_description": "Selector = 1 dans le jeu source",
        "positive_label": "Patient étiqueté malade dans ILPD (Selector = 1)",
        "negative_label": "Autre classe ILPD (Selector = 2)",
    },
    "diabetes": {
        "dataset_id": "D8",
        "target": "class",
        "categorical_features": ["gender"],
        "positive": lambda values: values.astype(str).str.strip().str.casefold().eq("positive"),
        "label": "Diabète (Early Stage Diabetes)",
        "source": "UCI Early Stage Diabetes, dataset 529",
        "positive_description": "classe Positive dans le jeu source",
        "positive_label": "Classe Positive du jeu Diabetes",
        "negative_label": "Classe Negative du jeu Diabetes",
    },
    "kidney": {
        "dataset_id": "D12",
        "target": "class",
        "categorical_features": [
            "sg", "al", "su", "rbc", "pc", "pcc", "ba",
            "htn", "dm", "cad", "appet", "pe", "ane",
        ],
        "positive": lambda values: values.astype(str).str.strip().str.casefold().str.startswith("ckd"),
        "label": "Maladie rénale chronique (CKD)",
        "source": "UCI Chronic Kidney Disease, dataset 336",
        "positive_description": "classe ckd dans le jeu source",
        "positive_label": "Classe CKD du jeu source",
        "negative_label": "Classe not-CKD du jeu source",
    },
}


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, make_column_selector(dtype_include=np.number)),
            ("categorical", categorical, make_column_selector(dtype_exclude=np.number)),
        ],
        remainder="drop",
    )


def model_suite() -> dict[str, Any]:
    def base_pipeline(estimator: Any) -> Pipeline:
        return Pipeline([("preprocess", make_preprocessor()), ("model", estimator)])

    return {
        "Decision tree": base_pipeline(
            DecisionTreeClassifier(class_weight="balanced", random_state=42)
        ),
        "Random forest": base_pipeline(
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=42,
                n_jobs=1,
            )
        ),
        "Extra Trees": base_pipeline(
            ExtraTreesClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=42,
                n_jobs=1,
            )
        ),
        "AdaBoost": base_pipeline(AdaBoostClassifier(n_estimators=100, random_state=42)),
        "Gradient Boosting": base_pipeline(
            GradientBoostingClassifier(n_estimators=100, random_state=42)
        ),
        "Stacking": StackingClassifier(
            estimators=[
                (
                    "rf",
                    base_pipeline(
                        RandomForestClassifier(
                            n_estimators=120,
                            class_weight="balanced",
                            random_state=42,
                            n_jobs=1,
                        )
                    ),
                ),
                (
                    "extra",
                    base_pipeline(
                        ExtraTreesClassifier(
                            n_estimators=120,
                            class_weight="balanced",
                            random_state=42,
                            n_jobs=1,
                        )
                    ),
                ),
                (
                    "gb",
                    base_pipeline(GradientBoostingClassifier(n_estimators=80, random_state=42)),
                ),
            ],
            final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced"),
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            n_jobs=-1,
        ),
    }


def metrics_for(y_true: pd.Series, predicted: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities[:, 1])),
        "auprc": float(average_precision_score(y_true, probabilities[:, 1])),
    }


def remove_duplicate_records(
    features: pd.DataFrame,
    labels: pd.Series,
) -> tuple[pd.DataFrame, pd.Series, int]:
    label_column = "__model_target__"
    while label_column in features.columns:
        label_column = f"_{label_column}"
    combined = features.copy()
    combined[label_column] = labels.to_numpy()
    unique = combined.drop_duplicates().reset_index(drop=True)
    if unique.drop(columns=[label_column]).duplicated().any():
        raise ValueError("Des lignes ont des variables identiques mais des cibles contradictoires.")
    removed = len(combined) - len(unique)
    return (
        unique.drop(columns=[label_column]),
        unique[label_column],
        removed,
    )


def dataset_info(features: pd.DataFrame) -> dict[str, Any]:
    category_values = {
        column: sorted(features[column].dropna().astype(str).unique().tolist())
        for column in features.select_dtypes(exclude=np.number).columns
    }
    return {
        "features": features.columns.tolist(),
        "categorical_values": category_values,
        "numeric_defaults": {
            column: float(features[column].median())
            for column in features.select_dtypes(include=np.number).columns
            if features[column].notna().any()
        },
        "numeric_bounds": {
            column: [
                float(features[column].min()),
                float(features[column].max()),
            ]
            for column in features.select_dtypes(include=np.number).columns
            if features[column].notna().any()
        },
    }


def train_predictors() -> pd.DataFrame:
    download_uci_datasets()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_rows: list[dict[str, Any]] = []

    for disease, config in PREDICTORS.items():
        dataset_id = config["dataset_id"]
        source = json.loads((ROOT / "data_sources.json").read_text(encoding="utf-8"))
        item = next(entry for entry in source if entry["id"] == dataset_id)
        data = pd.read_csv(RAW_DIR / item["file"], na_values=["?", "NA", ""])
        target = config["target"]
        if target not in data:
            raise ValueError(f"{dataset_id}: colonne cible '{target}' absente.")
        for column in set(config["categorical_features"] + [target]):
            data[column] = (
                data[column]
                .astype(object)
                .map(lambda value: value.strip() if isinstance(value, str) else value)
                .replace("", np.nan)
            )

        keep = data[target].notna()
        positive = config["positive"](data.loc[keep, target])
        features = data.loc[keep].drop(columns=[target]).reset_index(drop=True)
        for column in config["categorical_features"]:
            features[column] = features[column].map(
                lambda value: str(value).strip() if pd.notna(value) else np.nan
            )
        labels = positive.astype(int).reset_index(drop=True)
        features, labels, duplicates_removed = remove_duplicate_records(features, labels)
        if labels.nunique() != 2 or labels.value_counts().min() < 5:
            raise ValueError(f"{dataset_id}: classes insuffisantes pour une validation stratifiée.")

        x_train, x_test, y_train, y_test = train_test_split(
            features,
            labels,
            test_size=0.25,
            random_state=42,
            stratify=labels,
        )

        fitted: dict[str, Any] = {}
        for model_name, estimator in model_suite().items():
            estimator.fit(x_train, y_train)
            predicted = estimator.predict(x_test)
            probabilities = estimator.predict_proba(x_test)
            row = {
                "disease": disease,
                "dataset_id": dataset_id,
                "dataset": config["label"],
                "source": config["source"],
                "model": model_name,
                "test_rows": len(y_test),
                "training_rows": len(y_train),
                "duplicate_rows_removed": duplicates_removed,
                **metrics_for(y_test, predicted, probabilities),
            }
            report_rows.append(row)
            fitted[model_name] = estimator

        final_model = fitted["Stacking"]
        metadata = {
            **dataset_info(features),
            "disease": disease,
            "dataset_id": dataset_id,
            "label": config["label"],
            "source": config["source"],
            "target_column": target,
            "dataset_rows": len(features),
            "training_rows": len(y_train),
            "duplicate_rows_removed": duplicates_removed,
            "positive_label": config["positive_label"],
            "negative_label": config["negative_label"],
            "metrics": next(
                row for row in reversed(report_rows)
                if row["disease"] == disease and row["model"] == "Stacking"
            ),
        }
        artifact = MODEL_DIR / f"{disease}.joblib"
        temporary_artifact = artifact.with_suffix(".joblib.tmp")
        joblib.dump({"model": final_model, "metadata": metadata}, temporary_artifact)
        temporary_artifact.replace(artifact)
        print(f"Modèle {disease} entraîné sur {dataset_id}.")

    report = pd.DataFrame(report_rows)
    report.to_csv(REPORT_DIR / "structured_metrics.csv", index=False)
    return report


if __name__ == "__main__":
    results = train_predictors()
    print(results.to_string(index=False))
