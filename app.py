from __future__ import annotations

import argparse
import json
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
from typing import Any
from urllib.parse import urlparse

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
MODEL_DIR = ROOT / "models"
MODEL_LABELS = {
    "heart": "Maladie cardiaque",
    "liver": "Maladie du foie",
    "diabetes": "Diabète",
    "kidney": "Maladie rénale chronique",
}


def load_models() -> dict[str, dict[str, Any]]:
    models: dict[str, dict[str, Any]] = {}
    for disease in MODEL_LABELS:
        path = MODEL_DIR / f"{disease}.joblib"
        if not path.is_file():
            raise FileNotFoundError(
                f"Modèle absent : {path.name}. Lancez `python train_models.py` avant de démarrer le site."
            )
        bundle = joblib.load(path)
        if not isinstance(bundle, dict) or "model" not in bundle or "metadata" not in bundle:
            raise ValueError(f"Le fichier {path.name} n’a pas le format d’artefact attendu.")
        models[disease] = bundle
    return models


def describe_model(disease: str, bundle: dict[str, Any]) -> dict[str, Any]:
    metadata = bundle["metadata"]
    categorical = metadata.get("categorical_values", {})
    numeric_defaults = metadata.get("numeric_defaults", {})
    numeric_bounds = metadata.get("numeric_bounds", {})
    features = []

    for name in metadata["features"]:
        if name in categorical:
            features.append(
                {
                    "name": name,
                    "type": "choice",
                    "options": categorical[name],
                }
            )
        else:
            bounds = numeric_bounds.get(name)
            if not bounds:
                raise ValueError(f"Il manque les limites du champ numérique {name!r} dans {disease}.")
            lower = Decimal(str(bounds[0]))
            upper = Decimal(str(bounds[1]))
            raw_default = Decimal(str(numeric_defaults.get(name, bounds[0])))
            step = Decimal("1") if lower == lower.to_integral_value() and upper == upper.to_integral_value() else Decimal("0.1")
            step_count = ((raw_default - lower) / step).to_integral_value(rounding=ROUND_HALF_UP)
            default = min(max(lower + step_count * step, lower), upper)
            features.append(
                {
                    "name": name,
                    "type": "number",
                    "min": bounds[0],
                    "max": bounds[1],
                    "default": float(default),
                    "step": int(step) if step == step.to_integral_value() else float(step),
                }
            )

    return {
        "id": disease,
        "label": MODEL_LABELS[disease],
        "dataset_id": metadata["dataset_id"],
        "source": metadata["source"],
        "features": features,
        "metrics": metadata["metrics"],
    }


def predict(disease: str, values: Any, models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if disease not in models:
        raise ValueError("Modèle inconnu. Choisissez une maladie dans la liste.")
    if not isinstance(values, dict):
        raise ValueError("Les informations du formulaire doivent être un objet JSON.")

    bundle = models[disease]
    metadata = bundle["metadata"]
    expected_features = metadata["features"]
    missing = [field for field in expected_features if field not in values]
    extra = [field for field in values if field not in expected_features]
    if missing:
        raise ValueError(f"Champ(s) manquant(s) : {', '.join(missing)}.")
    if extra:
        raise ValueError(f"Champ(s) non reconnu(s) : {', '.join(extra)}.")

    clean_values: dict[str, Any] = {}
    categories = metadata.get("categorical_values", {})
    bounds = metadata.get("numeric_bounds", {})
    for field in expected_features:
        value = values[field]
        if field in categories:
            selected = str(value)
            if selected not in categories[field]:
                raise ValueError(f"Valeur non autorisée pour le champ {field!r}.")
            clean_values[field] = selected
        else:
            if isinstance(value, bool):
                raise ValueError(f"Le champ {field!r} doit être numérique.")
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Le champ {field!r} doit être numérique.") from exc
            lower, upper = bounds[field]
            if not lower <= number <= upper:
                raise ValueError(
                    f"Le champ {field!r} doit être compris entre {lower:g} et {upper:g}."
                )
            clean_values[field] = number

    row = pd.DataFrame([clean_values], columns=expected_features)
    prediction = int(bundle["model"].predict(row)[0])
    class_label = metadata["positive_label"] if prediction == 1 else metadata["negative_label"]
    result: dict[str, Any] = {
        "disease": disease,
        "prediction": prediction,
        "class_label": class_label,
    }

    model = bundle["model"]
    if hasattr(model, "predict_proba"):
        classes = list(model.classes_)
        if 1 in classes:
            result["positive_score"] = float(model.predict_proba(row)[0, classes.index(1)])
    return result


class PredictionRequestHandler(BaseHTTPRequestHandler):
    server_version = "DiseasePredictionPrototype/1.0"

    def __init__(
        self,
        *args: Any,
        models: dict[str, dict[str, Any]],
        **kwargs: Any,
    ) -> None:
        self.models = models
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[web] {self.address_string()} - {format % args}")

    def send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/health":
            self.send_json(200, {"status": "ok"})
            return
        if path == "/api/models":
            try:
                models = [describe_model(key, value) for key, value in self.models.items()]
            except (KeyError, TypeError, ValueError) as exc:
                self.send_json(500, {"error": f"Métadonnées des modèles invalides : {exc}"})
                return
            self.send_json(200, {"models": models})
            return
        if path not in {"/", "/index.html", "/styles.css", "/script.js"}:
            self.send_json(404, {"error": "Page introuvable."})
            return

        filename = "index.html" if path in {"/", "/index.html"} else path.lstrip("/")
        file_path = WEB_DIR / filename
        if not file_path.is_file():
            self.send_json(404, {"error": "Fichier de l’interface introuvable."})
            return
        content_type = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
        }[file_path.suffix]
        body = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/predict":
            self.send_json(404, {"error": "Route API introuvable."})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_json(400, {"error": "En-tête Content-Length invalide."})
            return
        if content_length <= 0 or content_length > 64 * 1024:
            self.send_json(413, {"error": "La requête est vide ou trop volumineuse."})
            return
        try:
            payload = json.loads(self.rfile.read(content_length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.send_json(400, {"error": "Le corps de la requête doit être un JSON valide."})
            return
        if not isinstance(payload, dict) or "disease" not in payload or "values" not in payload:
            self.send_json(400, {"error": "La requête doit contenir « disease » et « values »."})
            return
        try:
            result = predict(payload["disease"], payload["values"], self.models)
        except ValueError as exc:
            self.send_json(400, {"error": str(exc)})
            return
        except (KeyError, TypeError) as exc:
            self.send_json(500, {"error": f"Impossible de produire la prédiction : {exc}"})
            return
        self.send_json(200, result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lance l’interface web de prédiction en local.")
    parser.add_argument("--host", default="127.0.0.1", help="Adresse d’écoute (par défaut : locale uniquement).")
    parser.add_argument("--port", type=int, default=8501, help="Port HTTP (par défaut : 8501).")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port doit être compris entre 1 et 65535.")

    models = load_models()
    handler = partial(PredictionRequestHandler, models=models)
    try:
        server = ThreadingHTTPServer((args.host, args.port), handler)
    except OSError as exc:
        raise SystemExit(f"Impossible de démarrer le serveur sur {args.host}:{args.port} : {exc}") from exc
    print(f"Interface disponible sur http://{args.host}:{args.port} — Ctrl+C pour arrêter.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêt du serveur.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
