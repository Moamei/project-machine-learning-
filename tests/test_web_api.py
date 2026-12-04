from __future__ import annotations

import json
import threading
import unittest
from decimal import Decimal
from functools import partial
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from app import MODEL_LABELS, PredictionRequestHandler, describe_model, load_models, predict


class PredictionWebApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.models = load_models()
        handler = partial(PredictionRequestHandler, models=cls.models)
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def request_json(self, path: str, payload: dict | None = None) -> tuple[int, dict]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"} if data is not None else {},
        )
        try:
            response = urlopen(request, timeout=10)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, json.loads(response.read())

    def valid_values(self, disease: str) -> dict:
        model = describe_model(disease, self.models[disease])
        values = {}
        for field in model["features"]:
            if field["type"] == "choice":
                values[field["name"]] = field["options"][0]
            else:
                values[field["name"]] = field["default"]
        return values

    def test_static_page_and_model_list_are_served(self) -> None:
        with urlopen(self.base_url + "/", timeout=10) as response:
            page = response.read().decode("utf-8")
            self.assertEqual(response.status, 200)
            self.assertIn('lang="fr"', page)
            self.assertIn("/script.js", page)

        status, payload = self.request_json("/api/models")
        self.assertEqual(status, 200)
        self.assertEqual({model["id"] for model in payload["models"]}, set(MODEL_LABELS))

    def test_prediction_api_returns_class_and_score_for_each_model(self) -> None:
        for disease in MODEL_LABELS:
            with self.subTest(disease=disease):
                result = predict(disease, self.valid_values(disease), self.models)
                self.assertIn(result["prediction"], (0, 1))
                self.assertTrue(result["class_label"])
                self.assertGreaterEqual(result["positive_score"], 0)
                self.assertLessEqual(result["positive_score"], 1)

    def test_numeric_defaults_are_valid_for_html_input_steps(self) -> None:
        for disease, bundle in self.models.items():
            with self.subTest(disease=disease):
                for field in describe_model(disease, bundle)["features"]:
                    if field["type"] != "number":
                        continue
                    value = Decimal(str(field["default"]))
                    minimum = Decimal(str(field["min"]))
                    step = Decimal(str(field["step"]))
                    self.assertGreaterEqual(value, minimum)
                    self.assertLessEqual(value, Decimal(str(field["max"])))
                    self.assertEqual((value - minimum) % step, Decimal("0"))

    def test_http_prediction_endpoint(self) -> None:
        status, result = self.request_json(
            "/api/predict",
            {"disease": "diabetes", "values": self.valid_values("diabetes")},
        )
        self.assertEqual(status, 200)
        self.assertIn("positive_score", result)

    def test_invalid_and_incomplete_inputs_return_clear_client_errors(self) -> None:
        status, payload = self.request_json(
            "/api/predict",
            {"disease": "unknown", "values": {}},
        )
        self.assertEqual(status, 400)
        self.assertIn("error", payload)

        status, payload = self.request_json(
            "/api/predict",
            {"disease": "heart", "values": {}},
        )
        self.assertEqual(status, 400)
        self.assertIn("manquant", payload["error"])

    def test_numeric_value_outside_training_range_is_rejected(self) -> None:
        values = self.valid_values("heart")
        model = describe_model("heart", self.models["heart"])
        numeric_field = next(field for field in model["features"] if field["type"] == "number")
        values[numeric_field["name"]] = numeric_field["max"] + 1
        with self.assertRaisesRegex(ValueError, "compris entre"):
            predict("heart", values, self.models)


if __name__ == "__main__":
    unittest.main()
