import os
import unittest
from unittest.mock import patch

import httpx
import numpy as np
from fastapi.testclient import TestClient

from forecast_lab.api import app
from forecast_lab.benchmark import Settings, compare, parse_csv, passes, score
from forecast_lab.models import Forecaster, load


class BenchmarkTests(unittest.TestCase):
    def test_release(self):
        results = compare(["ridge", "last"])["results"]
        self.assertTrue(results["ridge"]["passed"])
        self.assertFalse(results["last"]["passed"])
        self.assertEqual(len(results["ridge"]["prediction"]), 36)
        self.assertTrue(passes(9, 10))
        self.assertFalse(passes(9.01, 10))
        self.assertFalse(passes(float("nan"), 10))

    def test_history_is_isolated(self):
        seen = []

        def spy(history, horizon):
            seen.append(history.tolist())
            return np.zeros(horizon)

        score(Forecaster("spy", spy), np.arange(10), Settings(6, 2, 2, 3))
        self.assertEqual(seen, [list(range(6)), list(range(2, 8))])

    def test_nonfinite_prediction(self):
        with self.assertRaises(ValueError):
            score(
                Forecaster("broken", lambda x, h: np.full(h, np.nan)),
                np.arange(96),
                Settings(),
            )

    def test_bad_csv(self):
        for text in [
            "",
            "2020-01-01,NaN",
            "2020-01-01,1\n2020-01-01,2",
            "2020-01-01,1\n2020-02-01,2\n2020-04-01,3",
            "2020-01-01,=1+2",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_csv("timestamp,target\n" + text)

    @patch.dict(
        os.environ,
        FORECAST_API_URL="https://example.invalid/predict",
        FORECAST_API_VERSION="v1",
    )
    @patch("forecast_lab.remote.httpx.post")
    def test_remote(self, post):
        adapter = load("remote", 12)
        post.return_value = httpx.Response(
            200,
            json={"forecast": [0.5], "version": "v1"},
            request=httpx.Request("POST", "https://example.invalid"),
        )
        self.assertEqual(adapter.predict(np.arange(60), 1).tolist(), [0.5])
        self.assertEqual(set(post.call_args.kwargs["json"]), {"history", "horizon"})
        post.side_effect = httpx.ReadTimeout("timeout")
        with self.assertRaisesRegex(ValueError, "вовремя"):
            adapter.predict(np.arange(60), 1)


class APITests(unittest.TestCase):
    client = TestClient(app)

    @patch("forecast_lab.models.load")
    def test_oversized_csv_field(self, load_model):
        field = "x" * 140_000
        for text in (field + ",target", "timestamp,target\n2025-01-01," + field):
            with self.subTest(header=text.startswith("x")):
                response = self.client.post(
                    "/compare", json={"names": ["ridge"], "csv": text}
                )
                self.assertEqual(response.status_code, 422)
                self.assertTrue(response.headers["x-request-id"])
                self.assertIn("CSV", response.json()["detail"])
                self.assertNotIn(field, response.text)
        load_model.assert_not_called()

    def test_status(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ok")
        self.assertIn("version", self.client.get("/version").json())
        self.assertEqual(self.client.get("/demo").json()["protocol"], "v2")

    @patch("forecast_lab.api.serving", "ridge")
    def test_predict(self):
        r = self.client.post(
            "/predict", json={"history": list(range(60)), "horizon": 3}
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.json()["forecast"]), 3)
        self.assertEqual(r.headers["X-Request-ID"], r.json()["request_id"])

    @patch("forecast_lab.models.load")
    def test_reject_before_loading(self, loader):
        for history in [[], [1] * 2049, ["SECRET"] * 25]:
            r = self.client.post("/predict", json={"history": history, "horizon": 3})
            self.assertEqual(r.status_code, 422)
            self.assertNotIn("SECRET", r.text)
        self.assertEqual(
            self.client.post("/compare", json={"names": ["remote"]}).status_code, 422
        )
        loader.assert_not_called()

    def test_custom_comparison(self):
        data = "timestamp,target\n" + "".join(
            f"2024-{i:02}-01,{i}\n" for i in range(1, 13)
        )
        r = self.client.post(
            "/compare",
            json=dict(
                names=["ridge"], context=6, horizon=2, period=3, windows=3, csv=data
            ),
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["protocol"], "custom")
        self.assertNotIn("passed", r.json()["results"]["ridge"])


class PanelTests(unittest.TestCase):
    def test_only_historical_covariates(self):
        seen = []

        def predict(history, horizon, covariates):
            seen.append(covariates["x"].tolist())
            return np.zeros(horizon)

        score(
            Forecaster("spy", predict),
            np.arange(10),
            Settings(6, 2, 2, 3),
            {"x": np.arange(9)},
        )
        self.assertEqual(seen, [list(range(6)), list(range(2, 8))])

    def test_local_only(self):
        with self.assertRaises(ValueError):
            compare(["remote"], cpi=True)
        with self.assertRaises(ValueError):
            compare(["ridge"], features=["fx_usd_20d"])

    @patch("forecast_lab.cpi.PANEL")
    def test_missing_last_feature(self, panel):
        from forecast_lab.cpi import read_panel

        panel.read_bytes.return_value = b"month,y,brent_mom\n2025-01,1,2\n2025-02,3,\n"
        text, cov, _ = read_panel(["brent_mom"])
        self.assertEqual(cov["brent_mom"].tolist(), [2])
        self.assertIn("2025-02-01,3", text)
        with self.assertRaises(ValueError):
            read_panel(["unknown"])
