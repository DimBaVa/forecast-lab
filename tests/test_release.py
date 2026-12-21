import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from forecast_lab.api import app
from forecast_lab.pipeline import ROOT, execute
from forecast_lab.release import read_release


class GateTests(unittest.TestCase):
    def test_bad_evaluation_never_publishes(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            execute("prepare", "ridge", "test", store)
            path = execute("evaluate", "ridge", "test", store)
            raw = path.read_text()
            for field in (
                "short",
                "nan",
                "mae",
                "baseline",
                "version",
                "actual",
                "dates",
                "hash",
                "flag",
                "build",
                "broken",
            ):
                with self.subTest(field=field):
                    report = json.loads(raw)
                    row = report["results"]["ridge"]
                    match field:
                        case "short":
                            row["prediction"].pop()
                        case "nan":
                            row["prediction"][0] = float("nan")
                        case "mae":
                            row["mae"] = 0
                        case "baseline":
                            report["results"]["seasonal"]["mae"] += 1
                        case "version":
                            row["version"] = "wrong"
                        case "actual":
                            report["actual"][0] += 1
                        case "dates":
                            report["dates"].reverse()
                        case "hash":
                            report["data_sha256"] = "wrong"
                        case "flag":
                            row["passed"] = False
                        case "build":
                            report["build_id"] = "wrong"
                        case "broken":
                            del row["mean_ms"]
                    path.write_text(json.dumps(report))
                    for step in ("validate", "publish"):
                        with self.assertRaises(ValueError):
                            execute(step, "ridge", "test", store)
                    self.assertFalse((store / "releases").exists())


class ReleaseTests(unittest.TestCase):
    client = TestClient(app)

    @patch("forecast_lab.models.load", side_effect=AssertionError("unexpected refit"))
    def test_registered_lineage(self, _):
        payload = read_release()
        raw = (ROOT / "artifacts/pipeline-ridge.json").read_bytes()
        manifest = json.loads(raw)
        summary = json.loads((ROOT / "artifacts/Forecast-Lab-v2.json").read_text())
        self.assertEqual(payload["release_id"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(payload["run_id"], summary["runs"]["ridge"]["id"])
        self.assertEqual(payload["registry"], summary["registry"])
        self.assertEqual(payload["weights"], manifest["weights"])
        version = self.client.get("/version").json()
        response = self.client.post("/predict/release", json={"horizon": 3})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["request_id"], response.headers["x-request-id"])
        for k in ("release_id", "run_id", "registry", "build_id", "through"):
            self.assertEqual(body[k], version["registered"][k])
            self.assertEqual(body[k], payload[k])
        np.testing.assert_allclose(body["forecast"], manifest["forecast"])

    def test_fixed_contract(self):
        for body in ({}, {"horizon": 4}, {"horizon": 1, "history": [0]}):
            self.assertEqual(
                self.client.post("/predict/release", json=body).status_code, 422
            )

    def test_cpi_portable(self):
        report = self.client.post(
            "/compare", json={"names": ["ridge"], "cpi": True}
        ).json()
        self.assertEqual(
            report["panel_sha256"],
            "105fc981343abd92013377e894fc3d13bafcc224500376131df0a8c027c8674e",
        )
        self.assertIn("commit", report)
        self.assertIn("numpy", report["environment"]["packages"])
        self.assertEqual(
            report["build_id"], self.client.get("/version").json()["build_id"]
        )
        self.assertEqual(report["dates"][-1], "2026-09-01")

    def test_daily_data_rejected(self):
        csv = "timestamp,target\n" + "".join(
            f"2025-01-{i:02},1\n" for i in range(1, 13)
        )
        r = self.client.post(
            "/compare",
            json=dict(
                names=["ridge"], csv=csv, context=6, horizon=2, period=3, windows=3
            ),
        )
        self.assertEqual(r.status_code, 422)
