"""Portable, inert JSON export of the registered demo Ridge."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .provenance import ROOT


def checksum(data):
    raw = json.dumps(data, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def read_release():
    path = Path(
        os.environ.get("FORECAST_RELEASE", ROOT / "artifacts/registered-ridge.json")
    )
    record = json.loads(path.read_text())
    if record["sha256"] != checksum(record["payload"]):
        raise ValueError("Invalid registered release checksum")
    payload = record["payload"]
    np.testing.assert_allclose(forecast(payload), payload["forecast"], atol=1e-10)
    return payload


def forecast(payload):
    x = np.asarray(payload["input"], dtype=float)
    w = payload["weights"]
    if x.shape != (3, 13) or len(w["coefficients"]) != 13:
        raise ValueError("Invalid release schema")
    return (x @ np.array(w["coefficients"]) + w["intercept"]).tolist()
