"""Model adapters. Each predictor sees exactly one historical window."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.linear_model import Ridge

from .remote import remote_predictor

CHRONOS = {
    "bolt": ("amazon/chronos-bolt-tiny", "a0e552de83495b5c28c14c71c374f3e33280b340"),
    "chronos2": ("amazon/chronos-2", "29ec3766d36d6f73f0696f85560a422f50e8498c"),
    "chronos3": ("amazon/chronos-3-large", "7145d9f8c5e26d06b13dd03a26cb3276e22be9f6"),
    "mini": ("amazon/chronos-3-mini", "5cb6b99d5bc3d8c2817dd54045e683835aba4746"),
}


@dataclass
class Forecaster:
    version: str
    predict: Callable[..., np.ndarray]


def ridge_features(start, size, period):
    """Time trend and one indicator per month of the seasonal cycle."""
    t = np.arange(start, start + size)
    return np.column_stack((t, np.eye(period)[t % period]))


def fit_ridge(history, horizon, period):
    features = ridge_features(0, len(history) + horizon, period)
    model = Ridge(alpha=1.0, solver="lsqr", tol=1e-10).fit(features[:-horizon], history)
    return model, features[-horizon:]


def ridge(history, horizon, period):
    model, future = fit_ridge(history, horizon, period)
    return model.predict(future)


def load(name, period, download=False):
    if name == "last":
        return Forecaster("last-value-v1", lambda x, h: np.repeat(x[-1], h))
    if name == "seasonal":
        return Forecaster("seasonal-naive-v1", lambda x, h: np.resize(x[-period:], h))
    if name == "ridge":
        return Forecaster(
            "ridge-trend-season-v1-alpha1", lambda x, h: ridge(x, h, period)
        )
    if name == "remote":
        return Forecaster(*remote_predictor())
    if name == "hf":
        repo = os.environ.get("FORECAST_HF_ID")
        revision = os.environ.get("FORECAST_HF_REVISION")
        if not repo or not revision:
            raise ValueError("Для hf задайте FORECAST_HF_ID и FORECAST_HF_REVISION.")
    elif name in CHRONOS:
        repo, revision = CHRONOS[name]
    else:
        raise ValueError(f"Неизвестная модель: {name}")

    import torch
    from chronos import BaseChronosPipeline
    from huggingface_hub import snapshot_download

    try:
        folder = Path(
            snapshot_download(
                repo,
                revision=revision,
                local_files_only=not download,
                allow_patterns=["config.json", "model.safetensors"],
            )
        )
        if not (folder / "model.safetensors").is_file():
            raise FileNotFoundError
        family = json.loads((folder / "config.json").read_text()).get(
            "chronos_pipeline_class"
        )
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Проверьте веса {repo} и ревизию. Для скачивания используйте --download."
        ) from exc
    if family not in {"ChronosBoltPipeline", "Chronos2Pipeline", "Chronos3Pipeline"}:
        raise ValueError("Ожидается модель семейства Chronos Bolt, 2 или 3.")
    revision = folder.name
    torch.set_num_threads(3)
    torch.manual_seed(42)
    pipeline = BaseChronosPipeline.from_pretrained(
        folder, local_files_only=True, device_map="cpu", dtype=torch.float32
    )

    def predict(history, horizon, covariates=None):
        x = torch.tensor(history, dtype=torch.float32)
        if covariates:
            inputs = [{"target": x, "past_covariates": covariates}]
            opts = {"cross_learning": False}
        elif family == "ChronosBoltPipeline":
            inputs, opts = x.reshape(1, -1), {}
        else:
            inputs, opts = x.reshape(1, 1, -1), {"cross_learning": False}
        with torch.inference_mode():
            q, _ = pipeline.predict_quantiles(
                inputs, prediction_length=horizon, quantile_levels=[0.5], **opts
            )
        return q[0].flatten().cpu().numpy()

    return Forecaster(f"{repo}@{revision}", predict)
