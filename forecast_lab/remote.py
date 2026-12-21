"""One fixed forecast endpoint per process. No URLs or secrets from CSV/UI."""

import os
from urllib.parse import urlsplit

import httpx
import numpy as np


def remote_predictor():
    url = os.getenv("FORECAST_API_URL", "")
    parsed = urlsplit(url)
    if (
        not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Укажите FORECAST_API_URL без ключей и параметров.")
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    ):
        raise ValueError("Для внешнего API требуется HTTPS.")
    token = os.getenv("FORECAST_API_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    expected = os.getenv("FORECAST_API_VERSION", "")
    if not expected:
        raise ValueError("Задайте ожидаемую версию модели FORECAST_API_VERSION.")

    def predict(history, horizon):
        try:
            response = httpx.post(
                url,
                json={"history": history.tolist(), "horizon": horizon},
                headers=headers,
                timeout=30,
                follow_redirects=False,
            )
            response.raise_for_status()
            body = response.json()
            if body["version"] != expected:
                raise ValueError
            result = np.asarray(body["forecast"], dtype=float)
            if result.shape != (horizon,) or not np.isfinite(result).all():
                raise ValueError
            return result
        except httpx.TimeoutException:
            raise ValueError("API прогноза не ответил вовремя.") from None
        except (httpx.HTTPError, ValueError, TypeError, KeyError, OverflowError):
            raise ValueError(
                "Ошибка API. Проверьте доступ, версию модели и формат ответа."
            ) from None

    return expected, predict
