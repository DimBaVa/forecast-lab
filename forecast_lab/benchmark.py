import csv
import hashlib
import io
import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from time import perf_counter

import numpy as np

from . import models
from .cpi import read_panel
from .provenance import provenance

EVAL = Path(__file__).resolve().parents[1] / "eval"


@dataclass(frozen=True)
class Settings:
    context: int = 60
    horizon: int = 3
    windows: int = 12
    period: int = 12

    def check(self, size):
        if not (
            1 <= self.horizon <= 64
            and 1 <= self.windows <= 20
            and 1 <= self.period <= 365
            and 2 * self.period <= self.context <= 2048
        ):
            raise ValueError(
                "Проверьте параметры. Контекст должен включать минимум два сезона."
            )
        needed = self.context + self.horizon * self.windows
        if size < needed:
            raise ValueError(f"Нужно минимум {needed} наблюдений, получено {size}.")


def parse_csv(text):
    try:
        return _parse_csv(text)
    except csv.Error:
        raise ValueError("Проверьте формат CSV и длину полей.") from None


def _parse_csv(text):
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    if reader.fieldnames != ["timestamp", "target"]:
        raise ValueError("Нужны два столбца: timestamp,target.")
    dates, values = [], []
    for row in reader:
        try:
            d = date.fromisoformat(row["timestamp"])
            y = float(row["target"])
            if None in row or not np.isfinite(y) or abs(y) > 1e15:
                raise ValueError
        except (ValueError, TypeError):
            raise ValueError(
                f"Проверьте дату и число в строке {reader.line_num}."
            ) from None
        if dates and d <= dates[-1]:
            raise ValueError("Даты должны идти по возрастанию без повторов.")
        dates.append(d)
        values.append(y)
    if not values:
        raise ValueError("В CSV нет наблюдений.")
    monthly = all(
        (b.year - a.year) * 12 + b.month - a.month == 1 and a.day == b.day
        for a, b in zip(dates, dates[1:])
    )
    if not monthly or dates[0].day != 1:
        raise ValueError("Нужно первое число каждого месяца без пропусков.")
    return [d.isoformat() for d in dates], np.array(values)


def verify_cases(dates, values, cfg):
    cases = [
        json.loads(line) for line in (EVAL / "cases.jsonl").read_text().splitlines()
    ]
    valid = [c for c in cases if c["category"] != "invalid"]
    invalid = [c for c in cases if c["category"] == "invalid"]
    if len(valid) != cfg.windows or len(invalid) != 3:
        raise ValueError("Состав eval v2 изменен.")
    for i, case in enumerate(valid):
        cut = len(values) - (cfg.windows - i) * cfg.horizon
        if (
            case["start"] != dates[cut - cfg.context]
            or case["end"] != dates[cut - 1]
            or case["expected"] != values[cut : cut + cfg.horizon].tolist()
        ):
            raise ValueError(f"Расхождение с eval v2 в {case['id']}.")
    for case in invalid:
        try:
            parse_csv(case["csv"])
        except ValueError:
            continue
        raise ValueError(f"Вход {case['id']} должен быть отклонен.")


def passes(mae, baseline):
    return bool(
        np.isfinite(mae) and np.isfinite(baseline) and 0 <= mae <= 0.90 * baseline
    )


def score(model, values, cfg, covariates=None):
    predictions, times = [], []
    for cut in range(len(values) - cfg.windows * cfg.horizon, len(values), cfg.horizon):
        history = values[cut - cfg.context : cut].copy()
        kwargs = {}
        if covariates:
            kwargs["covariates"] = {
                k: v[cut - cfg.context : cut].astype(np.float32)
                for k, v in covariates.items()
            }
        start = perf_counter()
        pred = np.asarray(model.predict(history, cfg.horizon, **kwargs), dtype=float)
        times.append((perf_counter() - start) * 1000)
        if pred.shape != (cfg.horizon,) or not np.isfinite(pred).all():
            raise ValueError("Модель вернула неполный или некорректный прогноз.")
        predictions.append(pred)
    pred = np.stack(predictions)
    errors = pred - values[-pred.size :].reshape(pred.shape)
    return dict(
        version=model.version,
        mae=float(np.abs(errors).mean()),
        rmse=float(np.sqrt(np.mean(errors**2))),
        mean_ms=float(np.mean(times)),
        window_mae=np.abs(errors).mean(axis=1).tolist(),
        prediction=pred.flatten().tolist(),
    )


def compare(
    names, cfg=Settings(), text=None, download=False, *, cpi=False, features=()
):
    cov, panel_hash = {}, None
    if cpi:
        if text is not None or "remote" in names:
            raise ValueError(
                "Панель ИПЦ доступна только локально и без отдельного CSV."
            )
        text, cov, panel_hash = read_panel(features)
    elif features:
        raise ValueError("Признаки доступны только для российского ИПЦ.")
    supported = {"chronos2", "chronos3", "mini"}
    if cov and not supported.intersection(names):
        raise ValueError("Выберите Chronos 2 или 3 для использования признаков.")
    demo = text is None
    if demo:
        text = (EVAL / "demo.csv").read_text()
    dates, values = parse_csv(text)
    cfg.check(len(values))
    official = demo and cfg == Settings()
    if official:
        if (
            hashlib.sha256(text.encode()).hexdigest()
            != "fa56dc6ba4306086c9986353dc57f7c3b990d2a47c0a45b0850b5cd65a4651ef"
            or hashlib.sha256((EVAL / "cases.jsonl").read_text().encode()).hexdigest()
            != "59afa40b0dbdf2f0fa36cb42cdc4d001c20ec3579794343ab39c4f6d0b767d39"
        ):
            raise ValueError("Изменились файлы контрольного набора v2.")
        verify_cases(dates, values, cfg)
    n = cfg.horizon * cfg.windows
    results = {}
    for name in dict.fromkeys(["seasonal", *names]):
        start = perf_counter()
        model = models.load(name, cfg.period, download=download)
        load_s = perf_counter() - start
        used = cov if name in supported else {}
        result = score(model, values, cfg, used)
        result["features"] = list(used)
        del model
        result["load_s"] = load_s
        if name != "seasonal" and official:
            result["passed"] = passes(result["mae"], results["seasonal"]["mae"])
        results[name] = result
    return dict(
        **provenance(any(n in models.CHRONOS or n == "hf" for n in names)),
        settings=asdict(cfg),
        panel_sha256=panel_hash,
        protocol="v2" if official else "custom",
        data_sha256=hashlib.sha256(text.encode()).hexdigest(),
        dates=dates[-n:],
        actual=values[-n:].tolist(),
        results=results,
    )
