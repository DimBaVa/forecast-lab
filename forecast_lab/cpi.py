"""Local CPI panel. The last row is a target only."""

import csv
import hashlib
import io
from pathlib import Path

import numpy as np

PANEL = Path(__file__).resolve().parents[1] / "data" / "cpi_panel.csv"
FEATURES = {
    "fx_usd_20d": "Курс доллара · изменение за 20 дней",
    "m2_yoy_pct": "Денежная масса М2 · г/г",
    "brent_mom": "Brent · м/м",
    "fao_mom": "Продовольственный индекс ФАО · м/м",
    "real_retail_yoy": "Розничный оборот · г/г",
}


def read_panel(features):
    if not PANEL.is_file():
        raise ValueError("Сначала выполните импорт ИПЦ из ноутбука.")
    if len(set(features)) != len(features) or set(features) - FEATURES.keys():
        raise ValueError("Проверьте список признаков.")
    raw = PANEL.read_bytes()
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    text = "timestamp,target\n" + "".join(f"{r['month']}-01,{r['y']}\n" for r in rows)
    # No window uses the final month as history.
    cov = {k: np.array([float(r[k]) for r in rows[:-1]]) for k in features}
    if any(not np.isfinite(v).all() for v in cov.values()):
        raise ValueError("В истории есть пропуски признаков.")
    return text, cov, hashlib.sha256(raw).hexdigest()
