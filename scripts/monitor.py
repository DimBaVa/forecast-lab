"""Replay a quarterly quality alert from saved out-of-sample forecasts."""

import argparse
import json
from datetime import date
from math import isfinite
from pathlib import Path
from statistics import mean


def replay(report, candidate):
    dates, actual = report["dates"], report["actual"]
    control = report["results"]["seasonal"]["prediction"]
    prediction = report["results"][candidate]["prediction"]
    if not dates or len(dates) % 3 or report["settings"]["horizon"] != 3:
        raise ValueError("Expected complete three-month windows")
    months = [date.fromisoformat(d) for d in dates]
    if months[0].month not in (1, 4, 7, 10) or any(
        (b.year - a.year) * 12 + b.month - a.month != 1
        for a, b in zip(months, months[1:])
    ):
        raise ValueError("Expected consecutive calendar quarters")
    for series in (actual, control, prediction):
        if len(series) != len(dates) or not all(map(isfinite, series)):
            raise ValueError("Incomplete or non-finite data")
    streak = 0
    rows = []
    for i in range(0, len(dates), 3):

        def error(values):
            return mean(abs(values[j] - actual[j]) for j in range(i, i + 3))

        mae, base = error(prediction), error(control)
        streak = streak + 1 if mae > base else 0
        rows.append(
            dict(
                through=dates[i + 2][:7],
                mae=mae,
                seasonal_mae=base,
                consecutive_losses=streak,
                alert=streak >= 2,
            )
        )
    return dict(
        candidate=candidate,
        version=report["results"][candidate]["version"],
        rule="MAE > seasonal for two consecutive quarters",
        quarters=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--candidate", default="ridge")
    args = parser.parse_args()
    print(
        json.dumps(
            replay(json.loads(args.report.read_text()), args.candidate), indent=2
        )
    )
