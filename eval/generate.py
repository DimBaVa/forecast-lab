"""Generate monthly inflation in percent. All values are fictional."""

import csv
import json
from pathlib import Path
from random import Random

ROOT = Path(__file__).parent
CONTEXT, HORIZON, WINDOWS = 60, 3, 12


def generate():
    rng = Random(42)
    rows = []
    level = 0.38
    for i in range(CONTEXT + WINDOWS * HORIZON):
        season = [
            0.31,
            0.15,
            0.10,
            0.06,
            0,
            -0.07,
            -0.17,
            -0.31,
            -0.16,
            0.03,
            0.12,
            0.21,
        ][i % 12]
        level = 0.92 * level + 0.08 * (0.38 if i < 81 else 0.74) + rng.gauss(0, 0.045)
        shock = {69: 0.94, 70: 0.37}.get(i, 0)
        y = round(level + season + shock + rng.gauss(0, 0.08), 2)
        rows.append((f"{2018 + i // 12}-{i % 12 + 1:02}-01", y))

    with (ROOT / "demo.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["timestamp", "target"])
        writer.writerows(rows)

    with (ROOT / "cases.jsonl").open("w") as f:
        for i in range(WINDOWS):
            cut = CONTEXT + HORIZON * i
            case = dict(
                id=f"W{i + 1:02}",
                category={3: "shock", 7: "level_shift"}.get(i, "regular"),
                start=rows[cut - CONTEXT][0],
                end=rows[cut - 1][0],
                expected=[y for _, y in rows[cut : cut + HORIZON]],
            )
            print(json.dumps(case), file=f)
        for i, bad in enumerate(["", "2025-01-01,NaN", "2025-01-01,1\n2025-01-01,2"]):
            print(
                json.dumps(
                    dict(
                        id=f"E{i + 1:02}",
                        category="invalid",
                        csv="timestamp,target\n" + bad,
                        expected="reject",
                    )
                ),
                file=f,
            )


if __name__ == "__main__":
    generate()
