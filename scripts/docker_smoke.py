"""Exercise a configuration rollout and rollback on isolated local containers."""

import csv
import json
import math
import statistics
import subprocess
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "forecast-lab:0.3.1"
VERSIONS = {"seasonal": "seasonal-naive-v1", "ridge": "ridge-trend-season-v1-alpha1"}


def docker(*args):
    return subprocess.check_output(
        ["docker", *args], stderr=subprocess.STDOUT, text=True, timeout=60
    ).strip()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check(client, model, history):
    for _ in range(90):
        try:
            if client.get("/health").json() == {"status": "ok"}:
                break
        except httpx.TransportError:
            pass
        time.sleep(0.5)
    else:
        raise RuntimeError("Service not ready")
    version = client.get("/version").raise_for_status().json()
    require(version["model"] == model, "Wrong configuration")
    require("Forecast Lab" in client.get("/").raise_for_status().text, "Missing UI")
    require(
        client.get("/demo").raise_for_status().json()["protocol"] == "v2",
        "Missing report",
    )
    registered = (
        client.post("/predict/release", json={"horizon": 3}).raise_for_status().json()
    )
    expected = json.loads((ROOT / "artifacts/registered-ridge.json").read_text())[
        "payload"
    ]
    require(
        all(
            registered[k] == version["registered"][k] == expected[k]
            for k in ("release_id", "run_id", "registry", "build_id")
        ),
        "Registry identity mismatch",
    )
    require(
        all(
            math.isclose(x, y, abs_tol=1e-10)
            for x, y in zip(registered["forecast"], expected["forecast"], strict=True)
        ),
        "Registry mismatch",
    )
    cpi = (
        client.post("/compare", json={"names": ["ridge"], "cpi": True})
        .raise_for_status()
        .json()
    )
    require(
        cpi["dates"][-1] == "2026-09-01" and cpi["build_id"] == version["build_id"],
        "CPI report mismatch",
    )
    calls = []
    for values in [history] * 3 + [[], ["PRIVATE_MARKER"] * 24]:
        response = client.post("/predict", json={"history": values, "horizon": 3})
        rid = response.headers["x-request-id"]
        require("PRIVATE_MARKER" not in response.text, "Input leaked in error")
        if values is history:
            body = response.raise_for_status().json()
            require(
                body["request_id"] == rid and body["version"] == VERSIONS[model],
                "Version or request mismatch",
            )
            pred = body["forecast"]
            require(
                len(pred) == 3 and all(map(math.isfinite, pred)), "Invalid forecast"
            )
            if model == "seasonal":
                require(pred == history[-12:-9], "Unexpected seasonal forecast")
            calls.append(dict(request_id=rid, status=200, forecast=pred))
        else:
            require(response.status_code == 422, "Bad input accepted")
            calls.append(dict(request_id=rid, status=422))
    require(
        calls[0]["forecast"] == calls[1]["forecast"] == calls[2]["forecast"],
        "Unstable forecast",
    )
    return dict(
        model=model,
        version=VERSIONS[model],
        api=version["version"],
        registered=registered,
        calls=calls,
    )


def exercise(image_id, model, history):
    cid = docker(
        "run",
        "-d",
        "--rm",
        "--memory=1g",
        "--cpus=1",
        "--read-only",
        "-p",
        "127.0.0.1::8000",
        "-e",
        f"FORECAST_MODEL={model}",
        image_id,
    )
    try:
        addr = docker("port", cid, "8000/tcp")
        with httpx.Client(
            base_url="http://" + addr, trust_env=False, timeout=4
        ) as client:
            result = check(client, model, history)
        logs = docker("logs", cid)
        require("PRIVATE_MARKER" not in logs, "Input leaked in logs")
        events = {}
        for line in logs.splitlines():
            if '{"request_id"' in line:
                event = json.loads(line[line.index("{") :])
                events[event["request_id"]] = event
        fixed = result["registered"]
        fixed_log = events[fixed["request_id"]]
        require(
            fixed_log["release"]["run_id"] == fixed["run_id"], "Missing release log"
        )
        fixed["log"] = fixed_log
        for call in result["calls"]:
            log = events[call["request_id"]]
            require(
                log["status"] == call["status"] and log["route"] == "/predict",
                "Log mismatch",
            )
            require(
                "history" not in log and "forecast" not in log, "Unexpected data in log"
            )
            call["log"] = log
        return result
    finally:
        subprocess.run(
            ["docker", "stop", "-t", "5", cid], stdout=subprocess.DEVNULL, timeout=20
        )


def main():
    image_id = docker("image", "inspect", "--format", "{{.Id}}", IMAGE)
    with (ROOT / "eval/demo.csv").open() as f:
        values = [float(row["target"]) for row in csv.DictReader(f)]
    history = values[-63:-3]
    runs = [exercise(image_id, m, history) for m in ("seasonal", "ridge", "seasonal")]
    old, new, restored = [run["calls"][0]["forecast"] for run in runs]
    reference = json.loads((ROOT / "artifacts/inflation-v2.json").read_text())
    for model, forecast in (("seasonal", old), ("ridge", new)):
        expected = reference["results"][model]["prediction"][-3:]
        require(
            all(
                math.isclose(x, y, abs_tol=1e-6)
                for x, y in zip(forecast, expected, strict=True)
            ),
            "Forecast disagrees with evaluation",
        )
    require(old == restored and old != new, "Rollback failed")
    logs = [c["log"] for run in runs for c in run["calls"]]
    require(len({e["request_id"] for e in logs}) == len(logs), "Duplicate request ID")
    times = sorted(e["ms"] for e in logs if e["status"] == 200)
    stats = dict(
        requests=len(logs),
        valid=len(times),
        expected_422=sum(e["status"] == 422 for e in logs),
        median_ms=statistics.median(times),
        max_ms=max(times),
    )
    report = dict(
        image=IMAGE,
        image_id=image_id,
        history="eval/demo.csv [-63:-3]",
        runs=runs,
        rollback_verified=True,
        summary=stats,
    )
    out = ROOT / "local/docker-smoke.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(stats, old, new, restored)


if __name__ == "__main__":
    main()
