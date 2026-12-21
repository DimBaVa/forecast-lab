"""One CLI for local runs and individual Airflow tasks."""

import argparse
import hashlib
import json
import platform
import re
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from .benchmark import EVAL, Settings, compare, parse_csv, passes, verify_cases
from .models import fit_ridge
from .provenance import provenance

ROOT = EVAL.parent
STORE = ROOT / "local/pipeline"
STEPS = ("prepare", "evaluate", "validate", "publish")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, data):
    raw = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        tmp.write(raw)
    Path(tmp.name).replace(path)


def inputs(candidate):
    if candidate not in {"ridge", "last"}:
        raise ValueError("Unsupported candidate")
    paths = [
        EVAL / "demo.csv",
        EVAL / "cases.jsonl",
        ROOT / "requirements.txt",
        *sorted((ROOT / "forecast_lab").glob("*.py")),
    ]
    return dict(
        candidate=candidate,
        protocol="v2",
        settings=asdict(Settings()),
        **provenance(),
        files={str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in paths},
        python=platform.python_version(),
        packages={p: version(p) for p in ("scikit-learn", "numpy", "scipy")},
    )


def validate_report(report, candidate):
    # Rebuild both forecasts from the pinned inputs, independently of saved scores.
    expected = compare([candidate])
    try:
        for name in ("seasonal", candidate):
            current = report["results"][name]
            for field in ("mean_ms", "load_s"):
                value = current[field]
                if type(value) not in (int, float) or not 0 <= value < float("inf"):
                    raise ValueError("Invalid timing")
                expected["results"][name][field] = value
        if json.dumps(report, sort_keys=True, allow_nan=False) != json.dumps(
            expected, sort_keys=True, allow_nan=False
        ):
            raise ValueError("Evaluation differs from replay of the pinned inputs")
    except (TypeError, KeyError) as exc:
        raise ValueError("Incomplete evaluation") from exc
    return expected["results"]


def execute(step, candidate, run, store=STORE):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", run):
        raise ValueError("Invalid run id")
    work = store / "runs" / run
    manifest = inputs(candidate)
    key = digest(json.dumps(manifest, sort_keys=True).encode())
    source = work / "inputs.json"
    evaluation = work / "evaluation.json"
    verdict = work / "validation.json"
    if step == "prepare":
        if source.exists() and json.loads(source.read_text()) != manifest:
            raise ValueError("Run id already belongs to different inputs")
        dates, values = parse_csv((EVAL / "demo.csv").read_text())
        verify_cases(dates, values, Settings())
        write(source, manifest)
        return source
    if json.loads(source.read_text()) != manifest:
        raise ValueError("Inputs changed after prepare")
    if step == "evaluate":
        report = compare([candidate])
        write(evaluation, report)
        return evaluation
    raw = evaluation.read_bytes()
    report = json.loads(raw)
    results = validate_report(report, candidate)
    row = results[candidate]
    ok = (
        report["protocol"] == "v2"
        and report["settings"] == manifest["settings"]
        and row["passed"]
        and passes(row["mae"], results["seasonal"]["mae"])
    )
    decision = dict(
        passed=ok,
        inputs=key,
        evaluation=digest(raw),
        mae=row["mae"],
        threshold=0.9 * results["seasonal"]["mae"],
    )
    if step == "validate":
        write(verdict, decision)
        if not ok:
            raise ValueError(
                f"Gate blocked {candidate}: {row['mae']:.6f} > {decision['threshold']:.6f}"
            )
        return verdict
    if step != "publish" or not ok or json.loads(verdict.read_text()) != decision:
        raise ValueError("Missing or stale validation")
    cfg = Settings()
    _, values = parse_csv((EVAL / "demo.csv").read_text())
    history = values[-cfg.context :]
    if candidate == "ridge":
        model, x = fit_ridge(history, cfg.horizon, cfg.period)
        weights = dict(
            coefficients=model.coef_.tolist(), intercept=float(model.intercept_)
        )
        forecast = model.predict(x).tolist()
    else:
        weights = dict(last=float(history[-1]))
        forecast = [float(history[-1])] * cfg.horizon
    release = store / "releases" / f"{key}.json"
    artifact = dict(
        manifest=manifest,
        version=row["version"],
        weights=weights,
        forecast=forecast,
        mae=row["mae"],
        threshold=decision["threshold"],
    )
    if release.exists():
        if json.loads(release.read_text()) != artifact:
            raise ValueError("Conflicting release")
    else:
        write(release, artifact)
    write(
        work / "published.json",
        dict(release=release.name, sha256=digest(release.read_bytes())),
    )
    return release


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", choices=["ridge", "last"], default="ridge")
    parser.add_argument("--step", choices=STEPS)
    parser.add_argument("--run")
    args = parser.parse_args()
    if args.step and not args.run:
        parser.error("--step requires --run")
    run = args.run or uuid4().hex
    for step in [args.step] if args.step else STEPS:
        try:
            print(step, execute(step, args.candidate, run).relative_to(ROOT))
        except (ValueError, OSError) as exc:
            raise SystemExit(str(exc)) from None
