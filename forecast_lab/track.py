"""Log local evaluations. Only a passing demo Ridge can enter the registry."""

import argparse
import json
import os
import platform
from importlib.metadata import version

os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
import mlflow
import numpy as np
from mlflow.models import infer_signature
from sklearn.linear_model import Ridge

from .benchmark import EVAL, Settings, compare
from .cpi import FEATURES
from .models import ridge_features
from .pipeline import STEPS, digest, execute, write
from .release import checksum


def register_ridge(rid, cfg, report, local):
    for step in STEPS:
        artifact = execute(step, "ridge", rid)
    published = json.loads(artifact.read_text())
    release_id = digest(artifact.read_bytes())
    mlflow.set_tag("release_id", release_id)
    mlflow.log_artifact(str(artifact))
    model = Ridge(alpha=1.0, solver="lsqr", tol=1e-10)
    model.coef_ = np.asarray(published["weights"]["coefficients"])
    model.intercept_ = published["weights"]["intercept"]
    model.n_features_in_ = len(model.coef_)
    x = ridge_features(cfg.context, cfg.horizon, cfg.period)
    expected = np.array(published["forecast"])
    np.testing.assert_allclose(model.predict(x), expected)
    info = mlflow.sklearn.log_model(
        model,
        name="ridge",
        signature=infer_signature(x, expected),
        pip_requirements=[
            f"{p}=={version(p)}"
            for p in ("scikit-learn", "numpy", "scipy", "cloudpickle")
        ],
    )
    registered = mlflow.register_model(info.model_uri, "ForecastLabDemoRidge")
    uri = f"models:/{registered.name}/{registered.version}"
    restored = mlflow.sklearn.load_model(uri)
    np.testing.assert_allclose(restored.predict(x), expected)
    mlflow.log_dict(
        dict(input=x.tolist(), forecast=expected.tolist()), "roundtrip.json"
    )
    payload = dict(
        run_id=rid,
        registry=uri,
        release_id=release_id,
        build_id=report["build_id"],
        version=published["version"],
        through=report["dates"][-1],
        data_sha256=report["data_sha256"],
        input=x.tolist(),
        forecast=restored.predict(x).tolist(),
        weights=dict(
            coefficients=restored.coef_.tolist(),
            intercept=float(restored.intercept_),
        ),
    )
    export = dict(payload=payload, sha256=checksum(payload))
    mlflow.log_dict(export, "registered-ridge.json")
    write(local / "registered-ridge.json", export)
    return dict(registry=uri, release_id=release_id)


def run(cpi):
    root = EVAL.parent
    local = root / "local"
    local.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{local / 'tracking.db'}")
    experiment = "CPI-RU-history-v1" if cpi else "Forecast-Lab-v2"
    mlflow.set_experiment(experiment)
    cfg = Settings()
    report = compare(
        ["chronos2", "chronos3"] if cpi else ["ridge", "last"],
        cfg,
        cpi=cpi,
        features=list(FEATURES) if cpi else [],
    )
    packages = ["mlflow", "numpy", "scipy", "scikit-learn"]
    if cpi:
        packages += ["chronos-forecasting", "torch", "transformers"]
    commit = report["commit"] or report["build_id"]
    summary = dict(
        experiment=experiment,
        commit=report["commit"],
        build_id=report["build_id"],
        runs={},
    )
    for name, row in report["results"].items():
        with mlflow.start_run(run_name=name) as active:
            rid = active.info.run_id
            mlflow.set_tags(
                {
                    "code_commit": commit,
                    "eval": experiment,
                    "data_sha256": report["data_sha256"],
                    "gate": str(row.get("passed", "n/a")),
                }
            )
            mlflow.log_params(
                {
                    **report["settings"],
                    "model": row["version"],
                    "features": row["features"],
                    "python": platform.python_version(),
                    "device": "cpu",
                    "seed": 42,
                    "command": "python -m forecast_lab.track"
                    + (" --cpi" if cpi else ""),
                    **{p: version(p) for p in packages},
                }
            )
            mlflow.log_metrics(
                {k: row[k] for k in ("mae", "rmse", "mean_ms", "load_s")}
            )
            mlflow.log_dict({**report, "results": {name: row}}, "evaluation.json")
            summary["runs"][name] = {
                "id": rid,
                "mae": row["mae"],
                "gate": row.get("passed"),
            }
            if name == "ridge" and row["passed"] and not cpi:
                summary.update(register_ridge(rid, cfg, report, local))
    print(json.dumps(summary, indent=2))
    (local / f"{experiment}.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpi", action="store_true")
    run(parser.parse_args().cpi)
