"""Manual Airflow DAG. Run the ML dependencies in their own environment."""

import hashlib
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.python import PythonOperator

ROOT = Path(__file__).resolve().parents[1]


def task(step, dag_run, params):
    run = hashlib.sha256(dag_run.run_id.encode()).hexdigest()
    subprocess.run(
        [
            str(ROOT / ".venv/bin/python"),
            "-m",
            "forecast_lab.pipeline",
            "--candidate",
            params["candidate"],
            "--step",
            step,
            "--run",
            run,
        ],
        cwd=ROOT,
        check=True,
    )


with DAG(
    "forecast_release",
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    params={"candidate": Param("ridge", enum=["ridge", "last"])},
) as dag:
    prepare, evaluate, validate, publish = [
        PythonOperator(task_id=step, python_callable=task, op_kwargs={"step": step})
        for step in ("prepare", "evaluate", "validate", "publish")
    ]
    prepare >> evaluate >> validate >> publish
