#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export AIRFLOW_HOME="$PWD/local/airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__EXECUTOR=SequentialExecutor
export AIRFLOW__DATABASE__SQL_ALCHEMY_CONN="sqlite:///$AIRFLOW_HOME/airflow.db"
export AIRFLOW__LOGGING__BASE_LOG_FOLDER="$AIRFLOW_HOME/logs"
if [ "${1:-}" = verify ]; then
    .venv-airflow/bin/airflow db migrate
    exec .venv-airflow/bin/python scripts/verify_dag.py
fi
exec .venv-airflow/bin/airflow "$@"
