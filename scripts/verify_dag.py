"""Run three local DAG tests and record observed Airflow task states."""

import hashlib
import json
from pathlib import Path

import airflow
from airflow.models import DagBag

root = Path(__file__).resolve().parents[1]
store = root / "local/pipeline"
bag = DagBag(dag_folder=str(root / "dags"), include_examples=False)
if bag.import_errors:
    raise RuntimeError(bag.import_errors)
dag = bag.dags["forecast_release"]
steps = ["prepare", "evaluate", "validate", "publish"]
edges = {t.task_id: sorted(t.downstream_task_ids) for t in dag.tasks}
if edges != {step: steps[i + 1 : i + 2] for i, step in enumerate(steps)}:
    raise RuntimeError(edges)
summary = dict(airflow=airflow.__version__, dag=dag.dag_id, dependencies=edges, runs=[])


def releases():
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (store / "releases").glob("*.json")
    }


for index, candidate in enumerate(["ridge", "last", "ridge"]):
    before = releases()
    dr = dag.test(run_conf={"candidate": candidate})
    work = store / "runs" / hashlib.sha256(dr.run_id.encode()).hexdigest()
    states = {ti.task_id: ti.state for ti in dr.get_task_instances()}
    success = candidate == "ridge"
    expected = (
        ["success"] * 4
        if success
        else ["success", "success", "failed", "upstream_failed"]
    )
    if [states[k] for k in steps] != expected or dr.state != (
        "success" if success else "failed"
    ):
        raise RuntimeError(states)
    gate = json.loads((work / "validation.json").read_text())
    receipt = work / "published.json"
    if receipt.exists() != success or gate["passed"] != success:
        raise RuntimeError("Gate and release disagree")
    publication = json.loads(receipt.read_text()) if success else None
    if success and releases().get(publication["release"]) != publication["sha256"]:
        raise RuntimeError("Missing or damaged release")
    if index and releases() != before:
        raise RuntimeError("Blocked or repeated run changed releases")
    if index == 2 and publication != summary["runs"][0]["publication"]:
        raise RuntimeError("Repeat mismatch")
    summary["runs"].append(
        dict(
            id=dr.run_id,
            candidate=candidate,
            state=dr.state,
            tasks=states,
            validation=gate,
            publication=publication,
            build_id=json.loads((work / "inputs.json").read_text())["build_id"],
            commit=json.loads((work / "inputs.json").read_text())["commit"],
        )
    )
text = json.dumps(summary, indent=2) + "\n"
(store / "airflow-proof.json").write_text(text)
print(text)
