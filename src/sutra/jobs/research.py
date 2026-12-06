"""The experiment and evaluate jobs: load a slice, reuse or record one MLflow run, write its outputs.

The run is validated before any table is read, and its inputs and the module's own check before
the MLflow run starts (sutra/research_run.py). An identical FINISHED run with the same fingerprint
tag is reused unless --force. Otherwise the run logs its parameters, the input table versions as
MLflow datasets, and its metrics; its outputs are appended under the MLflow run ID only after the
method returns, and the run ends FINISHED only after they are written. A failure deletes any rows
already written for the run, records the error and the spend, and ends the run FAILED.
"""

import argparse
import json
import math
import re
import traceback
import uuid
from datetime import UTC, datetime

from .. import lake, research_run
from ..embedder import open_embedder
from .common import spark

# Silver, enrichment and gold tables a run reads for its slice's editions.
INPUTS = ("silver.editions", "silver.units", "enrichment.parses", "enrichment.translations", "gold.witness_alignments")
# Output tables by role: research.<output> for discovery, evaluation.judgments for evaluation.
TARGETS = {"discovery": {t: f"research.{t}" for t in research_run.WRITES["discovery"]},
           "evaluation": {"judgments": "evaluation.judgments"}}


def flag(value):
    return str(value).strip().lower() in ("1", "true", "yes")


def arguments(role):
    parser = argparse.ArgumentParser(description=f"Sutra {role} run")
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--module", required=True)
    parser.add_argument("--slice", required=True)
    parser.add_argument("--params", default="{}", help="JSON object of parameter overrides")
    parser.add_argument("--max-usd", type=float, default=0.0, help="Limit on paid embedding of missing texts")
    parser.add_argument("--force", type=flag, default=False)
    parser.add_argument("--holdout", type=flag, default=False)
    parser.add_argument("--mlflow-experiment", required=True, help="Workspace path of the MLflow experiment")
    parser.add_argument("--job-run-id", type=int)
    args = parser.parse_args()
    try:
        args.params = json.loads(args.params or "{}")
    except json.JSONDecodeError as error:
        parser.error(f"--params is not JSON: {error}")
    return args


def version(session, table):
    return int(session.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first()["version"])


def rows(frame):
    return [r.asDict(recursive=True) for r in frame.collect()]


def load_inputs(session, catalog, editions):
    """The slice's rows at pinned table versions, and those versions by table."""
    versions = {t: version(session, f"{catalog}.{t}") for t in INPUTS}

    def table(name):
        return session.read.option("versionAsOf", versions[name]).table(f"{catalog}.{name}")

    def of(name, column="edition_id"):
        # Spark Connect resolves a column only against the DataFrame it came from.
        frame = table(name)
        return rows(frame.where(frame[column].isin(list(editions))))

    edition_rows = {r["id"]: r for r in of("silver.editions", "id")}
    units = {}
    for u in sorted(of("silver.units"), key=lambda u: (u["edition_id"], u["pos"])):
        units.setdefault(u["edition_id"], []).append(u)
    parses = {}
    for p in sorted(of("enrichment.parses"), key=lambda p: p["parsed_at"]):
        parses[p["edition_id"]] = {**p, **{k: json.loads(p[k]) for k in ("chains", "mentions", "events")}}
    current = {e: {u["id"]: u["input_sha"] for u in us} for e, us in units.items()}
    # One translation per unit of its current text, chosen as the linguistics task chooses
    # (sutra/linguistics.py layer): the latest session's, and of one day's, the first translator by name.
    chosen = {}
    for t in of("enrichment.translations"):
        if current.get(t["edition_id"], {}).get(t["unit_id"]) == t["input_sha"]:
            key = (-t["translated_on"].toordinal(), t["translator"])
            if t["unit_id"] not in chosen or key < chosen[t["unit_id"]][0]:
                chosen[t["unit_id"]] = (key, t["edition_id"], t["text"])
    translations = {}
    for unit, (_, edition, text) in chosen.items():
        translations.setdefault(edition, {})[unit] = text
    # Witness pairs of the slice's alignment keys whose two units are both in the slice.
    keys = sorted({e["alignment_key"] for e in edition_rows.values() if e["alignment_key"]})
    in_slice = {u for us in current.values() for u in us}
    witnesses = table("gold.witness_alignments")
    alignments = sorted((a["src"], a["dst"]) for a in (rows(witnesses.where(witnesses["alignment_key"].isin(keys)))
                                                       if keys else [])
                        if a["src"] in in_slice and a["dst"] in in_slice)
    return research_run.Inputs(edition_rows, units, parses, translations, alignments), versions


def load_evaluation(session, catalog, inputs, versions, run):
    """Judgments and the results of the named discovery run, for an evaluation."""
    versions["evaluation.judgments"] = version(session, f"{catalog}.evaluation.judgments")
    judgments = session.read.option("versionAsOf", versions["evaluation.judgments"]).table(
        f"{catalog}.evaluation.judgments")
    inputs.judgments = sorted(rows(judgments), key=lambda j: (j["at"], j["id"]))
    if isinstance(run, str) and run:
        found = {}
        for name in ("alignments", "compositions", "candidates"):
            versions[f"research.{name}"] = version(session, f"{catalog}.research.{name}")
            frame = session.read.option("versionAsOf", versions[f"research.{name}"]).table(f"{catalog}.research.{name}")
            found[name] = rows(frame.where(frame["mlflow_run_id"] == run))
        if any(found.values()):
            inputs.results[run] = research_run.ranked_results(found["alignments"], found["compositions"],
                                                              found["candidates"])


def coerce(session, catalog, table, records):
    """Values typed as the table's columns: integers for integer columns, floats for doubles."""
    kinds = {f.name: f.dataType.typeName() for f in session.table(f"{catalog}.{table}").schema.fields}
    out = []
    for r in records:
        row = dict(r)
        for name, value in row.items():
            if value is None:
                continue
            if kinds.get(name) in ("integer", "long"):
                row[name] = int(value)
            elif kinds.get(name) == "double":
                row[name] = float(value)
        out.append(row)
    return out


def write(session, catalog, role, run_id, outputs, written):
    """Append the run's rows to their tables; `written` collects the tables touched."""
    now = datetime.now(UTC)
    for output, records in outputs.items():
        table = TARGETS[role][output]
        if role == "evaluation":
            records = [{**r, "id": str(uuid.uuid4()), "mlflow_run_id": run_id, "at": now} for r in records]
        else:
            records = [{**r, "mlflow_run_id": run_id} for r in records]
        written.append(table)
        frame = lake.frame(session, catalog, table, coerce(session, catalog, table, records))
        frame.write.format("delta").mode("append").saveAsTable(f"{catalog}.{table}")


def discard(session, catalog, run_id, written):
    for table in dict.fromkeys(written):
        session.sql(f"DELETE FROM {catalog}.{table} WHERE mlflow_run_id = '{run_id}'")


def numeric(metrics, prefix=""):
    """Finite numeric leaves of nested metrics, under MLflow-safe names."""
    out = {}
    for key, value in metrics.items():
        name = re.sub(r"[^\w\-. /]", "_", f"{prefix}{key}")
        if isinstance(value, dict):
            out.update(numeric(value, f"{name}/"))
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            out[name] = float(value)
    return out


def main(role):
    import mlflow

    args = arguments(role)
    plan = research_run.plan(args.module, args.slice, args.params, role=role, holdout=args.holdout)
    session = spark()
    inputs, versions = load_inputs(session, args.catalog, plan.slice.editions)
    if role == "evaluation":
        load_evaluation(session, args.catalog, inputs, versions, plan.params.get("run"))
    embedder = open_embedder(session, args.catalog, args.max_usd, args.job_run_id) if plan.uses_model else None
    ctx = research_run.context(plan, inputs, embedder)
    fingerprint, record = research_run.fingerprint(plan, inputs)

    experiment = mlflow.set_experiment(args.mlflow_experiment)
    if not args.force:
        found = mlflow.search_runs(experiment_ids=[experiment.experiment_id], max_results=1, output_format="list",
                                   filter_string=f"tags.sutra_fingerprint = '{fingerprint}' "
                                                 "AND attributes.status = 'FINISHED'")
        if found:
            print(f"reused MLflow run {found[0].info.run_id}: an identical run finished", flush=True)
            return

    tags = {"sutra_fingerprint": fingerprint, "sutra_module": plan.name, "sutra_experiment": plan.module.EXPERIMENT,
            "sutra_role": role, "sutra_slice": plan.slice.name, "sutra_slice_role": plan.slice.role,
            "sutra_job_run_id": str(args.job_run_id or "")}
    run = mlflow.start_run(run_name=f"{plan.module.EXPERIMENT} {plan.name} on {plan.slice.name}", tags=tags)
    run_id, written = run.info.run_id, []
    print(f"MLflow run {run_id}", flush=True)
    try:
        mlflow.log_params({k: json.dumps(v, ensure_ascii=False)[:6000] for k, v in plan.params.items()})
        mlflow.log_dict(plan.params, "params.json")
        mlflow.log_dict(record, "inputs.json")
        for table, v in versions.items():
            mlflow.log_input(mlflow.data.load_delta(table_name=f"{args.catalog}.{table}", version=v), context="input")
        outputs, stats = research_run.execute(plan, ctx)
        mlflow.log_dict(stats, "stats.json")
        if values := numeric(stats["metrics"]):
            mlflow.log_metrics(values)
        write(session, args.catalog, role, run_id, outputs, written)
        mlflow.log_metric("spend_usd", embedder.budget.spent if embedder else 0.0)
        mlflow.end_run("FINISHED")
    except BaseException as error:
        try:
            discard(session, args.catalog, run_id, written)
        finally:
            mlflow.set_tag("sutra_error", f"{type(error).__name__}: {error}"[:5000])
            mlflow.log_text(traceback.format_exc(), "error.txt")
            mlflow.log_metric("spend_usd", embedder.budget.spent if embedder else 0.0)
            mlflow.end_run("FAILED")
        raise
    print(f"recorded {stats['counts']} under MLflow run {run_id}", flush=True)
