"""Publish experiment results to Delta and track their runs in workspace MLflow."""

import hashlib
import json
import math
import os
import re
from datetime import datetime

import pyarrow as pa
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound, ResourceAlreadyExists
from databricks.sdk.service.catalog import ColumnInfo, ColumnTypeName, DataSourceFormat, PathOperation, TableType
from databricks.sdk.service.ml import Metric, Param, RunTag, UpdateRunStatus
from deltalake import DeltaTable, write_deltalake
from deltalake.exceptions import TableNotFoundError

from .recording import ContractError, OUTPUTS, composition_key, outputs


SCHEMA = pa.schema([
    ("run_key", pa.string()), ("local_run", pa.int64()), ("scope", pa.string()),
    ("fingerprint", pa.string()), ("started", pa.string()), ("finished", pa.string()),
    ("output_digest", pa.string()), ("params", pa.string()), ("inputs", pa.string()),
    ("stats", pa.string()), ("results", pa.string()),
])


def from_environment():
    experiment = os.environ.get("SUTRA_MLFLOW_EXPERIMENT_ID")
    uri = os.environ.get("SUTRA_EXPERIMENT_DELTA_URI")
    table = os.environ.get("SUTRA_EXPERIMENT_TABLE")
    if not any((experiment, uri, table)):
        return None
    if not all((experiment, uri, table)):
        raise ValueError("Set SUTRA_MLFLOW_EXPERIMENT_ID, SUTRA_EXPERIMENT_DELTA_URI and SUTRA_EXPERIMENT_TABLE together")
    return ExperimentStore(WorkspaceClient(), experiment, uri, table)


def json_value(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def milliseconds(value):
    return int(datetime.fromisoformat(value).timestamp() * 1000)


def storage_options(client, uri, operation):
    credentials = client.temporary_path_credentials.generate_temporary_path_credentials(uri, operation).aws_temp_credentials
    return {"AWS_ACCESS_KEY_ID": credentials.access_key_id,
            "AWS_SECRET_ACCESS_KEY": credentials.secret_access_key,
            "AWS_SESSION_TOKEN": credentials.session_token, "AWS_REGION": "us-west-2"}


def metric_values(metrics, prefix=()):
    for key, value in metrics.items():
        # Keep nesting and punctuation distinguishable within MLflow's key alphabet.
        path = (*prefix, re.sub(r"[^A-Za-z0-9_. -]|_(?=x)", lambda m: f"_x{ord(m[0]):x}_", key))
        if isinstance(value, dict):
            yield from metric_values(value, path)
        elif isinstance(value, (int, float)) and math.isfinite(value):
            name = "/".join(path)
            if len(name) > 250:
                name = name[:185] + "_" + hashlib.sha256(name.encode()).hexdigest()
            yield name, float(value)


def register_delta(client, table, uri, options=None):
    try:
        existing = client.tables.get(table)
    except NotFound:
        catalog, schema, name = table.split(".")
        fields = json.loads(DeltaTable(uri, storage_options=options).schema().to_json())["fields"]
        types = {"long": (ColumnTypeName.LONG, "bigint"), "string": (ColumnTypeName.STRING, "string"),
                 "double": (ColumnTypeName.DOUBLE, "double"), "binary": (ColumnTypeName.BINARY, "binary")}
        columns = [ColumnInfo(name=field["name"], position=position, nullable=field["nullable"],
                              type_name=types[field["type"]][0], type_text=types[field["type"]][1],
                              type_json=json_value(field)) for position, field in enumerate(fields)]
        try:
            return client.tables.create(name, catalog, schema, TableType.EXTERNAL, DataSourceFormat.DELTA,
                                        uri, columns=columns)
        except ResourceAlreadyExists:
            existing = client.tables.get(table)
    if existing.storage_location.rstrip("/") != uri.rstrip("/"):
        raise ValueError(f"Unity Catalog table {table} points to a different Delta location")
    return existing


class ExperimentStore:
    def __init__(self, client, experiment, uri, table, options=None):
        self.client = client
        self.experiment = experiment
        self.uri = uri
        self.table = table
        self.options = options

    def rows(self, filters):
        try:
            table = DeltaTable(self.uri, storage_options=self.options)
        except TableNotFoundError:
            return []
        return table.to_pyarrow_table(filters=filters, engine="datafusion").to_pylist()

    def get(self, key):
        rows = self.rows([("run_key", "=", key)])
        if not rows:
            raise ContractError(f"No Databricks experiment run {key}")
        return rows[0]

    def reuse(self, fingerprint):
        rows = self.rows([("fingerprint", "=", fingerprint), ("output_digest", "!=", None)])
        if rows:
            row = max(rows, key=lambda row: row["started"])
            self.sync(row)
            return row["run_key"]
        return None

    def ranked_results(self, key):
        row = self.get(key)
        if row["output_digest"] is None:
            raise ContractError(f"Databricks experiment run {key} did not finish successfully")
        recorded = json.loads(row["results"])

        def rows(name):
            columns = OUTPUTS[name].split(",")
            return [dict(zip(columns, values)) for values in recorded[name]]

        alignments = rows("alignments")
        if alignments:
            members = {}
            for member in sorted(rows("composition_members"), key=lambda member: member["pos"]):
                members.setdefault(member["composition"], []).append(member["unit"])
            keys = {c["id"]: composition_key(c["edition_id"], members[c["id"]]) for c in rows("compositions")}
            return [(f"{keys[a['left_composition']]}~{keys[a['right_composition']]}", a["normalized"])
                    for a in sorted(alignments, key=lambda a: a["normalized"], reverse=True)]
        candidates = sorted(rows("candidates"), key=lambda c: (c["rank"], c["query"], c["ranking"]))
        return [(f"{c['query']}~{c['target']}", json.loads(c["scores"]).get("fused", -c["rank"])) for c in candidates]

    def publish(self, db, run_id, recorded=None):
        run = db.execute("SELECT * FROM runs WHERE id=? AND stage='experiment'", (run_id,)).fetchone()
        key = hashlib.sha256(json_value([run["fingerprint"], run["started"], run_id]).encode()).hexdigest()
        existing = self.rows([("run_key", "=", key)])
        if existing:
            row = existing[0]
        else:
            row = {
                "run_key": key, "local_run": run_id, "scope": run["scope"], "fingerprint": run["fingerprint"],
                "started": run["started"], "finished": run["finished"], "output_digest": run["output"],
                "params": run["params"], "inputs": run["inputs"], "stats": run["stats"],
                "results": json_value(outputs(db, run_id) if recorded is None else recorded),
            }
            write_deltalake(self.uri, pa.Table.from_pylist([row], schema=SCHEMA), mode="overwrite",
                            predicate=f"run_key = '{key}'", storage_options=self.options)
        self.sync(row)
        return key

    def sync(self, row):
        register_delta(self.client, self.table, self.uri, self.options)
        self.track(row, row["run_key"])

    def track(self, run, key):
        api = self.client.experiments
        existing = next(api.search_runs(experiment_ids=[self.experiment],
                                        filter=f"tags.sutra_run_key = '{key}'"), None)
        if existing and existing.info.status.value in {"FINISHED", "FAILED"}:
            return

        tags = [RunTag("sutra_run_key", key), RunTag("sutra_fingerprint", run["fingerprint"]),
                RunTag("sutra_results_table", self.table)]
        info = existing.info if existing else api.create_run(
            experiment_id=self.experiment, run_name=run["scope"],
            start_time=milliseconds(run["started"]), tags=tags,
        ).run.info
        stats = json.loads(run["stats"])
        end = milliseconds(run["finished"])
        values = {**stats.get("metrics", {}), "spend_usd": stats.get("spend", 0)}
        metrics = [Metric(key=key, timestamp=end, value=value, step=0) for key, value in metric_values(values)]
        api.log_batch(
            run_id=info.run_id,
            params=[Param(key, value if len(value) <= 250 else value[:247] + "...")
                    for key, value in ((key, json_value(value)) for key, value in json.loads(run["params"]).items())],
            tags=[RunTag("sutra_error", stats["error"][:250])] if "error" in stats else None,
        )
        for start in range(0, len(metrics), 1000):
            api.log_batch(run_id=info.run_id, metrics=metrics[start:start + 1000])
        status = UpdateRunStatus.FINISHED if run["output_digest"] is not None else UpdateRunStatus.FAILED
        api.update_run(run_id=info.run_id, end_time=end, status=status)
