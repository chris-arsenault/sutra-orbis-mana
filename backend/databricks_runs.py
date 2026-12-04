"""Publish experiment results to Delta and track their runs in workspace MLflow."""

import hashlib
import json
import math
import os
from datetime import datetime

import pyarrow as pa
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound, ResourceAlreadyExists
from databricks.sdk.service.catalog import ColumnInfo, ColumnTypeName, DataSourceFormat, TableType
from databricks.sdk.service.ml import Metric, Param, RunTag, UpdateRunStatus
from deltalake import DeltaTable, write_deltalake
from deltalake.exceptions import TableNotFoundError

from .recording import outputs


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


def register_delta(client, table, uri):
    try:
        existing = client.tables.get(table)
    except NotFound:
        catalog, schema, name = table.split(".")
        fields = json.loads(DeltaTable(uri).schema().to_json())["fields"]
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
    def __init__(self, client, experiment, uri, table):
        self.client = client
        self.experiment = experiment
        self.uri = uri
        self.table = table

    def publish(self, db, run_id, recorded=None):
        run = db.execute("SELECT * FROM runs WHERE id=? AND stage='experiment'", (run_id,)).fetchone()
        key = hashlib.sha256(json_value([run["fingerprint"], run["started"], run_id]).encode()).hexdigest()
        filters = [("run_key", "=", key)]
        try:
            table = DeltaTable(self.uri)
        except TableNotFoundError:
            table = None
        if table is None or not table.to_pyarrow_table(columns=["run_key"], filters=filters, engine="datafusion").num_rows:
            row = {
                "run_key": key, "local_run": run_id, "scope": run["scope"], "fingerprint": run["fingerprint"],
                "started": run["started"], "finished": run["finished"], "output_digest": run["output"],
                "params": run["params"], "inputs": run["inputs"], "stats": run["stats"],
                "results": json_value(outputs(db, run_id) if recorded is None else recorded),
            }
            write_deltalake(self.uri, pa.Table.from_pylist([row], schema=SCHEMA), mode="overwrite",
                            predicate=f"run_key = '{key}'")
        register_delta(self.client, self.table, self.uri)
        self.track(run, key)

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
        metrics = {**stats.get("metrics", {}), "spend_usd": stats.get("spend", 0)}
        api.log_batch(
            run_id=info.run_id,
            params=[Param(key, json_value(value)) for key, value in json.loads(run["params"]).items()],
            metrics=[Metric(key=key, timestamp=end, value=float(value), step=0) for key, value in metrics.items()
                     if isinstance(value, (int, float)) and math.isfinite(value)],
            tags=[RunTag("sutra_error", stats["error"])] if "error" in stats else None,
        )
        status = UpdateRunStatus.FINISHED if run["output"] is not None else UpdateRunStatus.FAILED
        api.update_run(run_id=info.run_id, end_time=end, status=status)
