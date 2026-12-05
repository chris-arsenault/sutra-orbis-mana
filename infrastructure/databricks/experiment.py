# Databricks notebook source
import json
import os
import re
import shutil
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory


def widget(name):
    return dbutils.widgets.get(name)


def run_job(work):
    os.environ["SUTRA_DATA"] = str(work)
    shutil.unpack_archive(widget("backend_archive"), work)
    sys.path.insert(0, str(work))

    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.catalog import PathOperation

    from backend import harness
    from backend.corpus import connect
    from backend.databricks_inputs import load_slice
    from backend.databricks_runs import ExperimentStore, storage_options
    from backend.slices import SLICES

    client = WorkspaceClient()
    root = widget("delta_uri")
    inputs = f"{root}/experiment-inputs"
    schema = widget("schema")
    module, slice_name, revision = widget("module"), widget("slice"), widget("snapshot")
    if slice_name not in SLICES or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", revision):
        raise ValueError("Choose a named slice and a snapshot name")
    if not re.fullmatch(r"[a-z][a-z0-9_]*", module):
        raise ValueError("Choose a module from backend/experiments")
    overrides = json.loads(widget("parameters"))
    if not isinstance(overrides, dict):
        raise ValueError("Parameter overrides must be a JSON object")
    uri = f"{inputs}/{revision}"

    def reader(location):
        return storage_options(client, location, PathOperation.PATH_READ)

    with closing(connect(work / "corpus.sqlite3")) as db:
        load_slice(db, uri, slice_name, reader)
        delta = f"{root}/experiment-runs"
        options = storage_options(client, delta, PathOperation.PATH_READ_WRITE)
        store = ExperimentStore(client, widget("experiment_id"), delta, f"{schema}.experiment_runs", options)
        key, reused = harness.execute(db, module, slice_name, overrides, force=widget("force") == "true",
                                      holdout=widget("holdout") == "true", tracking=store, snapshot=uri)
        return {"run_key": key, "reused": reused}


with TemporaryDirectory() as temporary:
    result = run_job(Path(temporary))
dbutils.notebook.exit(json.dumps(result))
