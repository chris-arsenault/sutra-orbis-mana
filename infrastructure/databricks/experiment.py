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
    from deltalake.exceptions import TableNotFoundError

    from backend import harness
    from backend.corpus import connect
    from backend.databricks_inputs import check_inputs, export_slice, load_slice
    from backend.databricks_runs import ExperimentStore, register_delta, storage_options
    from backend.pipeline import Build
    from backend.slices import SLICES

    client = WorkspaceClient()
    root = widget("delta_uri")
    inputs = f"{root}/experiment-inputs"
    schema = widget("schema")
    module, slice_name, revision = widget("module"), widget("slice"), widget("snapshot")
    if slice_name not in SLICES or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", revision):
        raise ValueError("Choose a named slice and a snapshot name")
    uri = f"{inputs}/{revision}"
    database = work / "corpus.sqlite3"

    def reader(location):
        return storage_options(client, location, PathOperation.PATH_READ)

    def writer(location):
        return storage_options(client, location, PathOperation.PATH_READ_WRITE)

    if module == "prepare":
        if (slice_name, revision) != ("development", "development-v1"):
            raise ValueError("Preparation in this job builds the default development snapshot")
        try:
            with closing(connect(":memory:")) as db:
                load_slice(db, uri, slice_name, reader)
                counts = input_counts(db, slice_name, check_inputs)
        except TableNotFoundError:
            seed = f"{inputs}/lakehouse-dev-v1"
            with closing(connect(database)) as db:
                load_slice(db, seed, slice_name, reader)
                build = Build(db, SLICES[slice_name].editions, stages=("entities",))
                for edition in SLICES[slice_name].editions:
                    build.entities(edition)
                counts = input_counts(db, slice_name, check_inputs)
            export_slice(database, uri, slice_name, writer, mode="ignore")
            with closing(connect(":memory:")) as db:
                load_slice(db, uri, slice_name, reader)
                counts = input_counts(db, slice_name, check_inputs)
        for name in ("units", "vectors", "chains", "mentions", "events"):
            location = f"{uri}/{name}"
            register_delta(client, f"{schema}.development_{name}", location, reader(location))
        return {"snapshot": revision, **counts, "verified_run": verify_tracking(client, root, schema)}

    with closing(connect(database)) as db:
        load_slice(db, uri, slice_name, reader)
        if module == "verify":
            return {"snapshot": revision, **input_counts(db, slice_name, check_inputs)}
        if not re.fullmatch(r"[a-z][a-z0-9_]*", module):
            raise ValueError("Choose a module from backend/experiments")
        overrides = json.loads(widget("parameters"))
        if not isinstance(overrides, dict):
            raise ValueError("Parameter overrides must be a JSON object")
        delta = f"{root}/experiment-runs"
        options = storage_options(client, delta, PathOperation.PATH_READ_WRITE)
        store = ExperimentStore(client, widget("experiment_id"), delta, f"{schema}.experiment_runs", options)
        key, reused = harness.execute(db, module, slice_name, overrides, force=widget("force") == "true",
                                      holdout=widget("holdout") == "true", tracking=store, snapshot=uri)
        return {"run_key": key, "reused": reused}


def input_counts(db, slice_name, check_inputs):
    check_inputs(db, slice_name)
    counts = {name: db.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
              for name in ("editions", "units", "chains", "events", "judgments")}
    if not counts["chains"] or not counts["events"]:
        raise ValueError("The development snapshot is missing participant chains or events")
    return counts


def verify_tracking(client, root, schema):
    from unittest.mock import patch

    from databricks.sdk.service.catalog import PathOperation

    from backend import harness
    from backend.corpus import connect
    from backend.databricks_runs import ExperimentStore, storage_options
    from backend.test_databricks import SYNTHETIC, record
    from backend.test_harness import experiment, fixture

    delta = f"{root}/experiment-runs"
    options = storage_options(client, delta, PathOperation.PATH_READ_WRITE)
    tracking = ExperimentStore(client, widget("experiment_id"), delta, f"{schema}.experiment_runs", options)
    experiment("databricks_fixture", record)
    with patch.dict(harness.SLICES, {"synthetic": SYNTHETIC}), closing(connect(":memory:")) as db:
        fixture(db)
        key, _ = harness.execute(db, "databricks_fixture", "synthetic", {"k": 2}, tracking=tracking)
        evaluation, _ = harness.execute(db, "evaluate", "synthetic", {
            "run": key, "k": [5], "judgments": [{"subject": "a/0~b/0", "verdict": "parallel", "rationale": "fixture",
                                                   "evidence": ["a/0", "b/0"], "source": "test"}],
        }, tracking=tracking)
    if tracking.ranked_results(key) != [("a/0~b/0", 0.7)]:
        raise ValueError("The synthetic discovery run could not be read back from Delta")
    tracked = next(client.experiments.search_runs(experiment_ids=[tracking.experiment],
                                                  filter=f"tags.sutra_run_key = '{key}'"))
    if tracked.info.status.value != "FINISHED" or not any(m.key == "a_x7e_b/precision_x40_5" and m.value == 0.5
                                                          for m in tracked.data.metrics):
        raise ValueError("The synthetic discovery metrics could not be read back from MLflow")
    summary = json.loads(tracking.get(evaluation)["stats"])["metrics"]
    if summary["precision_judged@5"] != 1.0:
        raise ValueError("The synthetic evaluation could not read the discovery result and its judgment")
    return key


with TemporaryDirectory() as temporary:
    result = run_job(Path(temporary))
dbutils.notebook.exit(json.dumps(result))
