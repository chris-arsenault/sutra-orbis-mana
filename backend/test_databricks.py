import json
import os
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from deltalake import DeltaTable

from . import corpus, harness
from .databricks_runs import ExperimentStore, from_environment
from .slices import Slice
from .test_harness import experiment, fixture


def record(ctx):
    ctx.composition("a", ["a/0", "a/1"], "test")
    ctx.metric("passages", 2)


class DatabricksTests(unittest.TestCase):
    def exercise(self, db):
        fixture(db)
        experiment("databricks_fixture", record)
        with patch.dict(harness.SLICES, {"synthetic": Slice("synthetic", "smoke", ("a", "b"), "")}):
            run, reused = harness.execute(db, "databricks_fixture", "synthetic")
            self.assertFalse(reused)
            self.assertEqual(harness.execute(db, "databricks_fixture", "synthetic"), (run, True))
        return run

    def test_retry_preserves_delta_results_and_mlflow_run(self):
        client = Mock()
        api = client.experiments
        api.search_runs.return_value = iter(())
        info = api.create_run.return_value.run.info
        info.run_id = "example"
        with TemporaryDirectory() as temporary, closing(corpus.connect(":memory:")) as db:
            uri = str(Path(temporary) / "experiment-runs")
            client.tables.get.return_value.storage_location = uri
            store = ExperimentStore(client, "42", uri, "sutra_orbis_mana.research.experiment_runs")

            def mark_finished(**kwargs):
                info.status = kwargs["status"]
                api.search_runs.side_effect = lambda **_: iter((api.create_run.return_value.run,))

            api.update_run.side_effect = mark_finished
            with patch.dict(os.environ, {"SUTRA_MLFLOW_EXPERIMENT_ID": "42"}), patch(
                "backend.databricks_runs.from_environment", return_value=store,
            ):
                run = self.exercise(db)
            rows = DeltaTable(uri).to_pyarrow_table(engine="datafusion").to_pylist()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["local_run"], run)
            self.assertEqual(len(json.loads(rows[0]["results"])["compositions"]), 1)
            api.create_run.assert_called_once()
            api.log_batch.assert_called_once()
            metric = api.log_batch.call_args.kwargs["metrics"][0]
            self.assertEqual((metric.key, metric.value), ("passages", 2.0))

    @unittest.skipUnless(os.environ.get("SUTRA_MLFLOW_EXPERIMENT_ID"), "requires the project workspace")
    def test_workspace_delta_and_mlflow(self):
        store = from_environment()
        with closing(corpus.connect(":memory:")) as db:
            run = self.exercise(db)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM compositions WHERE run=?", (run,)).fetchone()[0], 1)
        table = store.client.tables.get(store.table)
        self.assertEqual(table.storage_location.rstrip("/"), store.uri.rstrip("/"))
        tracked = next(store.client.experiments.search_runs(
            experiment_ids=[store.experiment], filter="attributes.run_name = 'TEST-01/databricks_fixture/synthetic'",
            order_by=["attributes.start_time DESC"],
        ))
        self.assertEqual(tracked.info.status.value, "FINISHED")
        self.assertTrue(any(m.key == "passages" and m.value == 2 for m in tracked.data.metrics))
