import json
import os
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from deltalake import DeltaTable

from . import corpus, harness
from .__main__ import main
from .databricks_inputs import export_slice, load_slice
from .databricks_runs import ExperimentStore, from_environment
from .slices import Slice
from .test_harness import experiment, fixture


def record(ctx):
    ctx.composition("a", ["a/0", "a/1"], "test")
    ctx.candidate("a/0", 1, "b/0", {"fused": 0.7})
    ctx.metric("passages", ctx.params["k"])
    ctx.metric("a~b", {"precision@5": 0.5, "excluded": None})


SYNTHETIC = Slice("synthetic", "smoke", ("a", "b"), "")


class DatabricksTests(unittest.TestCase):
    def test_experiment_command_submits_workspace_job(self):
        client = Mock()
        client.jobs.list.return_value = [Mock(job_id=42)]
        submitted = client.jobs.run_now.return_value
        submitted.result.return_value.tasks = [Mock(run_id=999)]
        with (
            patch("sys.argv", ["backend", "experiment", "run", "segment", "--set", "seed=2", "--force"]),
            patch("databricks.sdk.WorkspaceClient", return_value=client),
            patch("backend.__main__.connect") as connect,
            patch("builtins.print"),
        ):
            main()
        connect.assert_not_called()
        client.jobs.run_now.assert_called_once_with(job_id=42, job_parameters={
            "module": "segment", "slice": "lakehouse-dev", "snapshot": "lakehouse-dev-v1", "parameters": '{"seed": 2}',
            "force": "true", "holdout": "false",
        })
        client.jobs.get_run_output.assert_called_once_with(999)

    def exercise(self, db):
        fixture(db)
        experiment("databricks_fixture", record)
        with patch.dict(harness.SLICES, {"synthetic": SYNTHETIC}):
            params = {"k": 2}
            run, reused = harness.execute(db, "databricks_fixture", "synthetic", params, force=True)
            self.assertFalse(reused)
            with closing(corpus.connect(":memory:")) as fresh:
                fixture(fresh)
                self.assertEqual(harness.execute(fresh, "databricks_fixture", "synthetic", params), (run, True))
                self.assertEqual(fresh.execute("SELECT count(*) FROM runs WHERE stage='experiment'").fetchone()[0], 0)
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
            self.assertEqual(rows[0]["run_key"], run)
            self.assertEqual(len(json.loads(rows[0]["results"])["compositions"]), 1)
            self.assertEqual(store.ranked_results(run), [("a/0~b/0", 0.7)])
            api.create_run.assert_called_once()
            self.assertEqual(api.log_batch.call_count, 2)
            metrics = {metric.key: metric.value for metric in api.log_batch.call_args.kwargs["metrics"]}
            self.assertEqual(metrics, {"passages": 2.0, "a_x7e_b/precision_x40_5": 0.5, "spend_usd": 0.0})

    def test_snapshot_edition_mismatch_rolls_back(self):
        with TemporaryDirectory() as temporary, patch.dict(harness.SLICES, {"synthetic": SYNTHETIC}):
            source = Path(temporary) / "source.sqlite3"
            uri = str(Path(temporary) / "snapshot")
            with closing(corpus.connect(source)) as db:
                fixture(db)
                with db:
                    for stage, edition in db.execute("SELECT stage,scope FROM materializations").fetchall():
                        run = db.execute("INSERT INTO runs(stage,scope,fingerprint,params,inputs,started) "
                                         "VALUES(?,?,'f','{}','{}','now')", (stage, edition)).lastrowid
                        db.execute("UPDATE materializations SET run=? WHERE stage=? AND scope=?", (run, stage, edition))
                    harness.record_judgment(db, "a/0~b/0", "parallel", "fixture", ["a/0", "window/b/0"], "test")
                    harness.record_judgment(db, "a/0~c/0", "partial", "fixture", ["a/0", "c/0"], "test")
            export_slice(source, uri, "synthetic")
            with closing(corpus.connect(":memory:")) as db:
                load_slice(db, uri, "synthetic")
                self.assertEqual(db.execute("SELECT id FROM editions ORDER BY id").fetchall()[1][0], "b")
                self.assertEqual([j["subject"] for j in harness.judgments(db)], ["a/0~b/0"])
            with closing(corpus.connect(":memory:")) as db, patch.dict(harness.SLICES, {
                "other": Slice("other", "smoke", ("a", "c"), ""),
            }):
                with self.assertRaisesRegex(ValueError, "Snapshot editions differ"):
                    load_slice(db, uri, "other")
                self.assertEqual(db.execute("SELECT count(*) FROM runs").fetchone()[0], 0)

    @unittest.skipUnless(os.environ.get("SUTRA_MLFLOW_EXPERIMENT_ID"), "requires the project workspace")
    def test_workspace_delta_and_mlflow(self):
        store = from_environment()
        with closing(corpus.connect(":memory:")) as db:
            run = self.exercise(db)
        self.assertEqual(store.ranked_results(run), [("a/0~b/0", 0.7)])
        table = store.client.tables.get(store.table)
        self.assertEqual(table.storage_location.rstrip("/"), store.uri.rstrip("/"))
        tracked = next(store.client.experiments.search_runs(
            experiment_ids=[store.experiment], filter=f"tags.sutra_run_key = '{run}'",
        ))
        self.assertEqual(tracked.info.status.value, "FINISHED")
        metrics = {m.key: m.value for m in tracked.data.metrics}
        self.assertEqual(metrics["passages"], 2.0)
        self.assertEqual(metrics["a_x7e_b/precision_x40_5"], 0.5)
        with closing(corpus.connect(":memory:")) as db, patch.dict(harness.SLICES, {"synthetic": SYNTHETIC}):
            fixture(db)
            with db:
                harness.record_judgment(db, "a/0~b/0", "parallel", "fixture", ["a/0", "b/0"], "test")
            evaluation, _ = harness.execute(db, "evaluate", "synthetic", {"run": run, "k": [5]})
        summary = json.loads(store.get(evaluation)["stats"])["metrics"]
        self.assertEqual(summary, {"results": 1, "judged": 1, "precision_judged@5": 1.0, "ndcg_judged@5": 1.0})
