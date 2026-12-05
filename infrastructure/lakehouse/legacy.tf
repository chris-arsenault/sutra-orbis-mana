# The first deployment's catalog, schema and MLflow experiment. They hold the smoke-test runs of the
# earlier hybrid design (table research.experiment_runs over s3://<bucket>/experiment-runs).
# Managed here so the code matches what is deployed; prevent_destroy keeps any change from replacing them.
import {
  to = databricks_catalog.legacy
  id = "sutra_orbis_mana"
}

resource "databricks_catalog" "legacy" {
  name           = "sutra_orbis_mana"
  storage_root   = "${trimsuffix(databricks_external_location.lakehouse.url, "/")}/managed"
  isolation_mode = "ISOLATED"

  lifecycle {
    prevent_destroy = true
  }
}

import {
  to = databricks_schema.legacy_research
  id = "sutra_orbis_mana.research"
}

resource "databricks_schema" "legacy_research" {
  catalog_name = databricks_catalog.legacy.name
  name         = "research"

  lifecycle {
    prevent_destroy = true
  }
}

import {
  to = databricks_mlflow_experiment.legacy
  id = "1014955536150489"
}

resource "databricks_mlflow_experiment" "legacy" {
  name = "/Shared/Sutra Orbis Mana"

  lifecycle {
    prevent_destroy = true
  }
}
