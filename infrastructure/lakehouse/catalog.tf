# The application's catalog, its schemas and its volumes.
locals {
  catalog = "sutra"
  # `migrations` holds Alembic's version table (migrations/env.py).
  schemas = ["bronze", "silver", "enrichment", "gold", "research", "evaluation", "migrations"]
  # Volume => schema. Source files, and translation batches awaiting load.
  volumes = { sources = "bronze", translation_inbox = "enrichment" }
}

resource "databricks_catalog" "sutra" {
  name           = local.catalog
  storage_root   = "${trimsuffix(databricks_external_location.lakehouse.url, "/")}/catalogs/${local.catalog}"
  isolation_mode = "ISOLATED"
  comment        = "Sutra Orbis Mana. Managed Delta tables; written by batch jobs, read through credential vending."
}

resource "databricks_schema" "this" {
  for_each     = toset(local.schemas)
  catalog_name = databricks_catalog.sutra.name
  name         = each.value
}

resource "databricks_volume" "this" {
  for_each     = local.volumes
  catalog_name = databricks_catalog.sutra.name
  schema_name  = databricks_schema.this[each.value].name
  name         = each.key
  volume_type  = "MANAGED"
}
