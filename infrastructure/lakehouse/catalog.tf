# One catalog per environment, each with the same schemas and volumes.
locals {
  catalogs = { prod = "sutra", dev = "sutra_dev" }
  schemas  = ["bronze", "silver", "enrichment", "gold", "research", "evaluation"]

  catalog_schemas = {
    for pair in setproduct(keys(local.catalogs), local.schemas) :
    "${pair[0]}.${pair[1]}" => { env = pair[0], schema = pair[1] }
  }

  # Volume key => schema. Source files and translation batches awaiting load.
  volumes = { sources = "bronze", translation_inbox = "enrichment" }
  catalog_volumes = {
    for pair in setproduct(keys(local.catalogs), keys(local.volumes)) :
    "${pair[0]}.${pair[1]}" => { env = pair[0], volume = pair[1], schema = local.volumes[pair[1]] }
  }
}

resource "databricks_catalog" "env" {
  for_each       = local.catalogs
  name           = each.value
  storage_root   = "${trimsuffix(databricks_external_location.lakehouse.url, "/")}/catalogs/${each.value}"
  isolation_mode = "ISOLATED"
  comment        = "Sutra Orbis Mana (${each.key}). Managed Delta tables; written by batch jobs, read through credential vending."
}

resource "databricks_schema" "env" {
  for_each     = local.catalog_schemas
  catalog_name = databricks_catalog.env[each.value.env].name
  name         = each.value.schema
}

resource "databricks_volume" "env" {
  for_each     = local.catalog_volumes
  catalog_name = databricks_catalog.env[each.value.env].name
  schema_name  = databricks_schema.env["${each.value.env}.${each.value.schema}"].name
  name         = each.value.volume
  volume_type  = "MANAGED"
}
