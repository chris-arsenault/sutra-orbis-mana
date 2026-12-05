# Runtime identities are created by the Ahara Databricks hub; this root grants their data access.
locals {
  principals = {
    jobs       = "Sutra Orbis Mana jobs"
    evaluation = "Sutra Orbis Mana evaluation"
    reader     = "Sutra Orbis Mana reader"
    operator   = "Sutra Orbis Mana operator"
  }

  write    = ["USE_SCHEMA", "CREATE_TABLE", "SELECT", "MODIFY", "READ_VOLUME", "WRITE_VOLUME"]
  read     = ["USE_SCHEMA", "SELECT"]
  external = ["USE_SCHEMA", "SELECT", "EXTERNAL_USE_SCHEMA"]

  # Principal => schema => privileges. The jobs identity has no access to evaluation.
  schema_access = {
    jobs       = { bronze = local.write, silver = local.write, enrichment = local.write, gold = local.write, research = local.write }
    evaluation = { silver = local.read, enrichment = local.read, gold = local.read, research = local.read, evaluation = local.write }
    reader     = { bronze = ["USE_SCHEMA"], silver = local.external, enrichment = local.external, gold = local.external }
    operator   = { bronze = local.external, silver = local.external, enrichment = local.external, gold = local.external, research = local.external }
  }

  # Principal => volume => privileges. The operator seeds source files and uploads translation batches.
  volume_access = {
    reader   = { sources = ["READ_VOLUME"] }
    operator = { sources = ["READ_VOLUME", "WRITE_VOLUME"], translation_inbox = ["READ_VOLUME", "WRITE_VOLUME"] }
  }

  schema_grants = merge([
    for principal, schemas in local.schema_access : merge([
      for env in keys(local.catalogs) : {
        for schema, privileges in schemas :
        "${principal}.${env}.${schema}" => { principal = principal, securable = "${env}.${schema}", privileges = privileges }
      }
    ]...)
  ]...)

  volume_grants = merge([
    for principal, volumes in local.volume_access : merge([
      for env in keys(local.catalogs) : {
        for volume, privileges in volumes :
        "${principal}.${env}.${volume}" => { principal = principal, securable = "${env}.${volume}", privileges = privileges }
      }
    ]...)
  ]...)

  catalog_grants = merge([
    for principal in keys(local.principals) : {
      for env in keys(local.catalogs) : "${principal}.${env}" => { principal = principal, env = env }
    }
  ]...)
}

data "databricks_service_principal" "runtime" {
  for_each     = local.principals
  display_name = each.value
}

resource "databricks_grant" "catalog" {
  for_each   = local.catalog_grants
  catalog    = databricks_catalog.env[each.value.env].name
  principal  = data.databricks_service_principal.runtime[each.value.principal].application_id
  privileges = ["USE_CATALOG"]
}

resource "databricks_grant" "schema" {
  for_each   = local.schema_grants
  schema     = databricks_schema.env[each.value.securable].id
  principal  = data.databricks_service_principal.runtime[each.value.principal].application_id
  privileges = each.value.privileges
}

resource "databricks_grant" "volume" {
  for_each   = local.volume_grants
  volume     = databricks_volume.env[each.value.securable].id
  principal  = data.databricks_service_principal.runtime[each.value.principal].application_id
  privileges = each.value.privileges
}

# The OpenRouter key for the embedding endpoint. The operator writes it; jobs and the endpoint read it.
resource "databricks_secret_scope" "sutra" {
  name = "sutra"
}

resource "databricks_secret_acl" "operator" {
  scope      = databricks_secret_scope.sutra.name
  principal  = data.databricks_service_principal.runtime["operator"].application_id
  permission = "WRITE"
}

resource "databricks_secret_acl" "jobs" {
  scope      = databricks_secret_scope.sutra.name
  principal  = data.databricks_service_principal.runtime["jobs"].application_id
  permission = "READ"
}

output "lakehouse" {
  value = {
    catalogs   = { for env, catalog in databricks_catalog.env : env => catalog.name }
    principals = { for key, principal in data.databricks_service_principal.runtime : key => principal.application_id }
  }
}
