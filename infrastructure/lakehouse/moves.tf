# One-time address moves from the per-environment layout; delete after the next apply.
moved {
  from = databricks_catalog.env["prod"]
  to   = databricks_catalog.sutra
}

moved {
  from = databricks_schema.env["prod.bronze"]
  to   = databricks_schema.this["bronze"]
}
moved {
  from = databricks_schema.env["prod.silver"]
  to   = databricks_schema.this["silver"]
}
moved {
  from = databricks_schema.env["prod.enrichment"]
  to   = databricks_schema.this["enrichment"]
}
moved {
  from = databricks_schema.env["prod.gold"]
  to   = databricks_schema.this["gold"]
}
moved {
  from = databricks_schema.env["prod.research"]
  to   = databricks_schema.this["research"]
}
moved {
  from = databricks_schema.env["prod.evaluation"]
  to   = databricks_schema.this["evaluation"]
}

moved {
  from = databricks_volume.env["prod.sources"]
  to   = databricks_volume.this["sources"]
}
moved {
  from = databricks_volume.env["prod.translation_inbox"]
  to   = databricks_volume.this["translation_inbox"]
}

moved {
  from = databricks_grant.catalog["jobs.prod"]
  to   = databricks_grant.catalog["jobs"]
}
moved {
  from = databricks_grant.catalog["evaluation.prod"]
  to   = databricks_grant.catalog["evaluation"]
}
moved {
  from = databricks_grant.catalog["reader.prod"]
  to   = databricks_grant.catalog["reader"]
}
moved {
  from = databricks_grant.catalog["operator.prod"]
  to   = databricks_grant.catalog["operator"]
}

moved {
  from = databricks_grant.schema["jobs.prod.bronze"]
  to   = databricks_grant.schema["jobs.bronze"]
}
moved {
  from = databricks_grant.schema["jobs.prod.silver"]
  to   = databricks_grant.schema["jobs.silver"]
}
moved {
  from = databricks_grant.schema["jobs.prod.enrichment"]
  to   = databricks_grant.schema["jobs.enrichment"]
}
moved {
  from = databricks_grant.schema["jobs.prod.gold"]
  to   = databricks_grant.schema["jobs.gold"]
}
moved {
  from = databricks_grant.schema["jobs.prod.research"]
  to   = databricks_grant.schema["jobs.research"]
}
moved {
  from = databricks_grant.schema["evaluation.prod.silver"]
  to   = databricks_grant.schema["evaluation.silver"]
}
moved {
  from = databricks_grant.schema["evaluation.prod.enrichment"]
  to   = databricks_grant.schema["evaluation.enrichment"]
}
moved {
  from = databricks_grant.schema["evaluation.prod.gold"]
  to   = databricks_grant.schema["evaluation.gold"]
}
moved {
  from = databricks_grant.schema["evaluation.prod.research"]
  to   = databricks_grant.schema["evaluation.research"]
}
moved {
  from = databricks_grant.schema["evaluation.prod.evaluation"]
  to   = databricks_grant.schema["evaluation.evaluation"]
}
moved {
  from = databricks_grant.schema["reader.prod.bronze"]
  to   = databricks_grant.schema["reader.bronze"]
}
moved {
  from = databricks_grant.schema["reader.prod.silver"]
  to   = databricks_grant.schema["reader.silver"]
}
moved {
  from = databricks_grant.schema["reader.prod.enrichment"]
  to   = databricks_grant.schema["reader.enrichment"]
}
moved {
  from = databricks_grant.schema["reader.prod.gold"]
  to   = databricks_grant.schema["reader.gold"]
}
moved {
  from = databricks_grant.schema["operator.prod.bronze"]
  to   = databricks_grant.schema["operator.bronze"]
}
moved {
  from = databricks_grant.schema["operator.prod.silver"]
  to   = databricks_grant.schema["operator.silver"]
}
moved {
  from = databricks_grant.schema["operator.prod.enrichment"]
  to   = databricks_grant.schema["operator.enrichment"]
}
moved {
  from = databricks_grant.schema["operator.prod.gold"]
  to   = databricks_grant.schema["operator.gold"]
}
moved {
  from = databricks_grant.schema["operator.prod.research"]
  to   = databricks_grant.schema["operator.research"]
}

moved {
  from = databricks_grant.volume["reader.prod.sources"]
  to   = databricks_grant.volume["reader.sources"]
}
moved {
  from = databricks_grant.volume["operator.prod.sources"]
  to   = databricks_grant.volume["operator.sources"]
}
moved {
  from = databricks_grant.volume["operator.prod.translation_inbox"]
  to   = databricks_grant.volume["operator.translation_inbox"]
}
