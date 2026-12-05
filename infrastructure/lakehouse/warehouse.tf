# The one SQL warehouse: it runs schema migrations in the Lakehouse deploy and the operator's
# cost queries on system.billing. Serverless, smallest size, stops one minute after its last
# statement, so it bills only while those run. Nothing serves reads from it.
resource "databricks_sql_endpoint" "sutra" {
  name                      = "sutra"
  cluster_size              = "2X-Small"
  min_num_clusters          = 1
  max_num_clusters          = 1
  auto_stop_mins            = 1
  enable_serverless_compute = true
  warehouse_type            = "PRO"
}

resource "databricks_permissions" "warehouse" {
  sql_endpoint_id = databricks_sql_endpoint.sutra.id

  access_control {
    service_principal_name = data.databricks_service_principal.runtime["operator"].application_id
    permission_level       = "CAN_USE"
  }
}

output "warehouse_id" {
  value = databricks_sql_endpoint.sutra.id
}
