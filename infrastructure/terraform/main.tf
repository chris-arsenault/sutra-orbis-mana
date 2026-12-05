terraform {
  required_version = ">= 1.14"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.44"
    }
    databricks = {
      source  = "databricks/databricks"
      version = "~> 1.146.0"
    }
  }

  backend "s3" {
    bucket       = "tfstate-559098897826"
    region       = "us-east-1"
    key          = "ahara/sutra-orbis-mana-lakehouse.tfstate"
    encrypt      = true
    use_lockfile = true
  }
}

provider "aws" {
  region              = "us-west-2"
  allowed_account_ids = [local.account_id]

  default_tags {
    tags = {
      Project   = "sutra-orbis-mana"
      ManagedBy = "Terraform"
    }
  }
}

provider "databricks" {}

variable "databricks_client_id" {
  type = string
}

variable "backend_archive" {
  type = string
}

locals {
  account_id   = "559098897826"
  bucket       = "ahara-sutra-orbis-mana-${local.account_id}"
  catalog      = "sutra_orbis_mana"
  storage_role = "ahara-sutra-orbis-mana-unity-catalog"
  storage_arn  = "arn:aws:iam::${local.account_id}:role/${local.storage_role}"
}

resource "aws_s3_bucket" "lakehouse" {
  bucket = local.bucket
}

resource "aws_s3_bucket_public_access_block" "lakehouse" {
  bucket                  = aws_s3_bucket.lakehouse.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "lakehouse" {
  bucket = aws_s3_bucket.lakehouse.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "databricks_storage_credential" "lakehouse" {
  name           = local.catalog
  isolation_mode = "ISOLATION_MODE_ISOLATED"
  # Databricks supplies the external ID before Terraform creates the IAM role.
  # The external location validates the completed trust and storage access.
  skip_validation = true

  aws_iam_role {
    role_arn = local.storage_arn
  }
}

resource "aws_iam_role" "unity_catalog" {
  name = local.storage_role

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = "sts:AssumeRole"
        Principal = {
          AWS = databricks_storage_credential.lakehouse.aws_iam_role[0].unity_catalog_iam_arn
        }
        Condition = {
          StringEquals = { "sts:ExternalId" = databricks_storage_credential.lakehouse.aws_iam_role[0].external_id }
        }
      },
      {
        Effect    = "Allow"
        Action    = "sts:AssumeRole"
        Principal = { AWS = "arn:aws:iam::${local.account_id}:root" }
        Condition = { ArnEquals = { "aws:PrincipalArn" = local.storage_arn } }
      },
    ]
  })
}

resource "aws_iam_role_policy" "unity_catalog" {
  name = "lakehouse-storage"
  role = aws_iam_role.unity_catalog.name

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["s3:GetBucketLocation", "s3:ListBucket", "s3:ListBucketMultipartUploads"]
        Resource = aws_s3_bucket.lakehouse.arn
      },
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:AbortMultipartUpload", "s3:ListMultipartUploadParts"]
        Resource = "${aws_s3_bucket.lakehouse.arn}/*"
      },
      {
        Effect   = "Allow"
        Action   = "sts:AssumeRole"
        Resource = local.storage_arn
      },
    ]
  })
}

resource "databricks_external_location" "lakehouse" {
  name            = local.catalog
  url             = "s3://${aws_s3_bucket.lakehouse.id}"
  credential_name = databricks_storage_credential.lakehouse.name
  isolation_mode  = "ISOLATION_MODE_ISOLATED"

  depends_on = [aws_iam_role_policy.unity_catalog, aws_s3_bucket_public_access_block.lakehouse]
}

resource "databricks_catalog" "sutra" {
  name           = local.catalog
  storage_root   = "${trimsuffix(databricks_external_location.lakehouse.url, "/")}/managed"
  isolation_mode = "ISOLATED"
}

resource "databricks_schema" "research" {
  catalog_name = databricks_catalog.sutra.name
  name         = "research"
}

resource "databricks_grant" "external_schema" {
  schema     = databricks_schema.research.id
  principal  = var.databricks_client_id
  privileges = ["EXTERNAL_USE_SCHEMA"]
}

resource "databricks_grant" "external_location" {
  external_location = databricks_external_location.lakehouse.id
  principal         = var.databricks_client_id
  privileges        = ["EXTERNAL_USE_LOCATION"]
}

resource "databricks_mlflow_experiment" "research" {
  name = "/Shared/Sutra Orbis Mana"
}

resource "databricks_workspace_file" "backend" {
  path   = "/Shared/sutra-orbis-mana/backend.zip"
  source = var.backend_archive
}

resource "databricks_notebook" "experiment" {
  path   = "/Shared/sutra-orbis-mana/experiment"
  source = "${path.module}/../databricks/experiment.py"
}

resource "databricks_job" "experiment" {
  name                = "Sutra Orbis Mana experiments"
  max_concurrent_runs = 1

  queue {
    enabled = true
  }

  dynamic "parameter" {
    for_each = {
      module     = "segment"
      slice      = "lakehouse-dev"
      snapshot   = "lakehouse-dev-v1"
      parameters = "{}"
      force      = "false"
      holdout    = "false"
    }
    content {
      name    = parameter.key
      default = parameter.value
    }
  }

  environment {
    environment_key = "research"
    spec {
      environment_version = "4"
      dependencies = concat(
        ["--extra-index-url https://download.pytorch.org/whl/cpu", "torch==2.15.0+cpu"],
        [for line in split("\n", file("${path.module}/../../requirements.txt")) : line
        if trimspace(line) != "" && !startswith(line, "#") && !startswith(line, "torch==")],
        compact(split("\n", file("${path.module}/../../requirements-databricks.txt"))),
      )
    }
  }

  task {
    task_key        = "experiment"
    environment_key = "research"
    notebook_task {
      notebook_path = databricks_notebook.experiment.path
      base_parameters = {
        backend_archive = "/Workspace${databricks_workspace_file.backend.path}"
        delta_uri       = trimsuffix(databricks_external_location.lakehouse.url, "/")
        schema          = databricks_schema.research.id
        experiment_id   = databricks_mlflow_experiment.research.id
      }
    }
  }
}

output "experiment" {
  value = {
    experiment_id = databricks_mlflow_experiment.research.id
    schema        = databricks_schema.research.id
    delta_uri     = "${trimsuffix(databricks_external_location.lakehouse.url, "/")}/experiment-runs"
    job_id        = databricks_job.experiment.id
  }
}
