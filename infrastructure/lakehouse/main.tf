# Data and identity of the Databricks application: storage, catalogs, schemas, volumes and grants.
# Jobs, the MLflow experiment and the embedding endpoint belong to the bundle (databricks.yml).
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

locals {
  account_id = "559098897826"
  bucket     = "ahara-sutra-orbis-mana-${local.account_id}"
  # Name of the storage credential and external location; kept from the first deployment.
  storage_name = "sutra_orbis_mana"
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
  name           = local.storage_name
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
  name            = local.storage_name
  url             = "s3://${aws_s3_bucket.lakehouse.id}"
  credential_name = databricks_storage_credential.lakehouse.name
  isolation_mode  = "ISOLATION_MODE_ISOLATED"

  depends_on = [aws_iam_role_policy.unity_catalog, aws_s3_bucket_public_access_block.lakehouse]
}

# The first deployment's catalog, schema and MLflow experiment hold earlier smoke-test runs.
# Terraform stops managing them without deleting their data.
removed {
  from = databricks_catalog.sutra
  lifecycle {
    destroy = false
  }
}

removed {
  from = databricks_schema.research
  lifecycle {
    destroy = false
  }
}

removed {
  from = databricks_mlflow_experiment.research
  lifecycle {
    destroy = false
  }
}
