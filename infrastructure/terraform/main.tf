# Ahara reader deployment: static React frontend (CloudFront + S3), Python Lambda API behind
# the shared ALB (DuckDB + Unity Catalog credential vending via AWS outbound federation),
# and reader state bucket (saved comparisons + discovery snapshots).

terraform {
  required_version = ">= 1.14"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.22"
    }
  }

  backend "s3" {
    key          = "projects/sutra-orbis-mana.tfstate"
    region       = "us-east-1"
    encrypt      = true
    use_lockfile = true
  }
}

provider "aws" {
  region = "us-east-1"

  default_tags {
    tags = {
      Project   = "sutra-orbis-mana"
      Component = "reader"
      ManagedBy = "Terraform"
    }
  }
}

variable "databricks_reader_client_id" {
  description = "Application ID of the 'Sutra Orbis Mana reader' Databricks service principal."
  type        = string
  default     = "2188a9f2-35d7-482d-80b6-368ba15c4f77"
}

variable "frontend_hostname" {
  description = "Public hostname for the React reader."
  type        = string
  default     = "sutra.ahara.io"
}

variable "api_hostname" {
  description = "API hostname behind the shared Ahara ALB."
  type        = string
  default     = "api.sutra.ahara.io"
}

locals {
  prefix          = "sutra"
  databricks_host = "https://dbc-26ad6f82-50f2.cloud.databricks.com"
}

data "aws_caller_identity" "current" {}

module "platform" {
  source = "git::https://github.com/chris-arsenault/ahara-tf-patterns.git//modules/platform-context?ref=2617dd08741f9552ba7d21be6b2e83c00305c2b0"
}

# Saved comparisons and optional updated discovery snapshots (application state, not corpus tables).
resource "aws_s3_bucket" "reader_state" {
  bucket = "${local.prefix}-reader-state-${data.aws_caller_identity.current.account_id}"
}

resource "aws_s3_bucket_public_access_block" "reader_state" {
  bucket                  = aws_s3_bucket.reader_state.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "reader_state" {
  bucket = aws_s3_bucket.reader_state.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_policy" "reader_state" {
  bucket = aws_s3_bucket.reader_state.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid       = "TLSOnly"
        Effect    = "Deny"
        Principal = "*"
        Action    = "s3:*"
        Resource = [
          aws_s3_bucket.reader_state.arn,
          "${aws_s3_bucket.reader_state.arn}/*",
        ]
        Condition = {
          Bool = { "aws:SecureTransport" = "false" }
        }
      },
    ]
  })
}

module "api" {
  source   = "git::https://github.com/chris-arsenault/ahara-tf-patterns.git//modules/alb-api?ref=2617dd08741f9552ba7d21be6b2e83c00305c2b0"
  prefix   = local.prefix
  hostname = var.api_hostname

  vpc = module.platform.vpc
  alb = module.platform.alb

  environment = {
    DATABRICKS_HOST            = local.databricks_host
    DATABRICKS_CLIENT_ID       = var.databricks_reader_client_id
    SUTRA_CATALOG              = "sutra"
    COMPARISONS_BUCKET         = aws_s3_bucket.reader_state.id
    DISCOVERIES_BUCKET         = aws_s3_bucket.reader_state.id
    DISCOVERIES_KEY            = "discoveries/latest.json"
    ALLOWED_ORIGIN             = "https://${var.frontend_hostname}"
    DUCKDB_EXTENSION_DIRECTORY = "/tmp/duckdb_ext"
  }

  iam_policy = [jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = "sts:GetWebIdentityToken"
        Resource = "*"
        Condition = {
          "ForAllValues:StringEquals" = {
            "sts:IdentityTokenAudience" = "databricks"
          }
        }
      },
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject"]
        Resource = "${aws_s3_bucket.reader_state.arn}/*"
      },
    ]
  })]

  lambdas = {
    reader = {
      package_file                   = "${path.module}/../../dist/sutra-reader-lambda.zip"
      runtime                        = "python3.12"
      handler                        = "api.handler.lambda_handler"
      timeout                        = 60
      memory_size                    = 2048
      ephemeral_storage              = 1024
      reserved_concurrent_executions = 2
      routes = [
        { priority = 420, paths = ["/api/health", "/health"], methods = ["GET", "HEAD"], authenticated = false },
        { priority = 421, paths = ["/api/*", "/source"], methods = ["GET", "HEAD", "OPTIONS"], authenticated = false },
      ]
    }
  }
}

module "frontend" {
  source         = "git::https://github.com/chris-arsenault/ahara-tf-patterns.git//modules/website?ref=2617dd08741f9552ba7d21be6b2e83c00305c2b0"
  prefix         = local.prefix
  hostname       = var.frontend_hostname
  site_directory = "${path.module}/../../frontend/dist"

  runtime_config = {
    apiBaseUrl = "https://${var.api_hostname}"
  }
}

output "reader_url" {
  value = "https://${var.frontend_hostname}"
}

output "api_url" {
  value = "https://${var.api_hostname}"
}

output "reader_state_bucket" {
  value = aws_s3_bucket.reader_state.id
}
