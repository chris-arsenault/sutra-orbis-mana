"""Arguments and session shared by the Databricks job tasks. Each task is a console script of the
wheel, run by a python_wheel_task."""

import argparse

from ..sources import EDITIONS


def arguments(*extra):
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--editions", default="", help="Comma-separated edition IDs; empty selects every edition")
    parser.add_argument("--job-run-id", type=int)
    for name, options in extra:
        parser.add_argument(name, **options)
    args = parser.parse_args()
    chosen = [e.strip() for e in args.editions.split(",") if e.strip()]
    unknown = sorted(set(chosen) - set(EDITIONS))
    if unknown:
        parser.error(f"Unknown editions: {', '.join(unknown)}")
    args.editions = sorted(chosen or EDITIONS)
    return args


def spark():
    # The job runtime provides Spark; local tests never reach it.
    from pyspark.sql import SparkSession

    return SparkSession.builder.getOrCreate()


def volume(catalog, schema, name):
    return f"/Volumes/{catalog}/{schema}/{name}"
