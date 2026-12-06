"""Arguments and session shared by the Databricks job tasks. Each task is a console script of the
wheel, run by a python_wheel_task."""

import argparse

from ..initial import INITIAL
from ..sources import EDITIONS


def selection(value):
    """The editions a run names, or the initial set when it names none. Editions outside the
    initial set are refused (sutra/initial.py)."""
    chosen = [e.strip() for e in value.split(",") if e.strip()]
    if unknown := sorted(set(chosen) - set(EDITIONS)):
        raise ValueError(f"Unknown editions: {', '.join(unknown)}")
    if outside := sorted(set(chosen) - INITIAL):
        raise ValueError(f"Not in the initial set (sutra/initial.py): {', '.join(outside)}")
    return sorted(chosen or INITIAL)


def arguments(*extra):
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--editions", default="",
                        help="Comma-separated edition IDs of the initial set; empty selects the initial set")
    parser.add_argument("--job-run-id", type=int)
    for name, options in extra:
        parser.add_argument(name, **options)
    args = parser.parse_args()
    try:
        args.editions = selection(args.editions)
    except ValueError as error:
        parser.error(str(error))
    return args


def spark():
    # The job runtime provides Spark; local tests never reach it.
    from pyspark.sql import SparkSession

    return SparkSession.builder.getOrCreate()


def volume(catalog, schema, name):
    return f"/Volumes/{catalog}/{schema}/{name}"
