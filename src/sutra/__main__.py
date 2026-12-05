import argparse
import fcntl
import json
from contextlib import closing
from datetime import timedelta

from .corpus import DATA, connect
from .embedding import ACTIVE, DAILY_LIMIT, SPACES, SpendRefused
from .pipeline import STAGES, Build, lineage
from .sources import EDITIONS, SOURCES


def main():
    parser = argparse.ArgumentParser(description="Local comparative text library")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Rebuild stale stages, optionally for selected sources")
    build.add_argument("--source", action="append", default=[], choices=sorted(SOURCES), metavar="SOURCE")
    build.add_argument("--edition", action="append", default=[], metavar="EDITION")
    build.add_argument("--stage", action="append", default=[], choices=STAGES)
    build.add_argument("--force", action="store_true", help="Rerun the selected stages even when current")
    build.add_argument("--dry-run", action="store_true", help="Name each stale stage and why")
    spend = "Dollar limit on paid embedding and generation for this command; paid calls refuse to run without it"
    build.add_argument("--spend-limit", type=float, metavar="USD", help=spend)
    commands.add_parser("status", help="Same as build --dry-run")
    trace = commands.add_parser("lineage", help="Runs behind a passage, span or edition")
    trace.add_argument("entity")
    trace.add_argument("--json", action="store_true")
    serve_ = commands.add_parser("serve")
    serve_.add_argument("--port", type=int, default=8371)
    evaluate_ = commands.add_parser("evaluate", help="Cross-translation and cross-language recovery, and cost projection")
    evaluate_.add_argument("--space", action="append", choices=sorted(SPACES), help="Spaces to test (default: the active one)")
    evaluate_.add_argument("--spend-limit", type=float, metavar="USD", help=spend)
    commands.add_parser("spend", help="Recorded paid embedding and generation by day and model")
    commands.add_parser("verify")
    pair = commands.add_parser("compare", help="Compare two passages or spans and save the dated result")
    pair.add_argument("left")
    pair.add_argument("right")
    pair.add_argument("--end", help="Last unit of a passage range starting at LEFT")
    change = commands.add_parser("diff", help="Changes between two saved comparison runs")
    change.add_argument("before", type=int)
    change.add_argument("after", type=int)
    experiment = commands.add_parser("experiment", help="Research experiments on named slices").add_subparsers(
        dest="action", required=True)
    trial = experiment.add_parser("run", help="Run a module in the Databricks experiment job")
    trial.add_argument("module")
    trial.add_argument("--slice", default="lakehouse-dev")
    trial.add_argument("--snapshot", default="lakehouse-dev-v1", help="Versioned input snapshot name")
    trial.add_argument("--set", action="append", default=[], metavar="PARAM=JSON", help="Override a parameter")
    trial.add_argument("--force", action="store_true", help="Run again even when an identical run finished")
    trial.add_argument("--holdout", action="store_true", help="Allow a holdout slice: final evaluation only")
    listing = experiment.add_parser("list", help="Experiment runs, newest first")
    listing.add_argument("--experiment", metavar="ID")
    shown = experiment.add_parser("show", help="One run's parameters, inputs and statistics")
    shown.add_argument("run", help="Local run ID or Databricks run key")
    experiment.add_parser("slices", help="Named slices and their roles")
    judgment = experiment.add_parser("judge", help="Record an evaluation-only judgment from source review")
    judgment.add_argument("subject")
    judgment.add_argument("verdict")
    judgment.add_argument("--rationale", required=True)
    judgment.add_argument("--evidence", required=True, action="append", metavar="UNIT", help="Cited unit or span id")
    judgment.add_argument("--source", required=True, help="Who judged: agent source review, or a cited scholarly work")
    args = parser.parse_args()

    if args.command == "serve":
        from .server import serve

        serve(args.port)
        return
    if args.command == "experiment" and args.action == "run":
        run_databricks_experiment(parser, args)
        return
    with closing(connect()) as db:
        try:
            run(parser, args, db)
        except SpendRefused as refused:
            raise SystemExit(f"Refused: {refused}") from None


def run(parser, args, db):
    if args.command == "spend":
        rows = db.execute(
            "SELECT substr(at,1,10),space,sum(texts),sum(tokens),sum(usd) FROM spend GROUP BY 1,2 ORDER BY 1,2"
        ).fetchall()
        for day, space, texts, tokens, usd in rows:
            print(f"{day} {space:24} {texts:>9,} texts {tokens:>12,} tokens  ${usd:.4f}")
        print(f"daily limit ${DAILY_LIMIT:.2f}" if rows else "No paid model calls recorded.")
    elif args.command == "verify":
        from .coverage import verify_library

        verify_library(db)
    elif args.command == "evaluate":
        from .evaluation import evaluate

        evaluate(db, args.space or [ACTIVE], args.spend_limit)
    elif args.command == "diff":
        from .comparisons import diff

        print(json.dumps(diff(db, args.before, args.after), ensure_ascii=False, indent=1))
    elif args.command == "compare":
        print_comparison(db, args)
    elif args.command == "experiment":
        experiment_(parser, args, db)
    elif args.command == "lineage":
        report = lineage(db, args.entity)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=1))
        else:
            print_lineage(report)
    else:
        build_(parser, args, db)


def build_(parser, args, db):
    dry = args.command == "status" or args.dry_run
    selected = None
    if args.command == "build" and (args.source or args.edition):
        unknown = [e for e in args.edition if e not in EDITIONS]
        if unknown:
            parser.error("unknown edition " + ", ".join(unknown))
        selected = set(args.edition) | {e.id for s in args.source for e in SOURCES[s].EDITIONS}
    stages = tuple(args.stage) if args.command == "build" and args.stage else STAGES
    with (DATA / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = Build(db, selected, stages, getattr(args, "force", False), dry,
                       spend_limit=getattr(args, "spend_limit", None)).execute()
    if dry:
        for stage, scope, reason in result.plan:
            print(f"{stage:10} {scope:32} {reason}")
        print(f"{len(result.plan)} stale" if result.plan else "Everything is current.")
        if result.paid["texts"]:
            cost = result.budget.cost(result.space, result.paid["tokens"], result.paid["texts"])
            print(f"Paid embedding on {result.space.name}: {result.paid['texts']:,} uncached texts, "
                  f"about {result.paid['tokens']:,} tokens, up to ${cost:.2f}")
        if result.paid["generation_requests"]:
            print(f"Paid generation: {result.paid['generation_requests']:,} uncached requests, "
                  f"up to ${result.paid['generation_usd']:.2f} (stages whose inputs will change are not counted)")
        for r in db.execute("SELECT id,stage,scope,started FROM runs WHERE finished IS NULL"):
            print(f"interrupted run {r[0]}: {r[1]} {r[2]} started {r[3]}; nothing was materialized")
    elif result.budget.spent:
        print(f"Paid model calls spent ${result.budget.spent:.4f}")
    if result.failed:
        raise SystemExit("Inspect failed editions: " + ", ".join(sorted(result.failed)))


def experiment_(parser, args, db):
    from . import harness
    from .slices import SLICES

    if args.action == "slices":
        for s in SLICES.values():
            print(f"{s.name:16} {s.role:8} {', '.join(s.editions)}\n{'':26}{s.note}")
    elif args.action == "judge":
        with db:
            number = harness.record_judgment(db, args.subject, args.verdict, args.rationale, args.evidence, args.source)
        print(f"judgment {number}")
    elif args.action == "show":
        if args.run.isdecimal() and len(args.run) < 64:
            row = db.execute("SELECT * FROM runs WHERE id=? AND stage='experiment'", (args.run,)).fetchone()
        else:
            from .databricks_runs import from_environment

            tracking = from_environment()
            if not tracking:
                parser.error("Databricks experiment tracking is required to show a lakehouse run key")
            try:
                row = tracking.get(args.run)
            except harness.ContractError as error:
                parser.error(str(error))
            row.pop("results")
        if not row:
            parser.error(f"no experiment run {args.run}")
        print(json.dumps({**dict(row), **{k: json.loads(row[k] or "null") for k in ("params", "inputs", "stats")}},
                         ensure_ascii=False, indent=1))
    elif args.action == "list":
        for r in harness.history(db, args.experiment):
            state = r["stats"].get("error") or ("running or interrupted" if not r["finished"] else
                                                json.dumps(r["stats"].get("metrics"), ensure_ascii=False))
            print(f"run {r['id']:>6} {r['started']} {r['scope']:40} {state}")


def run_databricks_experiment(parser, args):
    from databricks.sdk import WorkspaceClient

    overrides = {}
    for item in args.set:
        key, _, value = item.partition("=")
        try:
            overrides[key] = json.loads(value)
        except json.JSONDecodeError:
            parser.error(f"--set {key}: the value is JSON, e.g. 8, \"text\" or [2,4]")

    jobs = WorkspaceClient().jobs
    name = "Sutra Orbis Mana experiments"
    matches = list(jobs.list(name=name))
    if len(matches) != 1:
        parser.error(f"Expected one Databricks job named {name!r}, found {len(matches)}")
    submitted = jobs.run_now(job_id=matches[0].job_id, job_parameters={
        "module": args.module,
        "slice": args.slice,
        "snapshot": args.snapshot,
        "parameters": json.dumps(overrides, ensure_ascii=False),
        "force": str(args.force).lower(),
        "holdout": str(args.holdout).lower(),
    })
    print(jobs.get_run(submitted.run_id).run_page_url, flush=True)
    finished = submitted.result(timeout=timedelta(hours=1))
    output = jobs.get_run_output(finished.tasks[0].run_id)
    print(output.notebook_output.result)


def print_comparison(db, args):
    from .comparisons import saved_compare
    from .embedding import Index

    result = saved_compare(db, Index(db), args.left, args.end, args.right)
    run_ = result["run"]
    print(f"run {run_['run']} · {run_['date']}")
    for method, score in result["scores"].items():
        print(f"  {method:9} {'—' if score is None else f'{score:.4f}'}")
    print(f"  {len(result['pairs'])} ordered pairs")
    if result["changes"]:
        c = result["changes"]
        print(f"changes since run {c['before']['run']} ({c['before']['date']}):")
        for method, s in c["scores"].items():
            print(f"  {method:9} {s['before']} → {s['after']}")
        for side, units in c["units"].items():
            if units["added"] or units["removed"]:
                print(f"  {side}: +{len(units['added'])} −{len(units['removed'])} units")
        print(f"  pairs: +{len(c['pairs']['added'])} −{len(c['pairs']['removed'])}")


def print_lineage(report):
    e = report["edition"]
    print(f"{report['entity']}\n  {e['work']} · {e['edition']} ({e['language']}), source file src/sutra/sources/{e['source']}.py")
    a = report["artifact"]
    print(f"  artifact {a['url']}\n    sha256 {a['sha256']}\n    local  {a['path']}")
    for r in report["runs"]:
        params = r["params"]
        detail = {
            "extract": lambda: f"code {params.get('code', '')[:12]}",
            "spans": lambda: f"windows {params.get('windows')}",
            "embed": lambda: "space " + ", ".join(f"{k}={v}" for k, v in sorted(params["space"].items())),
            "neighbors": lambda: f"top {params.get('top')} in {params.get('rule')}",
        }.get(r["stage"], lambda: "")()
        print(f"  run {r['run']:>6} {r['stage']:10} {r['scope']:28} {r['started']} → {r['finished']}  {detail}")
        if r["stats"]:
            print(f"           {r['stats']}")


if __name__ == "__main__":
    main()
