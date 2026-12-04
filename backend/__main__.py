import argparse
import fcntl
import json
from contextlib import closing

from .corpus import DATA, connect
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
    commands.add_parser("status", help="Same as build --dry-run")
    trace = commands.add_parser("lineage", help="Runs behind a passage, span or edition")
    trace.add_argument("entity")
    trace.add_argument("--json", action="store_true")
    serve_ = commands.add_parser("serve")
    serve_.add_argument("--port", type=int, default=8371)
    evaluate_ = commands.add_parser("evaluate")
    evaluate_.add_argument("--language-probe", action="store_true", help="Evaluate Pāli against English with the local embedder")
    commands.add_parser("verify")
    pair = commands.add_parser("compare", help="Compare two passages or spans and save the dated result")
    pair.add_argument("left")
    pair.add_argument("right")
    pair.add_argument("--end", help="Last unit of a passage range starting at LEFT")
    change = commands.add_parser("diff", help="Changes between two saved comparison runs")
    change.add_argument("before", type=int)
    change.add_argument("after", type=int)
    args = parser.parse_args()

    if args.command == "serve":
        from .server import serve

        serve(args.port)
        return
    with closing(connect()) as db:
        if args.command == "verify":
            from .coverage import verify_library

            verify_library(db)
        elif args.command == "evaluate":
            from .evaluation import evaluate

            evaluate(db, args.language_probe)
        elif args.command in ("compare", "diff"):
            from .comparisons import diff, saved_compare
            from .embedding import Index

            if args.command == "diff":
                print(json.dumps(diff(db, args.before, args.after), ensure_ascii=False, indent=1))
                return
            result = saved_compare(db, Index(db), args.left, args.end, args.right)
            run = result["run"]
            print(f"run {run['run']} · {run['date']}")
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
        elif args.command == "lineage":
            report = lineage(db, args.entity)
            if args.json:
                print(json.dumps(report, ensure_ascii=False, indent=1))
            else:
                print_lineage(report)
        else:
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
                result = Build(db, selected, stages, getattr(args, "force", False), dry).execute()
            if dry:
                for stage, scope, reason in result.plan:
                    print(f"{stage:10} {scope:32} {reason}")
                print(f"{len(result.plan)} stale" if result.plan else "Everything is current.")
                for r in db.execute("SELECT id,stage,scope,started FROM runs WHERE finished IS NULL"):
                    print(f"interrupted run {r[0]}: {r[1]} {r[2]} started {r[3]}; nothing was materialized")
            if result.failed:
                raise SystemExit("Inspect failed editions: " + ", ".join(sorted(result.failed)))


def print_lineage(report):
    e = report["edition"]
    print(f"{report['entity']}\n  {e['work']} · {e['edition']} ({e['language']}), source file backend/sources/{e['source']}.py")
    a = report["artifact"]
    print(f"  artifact {a['url']}\n    sha256 {a['sha256']}\n    local  {a['path']}")
    for r in report["runs"]:
        params = r["params"]
        detail = {
            "extract": lambda: f"code {params.get('code', '')[:12]}",
            "spans": lambda: f"windows {params.get('windows')}",
            "embed": lambda: f"model {params['space']['model_id']}@{params['space']['model_sha'][:8]} prefix {params['space']['prefix']!r}",
            "neighbors": lambda: f"top {params.get('top')} in {params.get('rule')}",
        }.get(r["stage"], lambda: "")()
        print(f"  run {r['run']:>6} {r['stage']:10} {r['scope']:28} {r['started']} → {r['finished']}  {detail}")
        if r["stats"]:
            print(f"           {r['stats']}")


if __name__ == "__main__":
    main()
