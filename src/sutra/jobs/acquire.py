"""Store each selected edition's upstream artifact in the `sources` volume under its SHA-256.

A pinned edition's bytes must match its checksum. An unpinned URL keeps the snapshot recorded in
`bronze.artifacts` unless --refresh is set. Downloads that fail are reported after the others land.
"""

import os
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

from .. import lake
from ..editions import sha256
from ..sources import EDITIONS
from .common import arguments, spark, volume

AGENT = "SutraOrbisMana/1.0 (scholarly text research)"


def fetch(url):
    with urlopen(Request(url, headers={"User-Agent": AGENT}), timeout=120) as response:
        return response.read()


def store(folder, body):
    digest = sha256(body)
    target = folder / digest
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=folder, prefix=".partial-", delete=False) as tmp:
            tmp.write(body)
        os.replace(tmp.name, target)
    return digest


def main():
    args = arguments(("--refresh", {"choices": ["true", "false"], "default": "false",
                                    "help": "Download unpinned URLs again"}))
    args.refresh = args.refresh == "true"
    session = spark()
    lake.ensure(session, args.catalog, "bronze.artifacts")
    folder = Path(volume(args.catalog, "bronze", "sources"))
    recorded = {r.url: r.sha256 for r in session.table(f"{args.catalog}.bronze.artifacts").collect()}

    pins = defaultdict(set)
    for edition in args.editions:
        e = EDITIONS[edition]
        pins[e.url].add(e.sha256)

    acquired, failed = [], []
    for url, pinned in sorted(pins.items()):
        pinned.discard("")
        if len(pinned) > 1:
            failed.append((url, "editions pin different checksums for one URL"))
            continue
        want = next(iter(pinned), None) or (None if args.refresh else recorded.get(url))
        if want and (folder / want).exists():
            if recorded.get(url) != want:
                acquired.append((url, want, (folder / want).stat().st_size))
            continue
        try:
            body = fetch(url)
        except OSError as error:
            failed.append((url, f"{type(error).__name__}: {error}"))
            continue
        if pinned and sha256(body) not in pinned:
            failed.append((url, "bytes differ from the pinned checksum"))
            continue
        acquired.append((url, store(folder, body), len(body)))
        print(f"acquired {url}", flush=True)

    if acquired:
        now = datetime.now(timezone.utc)
        rows = [{"url": u, "sha256": s, "bytes": n, "acquired_at": now, "job_run_id": args.job_run_id}
                for u, s, n in acquired]
        lake.replace(session, args.catalog, "bronze.artifacts", rows, "url", [r["url"] for r in rows])
    print(f"{len(acquired)} artifacts recorded, {len(pins) - len(acquired) - len(failed)} already current")
    for url, reason in failed:
        print(f"failed {url}: {reason}", file=sys.stderr)
    if failed:
        raise SystemExit(f"{len(failed)} artifacts could not be acquired")


if __name__ == "__main__":
    main()
