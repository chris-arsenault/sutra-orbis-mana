"""Session helper for Claude translations (src/sutra/translation.md), run as the operator.

  pending EDITION[,EDITION...] --translator T [--out FILE]
      Passages with text that have no translation by T, as JSON Lines of unit_id, input_sha,
      edition_id, language, work, ref and text, in source order. Reads through Unity Catalog
      credential vending: no Databricks compute.
  upload FILE
      Check the batch's lines and upload it to the translation_inbox volume through the Files
      API. The next corpus run loads it.

In this environment run it through `with-cred --`, which supplies the operator credential.
"""

import argparse
import json
import sys
from pathlib import Path

from databricks.sdk import WorkspaceClient

from sutra.translation_batches import instructions_version, parse_lines
from sutra.uc import CATALOG, connect

INBOX = f"/Volumes/{CATALOG}/enrichment/translation_inbox"


def pending(client, editions, translator, out):
    con = connect(client)
    rows = con.execute(f"""
        SELECT u.id, u.input_sha, u.edition_id, e.language, e.work, u.ref, u.text
        FROM {CATALOG}.silver.units u JOIN {CATALOG}.silver.editions e ON e.id = u.edition_id
        WHERE u.edition_id IN (SELECT unnest(?)) AND trim(u.text) <> ''
          AND NOT EXISTS (SELECT 1 FROM {CATALOG}.enrichment.translations t
                          WHERE t.input_sha = u.input_sha AND t.translator = ?)
        ORDER BY u.edition_id, u.pos""", [editions, translator]).fetchall()
    keys = ("unit_id", "input_sha", "edition_id", "language", "work", "ref", "text")
    for row in rows:
        out.write(json.dumps(dict(zip(keys, row)), ensure_ascii=False) + "\n")
    print(f"{len(rows)} passages need a translation by {translator}", file=sys.stderr)


def upload(client, path):
    rows, errors = parse_lines(path.read_bytes())
    version = instructions_version()
    errors += [f"row {n}: instructions {r['instructions']!r} is not the current {version!r}"
               for n, r in enumerate(rows, 1) if r["instructions"] != version]
    if errors or not rows:
        raise SystemExit("\n".join(errors) or f"{path} has no translations")
    with path.open("rb") as data:
        client.files.upload(f"{INBOX}/{path.name}", data, overwrite=False)
    print(f"uploaded {len(rows)} translations to {INBOX}/{path.name}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("pending")
    listing.add_argument("editions")
    listing.add_argument("--translator", required=True)
    listing.add_argument("--out", type=Path)
    sending = commands.add_parser("upload")
    sending.add_argument("file", type=Path)
    args = parser.parse_args()

    client = WorkspaceClient()
    if args.command == "pending":
        editions = [e.strip() for e in args.editions.split(",") if e.strip()]
        with (args.out.open("w") if args.out else sys.stdout) as out:
            pending(client, editions, args.translator, out)
    else:
        upload(client, args.file)


if __name__ == "__main__":
    main()
