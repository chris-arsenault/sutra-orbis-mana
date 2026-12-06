"""Stanza participants and events for the selected editions (enrichment.parses).

English editions are read in their own text; other editions through their Claude translation when
every passage has one (sutra/linguistics.py). An edition whose texts and parser match its stored
parse is skipped. Each parse is checked against the recording contract before it is written.
"""

import json
import os
import tempfile
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from .. import lake
from ..discovery import recipe
from ..entities import Stanza, read
from ..linguistics import layer, parser, texts_sha
from ..recording import check_parse
from .common import arguments, spark


def main():
    args = arguments()
    session = spark()
    models = Path(tempfile.mkdtemp(prefix="stanza-"))
    os.environ["HF_HOME"] = str(models / "huggingface")
    extractor = Stanza(model_dir=models / "stanza")
    parser_id, descriptor = parser(extractor)
    import torch

    print(f"{os.cpu_count()} CPUs, {torch.get_num_threads()} torch threads", flush=True)
    chosen = lake.quoted(args.editions)

    languages = {r.id: r.language for r in session.sql(
        f"SELECT id, language FROM {args.catalog}.silver.editions WHERE id IN ({chosen})").collect()}
    units = defaultdict(list)
    for r in session.sql(f"""SELECT id, edition_id, pos, section, ref, text FROM {args.catalog}.silver.units
                             WHERE edition_id IN ({chosen}) ORDER BY edition_id, pos""").collect():
        units[r.edition_id].append({"id": r.id, "pos": r.pos, "section": r.section, "ref": r.ref, "text": r.text})
    translations = defaultdict(lambda: defaultdict(list))
    for r in session.sql(f"""SELECT t.edition_id, t.unit_id, t.translated_on, t.translator, t.text
                             FROM {args.catalog}.enrichment.translations t
                             JOIN {args.catalog}.silver.units u ON u.id = t.unit_id AND u.input_sha = t.input_sha
                             WHERE t.edition_id IN ({chosen})""").collect():
        translations[r.edition_id][r.unit_id].append((r.translated_on, r.translator, r.text))
    stored = {(r.edition_id, r.layer): (r.parser, r.texts_sha) for r in session.sql(
        f"SELECT edition_id, layer, parser, texts_sha FROM {args.catalog}.enrichment.parses "
        f"WHERE edition_id IN ({chosen})").collect()}

    parsed, skipped = 0, []
    for edition in args.editions:
        if edition not in languages:
            skipped.append(f"{edition}: not parsed into silver")
            continue
        found = layer(languages[edition], units[edition], translations[edition], extractor.languages)
        if found is None:
            skipped.append(f"{edition}: {languages[edition]} without a complete translation")
            continue
        name, read_units = found
        digest = texts_sha(read_units)
        if stored.get((edition, name)) == (parser_id, digest):
            continue
        started = time.monotonic()
        chains, mentions, events, statistics = read(read_units, extractor, recipe.ENTITIES["block_chars"])
        seconds = time.monotonic() - started
        words = sum(len(u["text"].split()) for u in read_units)
        statistics = {**statistics, "seconds": round(seconds, 1), "words": words,
                      "words_per_second": round(words / seconds, 1) if seconds else None}
        texts = {u["id"]: u["text"] for u in read_units} if name == "translation" else None
        check_parse(edition, units[edition], chains, mentions, events, texts)
        row = {"edition_id": edition, "layer": name, "parser": parser_id, "descriptor": descriptor,
               "texts_sha": digest, "chains": json.dumps(chains, ensure_ascii=False),
               "mentions": json.dumps(mentions, ensure_ascii=False), "events": json.dumps(events, ensure_ascii=False),
               "statistics": json.dumps(statistics), "parsed_at": datetime.now(UTC), "job_run_id": args.job_run_id}
        lake.replace(session, args.catalog, "enrichment.parses", [row], "edition_id", [edition])
        parsed += 1
        print(f"parsed {edition} ({name}): {statistics}", flush=True)

    for reason in skipped:
        print(f"skipped {reason}", flush=True)
    print(f"parsed {parsed} editions; {len(args.editions) - parsed - len(skipped)} were current", flush=True)


if __name__ == "__main__":
    main()
