"""Translation batch files from Claude Code sessions (translation.md), checked before loading.

A pure function over the batch lines, the current units and the translations already loaded: the
corpus job's load_translations task writes what it returns, and unit tests run it on fixtures.
"""

import json
import re
from dataclasses import dataclass
from datetime import date
from importlib.resources import files

FIELDS = ("unit_id", "input_sha", "text", "translator", "instructions", "translated_on")


def instructions_version():
    """`translation.md vN`, from the Version line of the shipped instructions."""
    text = files("sutra").joinpath("translation.md").read_text()
    return f"translation.md v{re.search(r'^Version: (\d+)$', text, re.MULTILINE).group(1)}"


@dataclass
class Checked:
    rows: list      # new rows to insert
    skipped: int    # identical to a translation already loaded
    errors: list    # reasons the batch is rejected; rows is empty when there are any


def parse_lines(raw):
    """Rows of a JSON Lines batch; a malformed line is an error, not a skipped row."""
    rows, errors = [], []
    for n, line in enumerate(raw.decode().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            errors.append(f"line {n}: not JSON ({error.msg})")
            continue
        if not isinstance(row, dict) or set(row) != set(FIELDS):
            errors.append(f"line {n}: fields must be exactly {', '.join(FIELDS)}")
            continue
        rows.append(row)
    return rows, errors


def check(rows, units, loaded):
    """Rows to load from one batch.

    units maps unit_id to (edition_id, current input_sha); loaded maps (input_sha, translator) to
    the text already loaded. The batch is all or nothing: any error rejects every row."""
    errors, new, skipped, seen = [], [], 0, set()
    for n, row in enumerate(rows, 1):
        unit = units.get(row["unit_id"])
        text = row["text"].strip() if isinstance(row["text"], str) else ""
        if unit is None:
            errors.append(f"row {n}: unknown unit {row['unit_id']}")
            continue
        if unit[1] != row["input_sha"]:
            errors.append(f"row {n}: {row['unit_id']} text changed since it was listed (input_sha differs)")
            continue
        if not text:
            errors.append(f"row {n}: {row['unit_id']} has an empty translation")
            continue
        if not str(row["translator"]).strip() or not str(row["instructions"]).strip():
            errors.append(f"row {n}: translator and instructions are required")
            continue
        try:
            translated_on = date.fromisoformat(row["translated_on"])
        except (TypeError, ValueError):
            errors.append(f"row {n}: translated_on is not a YYYY-MM-DD date")
            continue
        key = (row["input_sha"], row["translator"])
        if key in seen:
            errors.append(f"row {n}: {row['unit_id']} is translated twice in this batch")
            continue
        seen.add(key)
        if key in loaded:
            if loaded[key] != text:
                errors.append(f"row {n}: {row['unit_id']} already has a different translation by {row['translator']}")
            else:
                skipped += 1
            continue
        new.append({"input_sha": row["input_sha"], "unit_id": row["unit_id"], "edition_id": unit[0],
                    "translator": row["translator"], "instructions": row["instructions"], "text": text,
                    "translated_on": translated_on})
    return Checked([] if errors else new, skipped, errors)
