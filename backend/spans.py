"""Windows are mechanical retrieval candidates, defined per source in backend/sources and compiled
here for one edition at a time."""

from itertools import groupby

NUMBERS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 8: "eight", 10: "ten", 12: "twelve"}


def edition_spans(db, edition, rule):
    """Windows and their memberships for one edition.

    Windows hold `rule.size` consecutive native units and advance by `rule.stride`. A window never
    crosses a section boundary."""
    rows = db.execute(
        "SELECT id,pos,section,ref FROM units WHERE edition_id=? ORDER BY pos", (edition,)
    ).fetchall()
    spans, members = [], []
    size = NUMBERS.get(rule.size, str(rule.size))
    stride = NUMBERS.get(rule.stride, str(rule.stride))
    # Consecutive positions sharing a section label form one run; a recurring label starts a new run.
    for section, run in groupby(rows, key=lambda r: r["section"]):
        units = [r["id"] for r in run]
        for start in range(0, len(units) - 1, rule.stride):
            window = units[start : start + rule.size]
            key = f"window/{window[0]}"
            spans.append((
                key,
                edition,
                f"{window[0].split('/', 1)[1]} – {window[-1].split('/', 1)[1]}",
                "window",
                f"Up to {size} ordered native units in section {section}, advanced by {stride}.",
            ))
            members.extend((key, unit, i) for i, unit in enumerate(window))
    return spans, members


def parts(db, entity, end=None):
    if entity.startswith("composition/"):
        from .compositions import units

        try:
            return units(db, entity)
        except KeyError as missing:
            raise ValueError(str(missing)) from None
    if entity.startswith("window/"):
        rows = db.execute(
            """SELECT u.* FROM members m JOIN units u ON u.id=m.unit
            WHERE m.span=? ORDER BY m.pos""",
            (entity,),
        ).fetchall()
    else:
        start = db.execute("SELECT * FROM units WHERE id=?", (entity,)).fetchone()
        last = db.execute("SELECT * FROM units WHERE id=?", (end or entity,)).fetchone()
        if (
            not start
            or not last
            or start["edition_id"] != last["edition_id"]
            or start["pos"] > last["pos"]
        ):
            raise ValueError("Choose an ordered range in one edition.")
        rows = db.execute(
            "SELECT * FROM units WHERE edition_id=? AND pos BETWEEN ? AND ? ORDER BY pos",
            (start["edition_id"], start["pos"], last["pos"]),
        ).fetchall()
    if not rows:
        raise ValueError("Unknown passage or window.")
    if end and not entity.startswith("window/"):
        for before, after in zip(rows, rows[1:]):
            a, b = before["section"], after["section"]
            if a.isdigit() and b.isdigit() and int(b) > int(a) + 1:
                raise ValueError(
                    f"The corpus skips sections between {a} and {b}. Choose a contiguous range."
                )
    return [dict(r) for r in rows]


def span_text(rows):
    return "\n".join(r["text"] for r in rows)
