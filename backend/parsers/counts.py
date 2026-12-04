"""Inventory checks shared by source files."""


def exact(edition, expected, rows):
    """Rows must match an independently read (reference, text) sequence from the artifact."""
    if expected != [(r[1], r[2]) for r in rows]:
        raise ValueError(
            f"{edition.id} passages differ from the source in references, order or text"
        )
    return len(expected)


def counted(edition, expected, rows):
    """Rows must match an independent record count and carry distinct references."""
    refs = [r[1] for r in rows]
    if expected != len(rows) or len(set(refs)) != len(refs):
        raise ValueError(
            f"{edition.id}: {len(rows)} records, {len(set(refs))} distinct references, expected {expected}"
        )
    return expected


def references(edition, required, rows):
    """Rows must carry exactly the references the artifact lists, in order."""
    if [r[1] for r in rows] != required:
        raise ValueError(f"{edition.work} references differ from the source inventory")
    return len(required)
