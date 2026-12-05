"""Named edition sets that experiments run on.

A slice's role says what its results may be used for. Smoke slices exercise the harness and
support no research claim. Development slices are where methods are built and tuned. Holdout
slices are for the final evaluation of a method fixed on development slices; the harness runs
them only when asked explicitly, so tuning cannot reach them by accident.
"""

from dataclasses import dataclass

from .sources import EDITIONS

ROLES = ("smoke", "dev", "holdout")


@dataclass(frozen=True)
class Slice:
    name: str
    role: str
    editions: tuple
    note: str


SLICES = {
    s.name: s
    for s in (
        Slice("smoke", "smoke", ("analects-legge", "bundahishn", "dao", "dead"),
              "The editions embedded in the active space; exercises the harness, not a research sample."),
        Slice("lakehouse-dev", "smoke", ("analects-legge", "dao", "dead"),
              "Public-domain editions with existing vectors for verifying the lakehouse input path."),
        Slice("development", "dev", ("analects-legge", "dao", "dead"),
              "Public-domain English editions with cached vectors, participants and events."),
    )
}

for _slice in SLICES.values():
    if _slice.role not in ROLES:
        raise ValueError(f"Slice {_slice.name}: unknown role {_slice.role}")
    if unknown := [e for e in _slice.editions if e not in EDITIONS]:
        raise ValueError(f"Slice {_slice.name}: unknown editions {unknown}")
