"""Named edition sets that experiments run on.

A slice's role says what its results may be used for. Smoke slices exercise the experiment job
and support no research claim. Development slices are where methods are built and tuned. Holdout
slices are for the final evaluation of a method fixed on development slices; the experiment and
evaluate jobs run them only with `holdout`, so tuning cannot reach them by accident.
"""

from dataclasses import dataclass

from .initial import DEVELOPMENT, HELD_OUT, INITIAL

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
              "Four short editions of four traditions; exercises the experiment job, not a research sample."),
        Slice("dev", "dev", DEVELOPMENT, "The initial set's development works (sutra/initial.py)."),
        Slice("holdout", "holdout", HELD_OUT, "The initial set's held-out works, for evaluating fixed methods."),
    )
}

for _slice in SLICES.values():
    if _slice.role not in ROLES:
        raise ValueError(f"Slice {_slice.name}: unknown role {_slice.role}")
    if outside := [e for e in _slice.editions if e not in INITIAL]:
        raise ValueError(f"Slice {_slice.name}: editions outside the initial set {outside}")
    if _slice.role != "holdout" and (held := [e for e in _slice.editions if e in HELD_OUT]):
        raise ValueError(f"Slice {_slice.name}: held-out editions {held}")
