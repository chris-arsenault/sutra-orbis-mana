"""One module per upstream source. See sutra/source.py for the contract."""

import hashlib
import importlib
import pkgutil
import sys
from pathlib import Path
from types import ModuleType

from ..source import Windows

PACKAGE = Path(__file__).parent


def _load():
    sources = {}
    for info in sorted(pkgutil.iter_modules([str(PACKAGE)]), key=lambda i: i.name):
        module = importlib.import_module(f"{__name__}.{info.name}")
        for name in ("EDITIONS", "units", "inventory"):
            if not hasattr(module, name):
                raise TypeError(f"Source {info.name} lacks {name}")
        sources[info.name] = module
    return sources


SOURCES = _load()
EDITIONS = {}
SOURCE_OF = {}
for _name, _module in SOURCES.items():
    for _edition in _module.EDITIONS:
        if _edition.id in EDITIONS:
            raise ValueError(f"Edition {_edition.id} is defined in two sources")
        EDITIONS[_edition.id] = _edition
        SOURCE_OF[_edition.id] = _name


def native_rows(edition, raw):
    """Units as (section, ref, text, locator) after the contract checks every source shares."""
    module = SOURCES[SOURCE_OF[edition.id]]
    rows = [tuple(r) + (None,) * (4 - len(r)) for r in module.units(edition, raw)]
    if any(not ref or not isinstance(text, str) for _, ref, text, _ in rows):
        raise ValueError("Missing native units or references")
    if not rows and not getattr(module, "EMPTY_OK", False):
        raise ValueError("The source yielded no native units")
    if rows and not getattr(module, "BLANK_OK", False) and not any(t.strip() for _, _, t, _ in rows):
        raise ValueError("Every native unit is blank")
    return rows


def windows(edition):
    rule = getattr(SOURCES[SOURCE_OF[edition.id]], "WINDOWS", Windows())
    return rule(edition) if callable(rule) else rule


def alignment(edition):
    """Alignment key, namespaced by source so two sources never align by accident."""
    rule = getattr(SOURCES[SOURCE_OF[edition.id]], "ALIGN", None)
    key = rule(edition) if rule else None
    return f"{SOURCE_OF[edition.id]}:{key}" if key else None


def code_digest(source):
    """sha256 over the source file and every shared parser module it uses."""
    module = SOURCES[source]
    files = {Path(module.__file__)}
    for value in vars(module).values():
        owner = value if isinstance(value, ModuleType) else sys.modules.get(getattr(value, "__module__", ""))
        if owner and owner.__name__.startswith("sutra.parsers"):
            files.add(Path(owner.__file__))
            # Parser modules may build on one another.
            for dep in vars(owner).values():
                inner = sys.modules.get(getattr(dep, "__module__", "")) if not isinstance(dep, ModuleType) else dep
                if inner and inner.__name__.startswith("sutra.parsers"):
                    files.add(Path(inner.__file__))
    files.add(Path(__file__).parent.parent / "source.py")
    h = hashlib.sha256()
    root = Path(__file__).parents[2]
    for path in sorted(files):
        h.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    return h.hexdigest()
