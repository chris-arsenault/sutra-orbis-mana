"""The contract between one source file and the pipeline.

Each module in backend/sources describes one upstream source: the editions it supplies and the
rules that turn its pinned artifacts into native units, windows and alignments.

Required module attributes:
  EDITIONS                  list[Edition]
  units(edition, raw)       yields (section, ref, text) or (section, ref, text, locator dict)
  inventory(edition, raw, rows) -> int
                            expected native record count from an independent reading of the
                            artifact; raises ValueError when the extracted rows disagree

Optional module attributes:
  WINDOWS                   Windows, or a function edition -> Windows
  ALIGN                     function edition -> alignment key or None. Editions sharing a key
                            and a native reference are aligned witnesses of the same text.
  GAPS                     list[str] coverage notes shown in the catalog
  EMPTY_OK, BLANK_OK        accept an edition without units, or with only blank units
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Edition:
    id: str
    work: str
    tradition: str
    family: str
    edition: str
    language: str
    status: str
    rights: str
    url: str
    sha256: str = ""
    # Source-specific extraction parameters, such as printed page ranges.
    params: tuple = ()


@dataclass(frozen=True)
class Windows:
    """Mechanical retrieval candidates: `size` consecutive native units, advancing by `stride`.

    Windows never cross a section boundary or skip a native unit."""

    size: int = 6
    stride: int = 3
