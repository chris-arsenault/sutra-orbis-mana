"""An edition as an ordered sequence of embedded native units."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Sequence:
    edition: str
    units: list            # unit ids with text, in source order
    positions: np.ndarray  # their source positions
    texts: list
    sections: list
    vectors: np.ndarray    # (n, d) unit vectors, rows of unit length
    weights: np.ndarray    # characters of text per unit, for weighted pooling

    def __len__(self):
        return len(self.units)

    def pooled(self, start, stop):
        """Weighted mean vector of units [start, stop), normalized."""
        total = self.weights[start:stop] @ self.vectors[start:stop]
        return total / (np.linalg.norm(total) or 1.0)

    def pooled_members(self, indices):
        """Weighted mean vector of the units at these indices (a discontinuous span), normalized."""
        indices = np.asarray(indices, dtype=int)
        total = self.weights[indices] @ self.vectors[indices]
        return total / (np.linalg.norm(total) or 1.0)


def build(edition, units, vectors):
    """A sequence from unit rows (id, pos, section, text) in source order and an entity→vector map.
    Blank units are not part of the sequence. A unit with text and no vector is an error: the
    sequence would silently lose text."""
    kept = [u for u in units if u["text"].strip()]
    missing = [u["id"] for u in kept if u["id"] not in vectors]
    if missing:
        raise ValueError(f"{edition}: {len(missing)} units with text have no vector, e.g. {missing[0]}")
    if not kept:
        raise ValueError(f"{edition} has no units with text")
    matrix = np.stack([np.asarray(vectors[u["id"]], dtype=np.float64) for u in kept])
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return Sequence(
        edition, [u["id"] for u in kept], np.array([u["pos"] for u in kept]), [u["text"] for u in kept],
        [u["section"] for u in kept], matrix, np.array([len(u["text"].strip()) for u in kept], dtype=np.float64),
    )
