"""Optional alignment statistics computed solely from the supplied sequence rows."""

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
TAUS = np.array([1.0, 4.0, 16.0, 64.0])


def profile(wildtype: str, rows: list[str]):
    """Map A3M match columns to the reference. Uncovered positions have zero mass."""
    result = np.zeros((len(wildtype), 23))
    if len(rows) < 2:
        return result

    # In A3M, uppercase residues and '-' occupy columns. Lowercase residues
    # advance the reference coordinate without consuming an alignment column.
    query = rows[0]
    fragment = query.replace("-", "").replace(".", "").upper()
    start = wildtype.find(fragment)
    if not fragment or start < 0 or wildtype.rfind(fragment) != start:
        return result
    mapping = []
    pos = start
    for c in query:
        if c.isupper() or c == "-":
            mapping.append(pos if c != "-" else None)
        if c.isalpha():
            pos += 1

    hits = []
    for row in rows[1:]:
        hit = "".join(c for c in row if c.isupper() or c == "-")
        if len(hit) != len(mapping):
            raise ValueError("Inconsistent match-column count in alignment")
        if row != query and hit != fragment:
            hits.append(hit)
    if not hits or not mapping:
        return result

    # Henikoff & Henikoff (1994), position-based sequence weights.
    matrix = np.frombuffer("".join(hits).encode("ascii"), np.uint8)
    matrix = matrix.reshape(len(hits), len(mapping))
    counts = np.stack([(matrix == ord(c)).sum(axis=0) for c in AA])
    types = (counts > 0).sum(axis=0)
    weights = np.zeros(len(hits))
    for c, count in zip(AA, counts):
        factor = np.divide(
            1.0, types * count, out=np.zeros(len(count)), where=count > 0
        )
        weights += (matrix == ord(c)) @ factor
    if weights.sum() == 0:
        return result

    # Per-column frequencies, Kish effective count, coverage, and entropy.
    for j, p in enumerate(mapping):
        if p is None:
            continue
        col = matrix[:, j]
        hist = np.bincount(col, weights, minlength=256)
        mass = hist[[ord(c) for c in AA]]
        total = mass.sum()
        if total == 0:
            continue
        squared = np.bincount(col, weights**2, minlength=256)
        prob = mass / total
        result[p, :20] = prob
        result[p, 20] = total**2 / squared[[ord(c) for c in AA]].sum()
        result[p, 21] = total / weights.sum()
        result[p, 22] = -prob @ np.log(np.maximum(prob, 1e-300))
    return result


def covariates(row, original, replacement):
    neff, coverage, entropy = row[20:]
    if coverage == 0 or original not in AA or replacement not in AA:
        return np.zeros(8)
    counts = neff * row[:20]
    old = counts[AA.index(original)] + TAUS / 20
    new = counts[AA.index(replacement)] + TAUS / 20
    return np.r_[np.log(new / old), np.log1p(neff), coverage, 1 - coverage, entropy]
