"""Identify unchanged ordered runs inside explicit mixed coordinates."""

from sys import maxsize

# Short runs cost less to handle as ordinary shared labels.
_MIN_RUN = 16


def _length(atoms, start, family, first, verified):
    """Stop at the first edit, gap, or member from a different declaration."""
    if type(family.start) is not int or not (
        0 <= family.start + first <= maxsize - len(atoms)
    ):
        return 0
    low, high = verified.get(family, (0, 0))
    for token in range(start, len(atoms)):
        item = atoms[token]
        pos = first + token - start
        if family.cache.get(pos) is not item:
            return token - start
        if not low <= pos < high and not _standard(item, family, pos):
            return token - start
    return len(atoms) - start


def _standard(item, family, pos):
    """Check mutable fields even if the member still has its birth identity."""
    return (
        item.ordered
        and type(item.parent) is list
        and len(item.parent) == 1
        and item.parent[0] is family.root
        and type(item.pos) is list
        and len(item.pos) == 1
        and type(item.pos[0]) is int
        and item.pos[0] == pos
        and item.name == f"{family.name}[{family.start + pos}]"
    )


class LabelCapture:
    """Share work only while the program owns all the observed members."""

    def __init__(self, *, share=True):
        """Track at most one verified interval per ordered family."""
        self.literals: dict | None = {} if share else None
        self.verified: dict = {}

    def runs(self, atoms):
        """Yield token intervals and their original positions."""
        start = 0
        while start + _MIN_RUN <= len(atoms):
            origin = getattr(atoms[start], "_ordered_origin", None)
            if origin is None or (family := origin[0]()) is None:
                start += 1
                continue
            first = origin[1]
            count = _length(atoms, start, family, first, self.verified)
            if count >= _MIN_RUN:
                self.verified[family] = first, first + count
                yield start, start + count, family, first
            start += max(1, count)
