"""Coordinate updates are committed by the program owning the target name."""

from dataclasses import dataclass


@dataclass(frozen=True, eq=False)
class Merge:
    """Keep the target intact until Python assigns the result back to Prg."""

    target: object
    incoming: object


class Mergeable:
    """Allow an owned family to receive an explicit coordinate update."""

    def __ior__(self, incoming):
        """Stage a merge for validation by the owner."""
        return Merge(self, incoming)
