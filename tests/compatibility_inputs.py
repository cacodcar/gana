"""Build an ordinary declaration to exercise the alternate writer."""

from gana.sets.constraint import C


def materialized(relation):
    """Capture an independent family with the same row numbers and senses."""
    return C(
        relation.function._materialize(), leq=relation.leq, nn=relation.nn
    )
