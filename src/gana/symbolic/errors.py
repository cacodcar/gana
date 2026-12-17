"""Errors for non-numeric symbolic mathematical programs."""


class SymbolicProgramError(RuntimeError):
    """A symbolic formulation cannot be passed to a numerical operation."""
