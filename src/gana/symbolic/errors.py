"""Errors for non-numeric symbolic mathematical programs."""

from collections.abc import Iterable


class SymbolicProgramError(RuntimeError):
    """A symbolic formulation cannot be passed to a numerical operation."""


def symbolic_program_error(
    operation: str, symbols: Iterable[str]
) -> SymbolicProgramError:
    """Explain a rejected numerical operation and name its dependencies."""
    detail = ", ".join(sorted(set(symbols))) or "symbolic parameters"
    return SymbolicProgramError(
        f"{operation} is unavailable for a symbolic Gana program "
        f"({detail}). Use .show() or .latex() instead."
    )


def require_numeric_operand(operand, operation: str) -> None:
    """Protect direct native calls without materializing lazy affine rows."""
    state = getattr(operand, "__dict__", None)
    if not state:
        return
    expression = state.get("_symbolic_expr")
    if expression is not None:
        raise symbolic_program_error(operation, expression.symbols)
    if state.get("sym"):
        name = state.get("name") or operand.latex()
        raise symbolic_program_error(operation, (name,))
