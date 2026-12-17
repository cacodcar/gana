"""Only exported Greek symbols can be restored by name."""

from copy import copy

import pytest

from gana import syms
from gana.syms import _resolve_symbol


@pytest.mark.parametrize("name", syms.__all__)
def test_restore_predefined_symbol(name):
    """Each exported name resolves to its canonical immutable prototype."""
    symbol = _resolve_symbol(name)
    assert symbol.name == name
    assert copy(symbol) is symbol


@pytest.mark.parametrize("name", ["P", "_build", "__builtins__", "unknown"])
def test_reject_non_symbol_names(name):
    """Reject other module attributes as well as unknown names."""
    with pytest.raises(KeyError):
        _resolve_symbol(name)
