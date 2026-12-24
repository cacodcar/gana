"""Current declarations determine which numerical operations are available."""

from warnings import catch_warnings, simplefilter

import pytest

from gana import I, P, Prg, T, V, inf
from gana.backends import highs
from gana.backends.native import constraints, export, results
from gana.block.priced import PricedMPLP, PriceProjection
from gana.reduction import reduce_program
from gana.symbolic.errors import SymbolicProgramError
from gana.syms import alpha, eta, theta


def _numeric():
    """Start with an exportable sparse model and one referenced column."""
    model = Prg("guard")
    model.x = V()
    model.cap = model.x <= 4
    model.cost = inf(2 * model.x)
    return model


def test_direct_registration_copies_library_prototypes():
    """Both registration paths give each program its own declaration."""
    first, second = Prg(), Prg()
    first.add_parameter("factor", theta)
    second.rate = theta
    bound = first.parameter_sets[0]
    assert bound.name == "factor" and second.rate.name == "rate"
    assert bound is not second.rate and bound is not theta
    assert bound.latex() == second.rate.latex() == theta.latex()
    assert first.is_symbolic and second.is_symbolic
    with pytest.raises(SymbolicProgramError, match="factor"):
        first._native_export()
    with pytest.raises(ValueError, match="another program"):
        second.add_parameter("foreign", bound)
    assert first.n_parameter_sets == second.n_parameter_sets == 1


def test_expression_replacements_remain_lazy_and_keep_row_numbers():
    """A change of expression kind must leave untouched rows unprojected."""
    model = Prg(overwrite=True)
    model.i = I(size=1000)
    model.x = V(model.i)
    model.base = model.x + 1
    model.first = model.x == 2
    model.cap = model.x <= 4
    model.cap.categorize("Capacity")
    model.base = theta * model.x
    model.cap = model.x <= eta
    assert model.is_symbolic
    assert model.cap.category == "Capacity"
    assert not model.base._symbolic_rows and not model.cap._symbolic_rows
    row = model.cap[5]
    assert row.n == 5
    model.first = model.x <= alpha
    assert row.n == 1005 and model.cap[5] is row
    assert len(model.cap._symbolic_rows) == 1
    with pytest.raises(SymbolicProgramError, match=r"alpha.*eta.*theta"):
        _ = model.A_sparse
    model.base = 3 * model.x
    model.first = model.x == 1
    assert model.is_symbolic
    model.cap = model.x <= 6
    assert not model.is_symbolic
    assert model.B == [6] * 1000 + [1] * 1000


@pytest.mark.parametrize("kind", ["function", "constraint"])
def test_replacing_each_alias_preserves_other_symbolic_declarations(kind):
    """A shared display object can occupy two independent registry slots."""
    model = Prg(overwrite=True)
    model.x = V()
    constraint = kind == "constraint"
    model.first = model.x <= theta if constraint else theta * model.x
    model.alias = model.first
    model.first = model.x <= 4 if constraint else 4 * model.x
    with pytest.raises(SymbolicProgramError, match="theta"):
        model.crumple()
    model.alias = model.x <= 3 if constraint else 3 * model.x
    assert not model.is_symbolic
    if constraint:
        assert model.B == [4, 3]
    else:
        assert [f.A for f in model.functions] == [[4], [3]]


def test_objective_history_and_independent_function_registration():
    """Replacing an objective alone cannot remove a named symbolic function."""
    model = Prg(overwrite=True)
    model.x = V()
    model.tariff = theta * model.x
    model.target = inf(model.tariff)
    original = model.target
    model.target = inf(3 * model.x)
    assert model.objectives[0] is original
    assert model.is_symbolic
    model.tariff = 5 * model.x
    assert not model.is_symbolic
    assert model.C == [3]
    model._load_values(({"V0": 2}, 6))
    assert model.obj() == 6


def test_objective_registered_under_another_name_still_gates():
    """A symbolic objective under a distinct name remains a declaration."""
    model = Prg()
    model.x = V()
    model.old = inf(eta * model.x)
    model.new = inf(3 * model.x)
    assert model.is_symbolic
    model.old = inf(4 * model.x)
    assert not model.is_symbolic and model.C == [4]
    model.add_objective(inf(alpha * model.x))
    with pytest.raises(SymbolicProgramError, match="alpha"):
        model.opt()
    model.add_objective(inf(8 * model.x))
    assert not model.is_symbolic and model.C == [8]


@pytest.mark.parametrize("item", ["cap", "cost"])
def test_current_expression_reference_is_checked_even_after_edits(item):
    """A stale numeric cache cannot conceal a newly symbolic reference."""
    model = _numeric()
    model._native_export()
    with pytest.raises(TypeError):
        getattr(model, item).function = theta * model.x
    model.overwrite = True
    if item == "cost":
        model.cost = inf(theta * model.x)
    else:
        model.cap = theta * model.x <= 4
    with pytest.raises(SymbolicProgramError, match="theta"):
        export.build(model)


def test_mode_changes_preserve_aliases_and_expression_snapshots():
    """Alias identity survives a round trip between native and display data."""
    model = _numeric()
    model.rate = P(_=3, mutable=True)
    model.alias = model.rate
    values = model.rate._
    model.cost = inf(model.rate * model.x)
    with pytest.warns(UserWarning, match="overwritten"):
        model.alias |= P(sym=True, ltx=r"\rho")
    assert model.rate is model.alias and model.alias.sym
    assert model.rate.latex() == r"\rho" and list(model.alias) == [None]
    assert "_native_storage" not in vars(model.rate)
    values[0] = 99
    with pytest.raises(TypeError):
        float(model.alias)
    model.overwrite = True
    model.cap = model.x <= model.alias
    with pytest.warns(UserWarning, match="overwritten"):
        model.rate |= P(_=7)
    assert not model.rate.sym and model.alias is model.rate
    with pytest.raises(SymbolicProgramError, match="rate"):
        _ = model.A
    model.cap = model.x <= model.alias
    assert model.B == [7] and model.C == [3]


def test_mutable_symbolic_leaf_growth_and_failed_updates_are_atomic():
    """Insert, update or reject values before changing a declaration."""
    model = Prg()
    model.first = I("a", "b")
    model.next = I("b", "c")
    model.rate = P(model.first, sym=True, mutable=True, ltx=r"\rho")
    with pytest.warns(UserWarning):
        model.rate |= P(model.first, sym=True)
    assert r"\rho" in model.rate.latex()
    with pytest.raises(ValueError, match="full domain"):
        model.rate |= P(model.next, _=[4, 5])
    with catch_warnings():
        simplefilter("error", UserWarning)
        with pytest.raises(UserWarning):
            model.rate |= P(model.next, sym=True)
    assert list(model.rate) == [None, None]
    with pytest.warns(UserWarning):
        model.rate |= P(model.next, sym=True)
    assert list(model.rate) == [None] * 3
    assert model.is_symbolic and model.n_parameter_sets == 1
    model.rate.instantiate(_=[1, 4, 5])
    assert list(model.rate) == [1, 4, 5]


def test_mutable_replacement_by_derived_parameter():
    """Names in diagnostics must follow the current syntax tree."""
    model = Prg()
    model.price = P(sym=True, mutable=True)
    with pytest.warns(UserWarning):
        model.price |= theta + eta
    with pytest.raises(SymbolicProgramError, match=r"eta.*theta") as error:
        model.solve()
    assert "price" not in str(error.value)
    with pytest.warns(UserWarning):
        model.price |= P(_=3)
    assert not model.is_symbolic and list(model.price) == [3]


@pytest.mark.parametrize(
    "field",
    ["P", "Z", "NN", "CrA", "CrB", "A_with_NN", "B_with_NN"],
)
def test_auxiliary_matrices_block_unassigned_symbols(field):
    """Even unused symbolic parameters opt out of compilation."""
    model = _numeric()
    model.tax = P(sym=True)
    with pytest.raises(SymbolicProgramError, match="tax"):
        getattr(model, field)


@pytest.mark.parametrize(
    "method",
    [
        "make_A_df",
        "make_B_df",
        "make_C_df",
        "make_df",
        "make_CrA_df",
        "make_CrB_df",
        "make_F_df",
    ],
)
def test_dataframes_stop_before_generating_labels(method):
    """Long labels would otherwise force a compatibility row projection."""
    model = _numeric()
    model.rate = alpha
    with pytest.raises(SymbolicProgramError, match=method):
        getattr(model, method)(longname=True)
    assert "_native_rows" not in vars(model.cap)


def _forbidden(*_args, **_kwargs):
    """Fail on filesystem setup or solver initialization, even if transient."""
    pytest.fail("A blocked numerical entry point performed work")


@pytest.mark.parametrize("value", [None, 0, 3])
def test_direct_numerical_adapters_reject_cached_exports(
    tmp_path, monkeypatch, value
):
    """A valid older snapshot gives no authority to solve the edited model."""
    monkeypatch.chdir(tmp_path)
    model = _numeric()
    snapshot = model._native_export()
    assert snapshot is not None
    if value is not None:
        with pytest.raises(ValueError):
            model.tax = P(sym=True, _=value)
    model.tax = P(sym=True)
    monkeypatch.setattr(highs, "TemporaryDirectory", _forbidden)
    monkeypatch.setattr(model, "_highs_backend", _forbidden)
    monkeypatch.setattr("gana.block.program.GPModel", _forbidden)
    monkeypatch.setattr("gana.block.program.MPLP_Program", _forbidden)
    for run in (
        lambda: highs.build(model, snapshot),
        lambda: highs.prepare(model),
        lambda: constraints.compile_program(model),
        lambda: constraints.compile_program(model, theta=True),
        lambda: export.build(model),
        lambda: export.renumber(model),
        lambda: results.load(model, snapshot, {"V0": 2}, 4),
        lambda: model._load_values(({"V0": 2}, 4), snapshot),
        lambda: model._build_gurobi(snapshot),
        lambda: model._write_native_mps(snapshot, "cached"),
        lambda: reduce_program(model, _forbidden, aggressive=True),
        lambda: PriceProjection(model),
        lambda: PricedMPLP(model),
        model.opt,
        model.ppopt,
        model.solve,
    ):
        with pytest.raises(SymbolicProgramError, match="tax") as error:
            run()
        assert ".show()" in str(error.value) and ".latex()" in str(error.value)
    assert not list(tmp_path.iterdir())
    assert not model.X and not model.solutions and not model.formulations
    assert not model.x[0].X and model.cost.X == {}


@pytest.mark.parametrize("method", ["eval", "obj", "output", "draw"])
def test_numerical_results_stop_before_solving_or_displaying(method):
    """No generated arrays, figures, or evaluation history are permitted."""
    model = _numeric()
    model.rate = theta
    with pytest.raises(SymbolicProgramError, match=method):
        getattr(model, method)()
    assert model.n_evaluation == model.evaluation == {}


def test_recovery_stops_before_checking_the_reduced_model():
    """Both recovery methods reject stale results on a symbolic model."""
    child = _numeric().crumple()
    child.rate = theta
    report = child.crumple_report
    with pytest.raises(SymbolicProgramError):
        child.recover([])
    with pytest.raises(SymbolicProgramError):
        report.recover(child, [])
    with pytest.raises(SymbolicProgramError):
        report.validate(child)


def test_symbolic_price_multiplier_cannot_be_hidden_in_a_numeric_term():
    """Prices accept a numerical scale and keep T semantics independent."""
    model = _numeric()
    model.account = V()
    model.price = T(_=(1, 5))
    multiplier = P(sym=True, name="markup")
    with pytest.raises(SymbolicProgramError, match="markup"):
        model.add_price(
            model.account, model.x, model.price, multiplier=multiplier
        )
    assert not model.is_symbolic and "unit_prices" not in vars(model)


@pytest.mark.parametrize(
    "edit",
    [
        lambda m, p: setattr(m.cap[0], "function", p * m.x),
        lambda m, p: m.cap[0].A.__setitem__(0, p),
        lambda m, p: setattr(m.cap[0].function, "B", p),
        lambda m, p: setattr(m.cost, "constant", p),
        lambda m, p: setattr(m.cost, "C", [p]),
        lambda m, p: setattr(m.named[0], "one", p),
        lambda m, p: setattr(m.named[0], "two", p),
    ],
)
def test_mutable_compatibility_rows_block_export(edit, tmp_path, monkeypatch):
    """An edit to a projected scalar must be detected before MPS opens."""
    monkeypatch.chdir(tmp_path)
    model = _numeric()
    model.named = model.x + 1
    tax = P(sym=True, name="tax")
    with pytest.raises(TypeError):
        edit(model, tax)
    assert not model.is_symbolic
    model.taxed = tax * model.x
    assert model.is_symbolic
    with pytest.raises(SymbolicProgramError, match="tax"):
        model.mps()
    assert not list(tmp_path.iterdir())


def test_rebinding_an_objective_cannot_hide_a_registered_function():
    """Historical display slots belong to the originally registered root."""
    model = _numeric()
    model.tariff = theta * model.x
    with pytest.raises(TypeError):
        model.cost.function = model.tariff
    model.cost = inf(model.tariff)
    model.cost = inf(3 * model.x)
    with pytest.raises(SymbolicProgramError, match="theta"):
        _ = model.C


@pytest.mark.parametrize("kind", ["function", "constraint"])
def test_switching_one_numeric_alias_to_symbolic_preserves_the_other(kind):
    """A mode change must retain both independently replaceable slots."""
    model = Prg(overwrite=True)
    model.x = V()
    constraint = kind == "constraint"
    model.first = model.x <= 2 if constraint else 2 * model.x
    model.alias = model.first
    model.first = model.x <= theta if constraint else theta * model.x
    assert model.is_symbolic
    if constraint:
        assert len(model.x[0].cons_by) == 1
    model.alias = model.x <= eta if constraint else eta * model.x
    with pytest.raises(SymbolicProgramError, match=r"eta.*theta"):
        _ = model.B
    model.first = model.x <= 4 if constraint else 4 * model.x
    model.alias = model.x <= 5 if constraint else 5 * model.x
    assert not model.is_symbolic
    if constraint:
        assert model.B == [4, 5]
    else:
        assert [f.A for f in model.functions] == [[4], [5]]
