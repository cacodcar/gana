"""Load the shared sparse transfer or a private named MPS after building."""

import csv
from pathlib import Path

import gurobipy as gp
import numpy as np
from scipy.sparse import csr_matrix

from .native.export import populate_gurobi


def _write(model, path):
    """Emit solver names in their own order and retain the incumbent status."""
    if not model.SolCount:
        return
    status = "optimal" if model.Status == gp.GRB.OPTIMAL else "incumbent"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow((status, model.ObjVal, model.NumVars))
        writer.writerows((v.VarName, v.X) for v in model.getVars())


def _load(directory, env):
    """Close the archive and release the transfer before optimization."""
    archive = directory / "program.npz"
    if not archive.exists():
        return gp.read(str(directory / "program.mps"), env=env)
    model = gp.Model(env=env)
    try:
        with np.load(archive, allow_pickle=False) as data:
            populate_gurobi(model, data, csr_matrix, data["row_ids"])
    except Exception:
        model.dispose()
        raise
    return model


def run_worker(directory: Path, options: dict) -> None:
    """Own the solver environment, license and model for this solve only."""
    try:
        with gp.Env(empty=True) as env:
            for name, value in options.items():
                env.setParam(name, value)
            env.start()
            with _load(directory, env) as model:
                model.optimize()
                _write(model, directory / "primal.csv")
    except gp.GurobiError as error:
        message = f"Isolated Gurobi solve failed ({error})"
        raise RuntimeError(message) from error
