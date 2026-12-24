"""NumPy / SciPy (Apple Accelerate BLAS/LAPACK) reference oracle for ICIO Leontief + OECD TiVA."""

from __future__ import annotations

import pathlib
import sys
import time
from typing import Any

import numpy as np

from silicon.icio_io import read_input_bin, write_output_bin


def solve_icio_numpy(data: dict[str, Any], use_scipy_inv: bool = False) -> dict[str, Any]:
    """Compute exact Leontief inverse (I - A)^{-1}, OECD TiVA-style GVC metrics, and shocks.

    Uses Apple Accelerate BLAS/LAPACK via `numpy.linalg.solve` (default) or `scipy.linalg.inv`.
    SciPy is imported lazily only when `use_scipy_inv=True` so the NumPy CLI path pays zero
    SciPy import overhead.
    """
    n = int(data["N"])
    c = int(data["C"])
    s = int(data["S"])
    k = int(data["K"])
    z = data["Z"]
    x = data["X"]
    va = data["VA"]
    e = data["E"]
    dy = data["dY"]

    if use_scipy_inv:
        from scipy import linalg as sp_linalg

    t0 = time.perf_counter()

    inv_x = np.where(x > 0.0, 1.0 / np.where(x > 0.0, x, 1.0), 0.0)
    v = va * inv_x
    a = z * inv_x[np.newaxis, :]
    m = np.eye(n, dtype=np.float64) - a

    if use_scipy_inv:
        b = sp_linalg.inv(m)
    else:
        b = np.linalg.solve(m, np.eye(n, dtype=np.float64))

    vb = v @ b
    max_id_err = float(np.max(np.abs(vb - 1.0)))

    # OECD TiVA-style Value-Added in Gross Exports decomposition:
    # T_ij = v_i * B_ij * E_j
    dva_share = np.zeros(n, dtype=np.float64)
    fva_share = np.zeros(n, dtype=np.float64)
    dvx = np.zeros(n, dtype=np.float64)

    for ci in range(c):
        lo = ci * s
        hi = lo + s
        v_c = v[lo:hi]
        # Domestic block: rows [lo:hi], cols [lo:hi]
        dva_share[lo:hi] = v_c @ b[lo:hi, lo:hi]
        # Foreign origins contributing to country ci's exports: rows != [lo:hi], cols [lo:hi]
        if lo > 0:
            fva_share[lo:hi] += v[:lo] @ b[:lo, lo:hi]
        if hi < n:
            fva_share[lo:hi] += v[hi:] @ b[hi:, lo:hi]
        # Forward GVC (DVX): country ci's domestic VA embodied in foreign countries' gross exports
        be_foreign = np.zeros(s, dtype=np.float64)
        if lo > 0:
            be_foreign += b[lo:hi, :lo] @ e[:lo]
        if hi < n:
            be_foreign += b[lo:hi, hi:] @ e[hi:]
        dvx[lo:hi] = v_c * be_foreign

    dva = dva_share * e
    fva = fva_share * e

    c_e = e.reshape(c, s).sum(axis=1)
    c_dva = dva.reshape(c, s).sum(axis=1)
    c_fva = fva.reshape(c, s).sum(axis=1)
    c_dvx = dvx.reshape(c, s).sum(axis=1)

    if k > 0:
        dx = dy @ b.T  # (K, N): each row k is B @ dY[k]
        dva_shock = (dx * v[np.newaxis, :]).reshape(k, c, s).sum(axis=2)
    else:
        dx = np.zeros((0, n), dtype=np.float64)
        dva_shock = np.zeros((0, c), dtype=np.float64)

    t1 = time.perf_counter()

    return {
        "N": n,
        "C": c,
        "S": s,
        "K": k,
        "max_identity_err": max_id_err,
        "compute_ms": (t1 - t0) * 1000.0,
        "B": b,
        "v": v,
        "vB": vb,
        "DVA": dva,
        "FVA": fva,
        "DVX": dvx,
        "c_E": c_e,
        "c_DVA": c_dva,
        "c_FVA": c_fva,
        "c_DVX": c_dvx,
        "dX": dx,
        "dVA": dva_shock,
    }


def solve_file(path: pathlib.Path, use_scipy_inv: bool = False) -> dict[str, Any]:
    return solve_icio_numpy(read_input_bin(path), use_scipy_inv=use_scipy_inv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint matching `<input.bin> <output.out.bin>` contract of `icio_arm64` and `icio_c`."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        sys.stderr.write("Usage: python -m baselines.python.icio_oracle <input.bin> <output.out.bin>\n")
        return 1
    inp_path = pathlib.Path(args[0])
    out_path = pathlib.Path(args[1])
    res = solve_file(inp_path, use_scipy_inv=False)
    write_output_bin(out_path, res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
