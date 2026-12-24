"""Exact Class-A FP64 numerical & economic accounting parity tests for `icio-silicon`."""

from __future__ import annotations

import json
import pathlib
import subprocess

import numpy as np
import pytest

from baselines.python.icio_oracle import solve_file, solve_icio_numpy
from silicon.icio_io import read_input_bin, read_output_bin, write_input_bin

ROOT = pathlib.Path(__file__).resolve().parents[1]
ARM_BIN = ROOT / "dist" / "icio_arm64"
C_BIN = ROOT / "build" / "icio_c"

REAL_DATASETS = [
    "oecd_icio_2022_8x8",
    "oecd_icio_2022_16x8",
    "oecd_icio_2022_16x16",
    "oecd_icio_2022_32x16",
]


@pytest.mark.parametrize("ds_name", REAL_DATASETS)
def test_real_oecd_icio_parity_and_identities(ds_name: str, tmp_path: pathlib.Path) -> None:
    inp = ROOT / "data" / f"{ds_name}.bin"
    arm_out_p = tmp_path / f"{ds_name}_arm.out.bin"
    c_out_p = tmp_path / f"{ds_name}_c.out.bin"

    subprocess.run([str(ARM_BIN), str(inp), str(arm_out_p)], check=True)
    subprocess.run([str(C_BIN), str(inp), str(c_out_p)], check=True)

    arm = read_output_bin(arm_out_p)
    cb = read_output_bin(c_out_p)
    sp = solve_file(inp, use_scipy_inv=True)
    raw = read_input_bin(inp)

    # 1) Exact Class A Leontief inverse parity (< 1e-12 vs SciPy AND C -O3)
    b_err_sp = float(np.max(np.abs(arm["B"] - sp["B"])))
    b_err_c = float(np.max(np.abs(arm["B"] - cb["B"])))
    assert b_err_sp < 1e-12 and b_err_c < 1e-12

    # 2) Fundamental Leontief accounting identity: v^T B == 1^T
    vb_err = float(np.max(np.abs(arm["vB"] - 1.0)))
    assert (
        arm["max_identity_err"] < 1e-12
        and vb_err < 1e-12
        and abs(arm["max_identity_err"] - vb_err) < 1e-15
    )

    # 3) OECD TiVA-style identities: DVA + FVA == E (sector & country) AND global sum(FVA) == sum(DVX)
    global_e = float(arm["c_E"].sum())
    sec_dva_fva_rel = float(np.max(np.abs(arm["DVA"] + arm["FVA"] - raw["E"]))) / global_e
    ctry_dva_fva_rel = float(np.max(np.abs(arm["c_DVA"] + arm["c_FVA"] - arm["c_E"]))) / global_e
    fva_dvx_rel = abs(float(arm["c_FVA"].sum()) - float(arm["c_DVX"].sum())) / global_e
    assert sec_dva_fva_rel < 1e-12 and ctry_dva_fva_rel < 1e-12 and fva_dvx_rel < 1e-12

    # 4) Exact relative parity on all TiVA and counterfactual arrays vs SciPy AND C
    for key in ("v", "vB", "DVA", "FVA", "DVX", "c_E", "c_DVA", "c_FVA", "c_DVX", "dX", "dVA"):
        scale = max(1.0, float(np.max(np.abs(sp[key]))))
        rel_sp = float(np.max(np.abs(arm[key] - sp[key]))) / scale
        rel_c = float(np.max(np.abs(arm[key] - cb[key]))) / scale
        assert rel_sp < 1e-12 and rel_c < 1e-12, f"{ds_name} {key}: rel_sp={rel_sp}, rel_c={rel_c}"

    # 5) Counterfactual macro identity: sum_c dVA^{(k)}_c == sum_i dY^{(k)}_i
    for k_idx in range(raw["K"]):
        dy_sum = float(raw["dY"][k_idx].sum())
        dva_sum = float(arm["dVA"][k_idx].sum())
        scale = max(1.0, float(np.sum(np.abs(raw["dY"][k_idx]))))
        assert abs(dva_sum - dy_sum) / scale < 1e-12

    # 6) Hardware compute timer sanity
    assert arm["compute_ticks"] > 0 and arm["cntfrq_hz"] > 0 and arm["compute_ms"] > 0.0


def test_odd_dimension_and_zero_shocks_edge_cases(tmp_path: pathlib.Path) -> None:
    """Verify NEON 4-wide/2-wide/1-wide scalar tails on odd C=3, S=5 (N=15) and K=0."""
    # Extract a real 3x5 productive sub-block from the primary OECD ICIO 2022 16x16 table
    raw = read_input_bin(ROOT / "data" / "oecd_icio_2022_16x16.bin")
    c_sub, s_sub = 3, 5
    idx = [ci * 16 + si for ci in range(c_sub) for si in range(s_sub)]
    z_sub = raw["Z"][np.ix_(idx, idx)]
    x_sub = raw["X"][idx]
    va_sub = x_sub - z_sub.sum(axis=0)
    e_sub = raw["E"][idx]

    # Case A: odd N=15 with K=2 shocks
    dy_sub = np.vstack([0.1 * e_sub, -0.05 * e_sub])
    inp_a = tmp_path / "odd_15_k2.bin"
    out_a = tmp_path / "odd_15_k2.out.bin"
    write_input_bin(inp_a, c=c_sub, s=s_sub, z=z_sub, x=x_sub, va=va_sub, e=e_sub, dy=dy_sub)
    subprocess.run([str(ARM_BIN), str(inp_a), str(out_a)], check=True)
    arm_a = read_output_bin(out_a)
    sp_a = solve_icio_numpy(read_input_bin(inp_a), use_scipy_inv=True)

    b_err = float(np.max(np.abs(arm_a["B"] - sp_a["B"])))
    vb_err = float(np.max(np.abs(arm_a["vB"] - 1.0)))
    dx_rel = float(np.max(np.abs(arm_a["dX"] - sp_a["dX"]))) / max(1.0, float(np.max(np.abs(sp_a["dX"]))))
    assert b_err < 1e-12 and vb_err < 1e-12 and dx_rel < 1e-12

    # Case B: odd N=15 with K=0 shocks
    inp_b = tmp_path / "odd_15_k0.bin"
    out_b = tmp_path / "odd_15_k0.out.bin"
    write_input_bin(inp_b, c=c_sub, s=s_sub, z=z_sub, x=x_sub, va=va_sub, e=e_sub, dy=None)
    subprocess.run([str(ARM_BIN), str(inp_b), str(out_b)], check=True)
    arm_b = read_output_bin(out_b)
    assert arm_b["K"] == 0 and arm_b["max_identity_err"] < 1e-12


def test_partial_pivoting_row_exchanges(tmp_path: pathlib.Path) -> None:
    """Force genuine partial-pivoting row exchanges in LU (P != I) and verify < 1e-12 parity."""
    from scipy import linalg as sp_linalg

    c_piv, s_piv = 4, 3
    n_piv = c_piv * s_piv
    rng = np.random.default_rng(20260407)

    # Construct a well-conditioned non-diagonally-dominant M = I - A that requires multiple
    # partial-pivoting row exchanges: set Z[i, i] near X[i] so diagonal M[i, i] is tiny,
    # while permuted off-diagonal entries are large and negative (valid non-negative Z).
    # We keep row/col structure non-singular with moderate condition number and exact VA closure.
    x = np.full(n_piv, 1000.0, dtype=np.float64)
    z = rng.uniform(5.0, 20.0, size=(n_piv, n_piv))
    # Permute columns of dominant weights so off-diagonal |M[p(k), k]| >> |M[k, k]|
    perm = np.roll(np.arange(n_piv), 1)
    for k in range(n_piv):
        z[k, k] = 985.0  # M[k, k] = 1 - 0.985 = 0.015 (small diagonal)
        z[perm[k], k] = 450.0  # M[perm[k], k] = -0.450 (30x larger pivot candidate!)
    va = x - z.sum(axis=0)
    e = rng.uniform(50.0, 200.0, size=n_piv)
    dy = rng.normal(0.0, 25.0, size=(2, n_piv))

    a = z / x[np.newaxis, :]
    m = np.eye(n_piv) - a
    p_mat, _, _ = sp_linalg.lu(m)
    displaced_rows = int(np.sum(np.diag(p_mat) == 0.0))
    assert displaced_rows >= 4, f"Expected >=4 pivoted rows, got {displaced_rows}"
    assert np.linalg.cond(m) < 1e3

    inp = tmp_path / "pivoting_12.bin"
    arm_out_p = tmp_path / "pivoting_12_arm.out.bin"
    c_out_p = tmp_path / "pivoting_12_c.out.bin"
    write_input_bin(inp, c=c_piv, s=s_piv, z=z, x=x, va=va, e=e, dy=dy)

    subprocess.run([str(ARM_BIN), str(inp), str(arm_out_p)], check=True)
    subprocess.run([str(C_BIN), str(inp), str(c_out_p)], check=True)

    arm = read_output_bin(arm_out_p)
    cb = read_output_bin(c_out_p)
    sp = solve_icio_numpy(read_input_bin(inp), use_scipy_inv=True)

    b_err_sp = float(np.max(np.abs(arm["B"] - sp["B"])))
    b_err_c = float(np.max(np.abs(arm["B"] - cb["B"])))
    assert b_err_sp < 1e-12, f"Pivoting ARM64 vs SciPy B error: {b_err_sp}"
    assert b_err_c < 1e-12, f"Pivoting ARM64 vs C B error: {b_err_c}"
    assert arm["max_identity_err"] < 1e-12
    for key in ("DVA", "FVA", "DVX", "dX", "dVA"):
        scale = max(1.0, float(np.max(np.abs(sp[key]))))
        assert float(np.max(np.abs(arm[key] - sp[key]))) / scale < 1e-12
        assert float(np.max(np.abs(arm[key] - cb[key]))) / scale < 1e-12


def test_cli_error_handling(tmp_path: pathlib.Path) -> None:
    # Wrong argc -> exit 1
    p1 = subprocess.run([str(ARM_BIN)], capture_output=True)
    assert p1.returncode == 1

    # Missing file -> exit 2
    p2 = subprocess.run(
        [str(ARM_BIN), str(tmp_path / "nope.bin"), str(tmp_path / "o.bin")],
        capture_output=True,
    )
    assert p2.returncode == 2

    # Bad magic -> exit 3
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"\x00" * 128)
    p3 = subprocess.run([str(ARM_BIN), str(bad), str(tmp_path / "o.bin")], capture_output=True)
    assert p3.returncode == 3


def test_manifest_sha256_integrity() -> None:
    import hashlib

    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    for name, meta in manifest["datasets"].items():
        p = ROOT / "data" / meta["file"]
        assert p.is_file() and p.stat().st_size == meta["bytes"]
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        assert digest == meta["sha256"], f"SHA-256 mismatch for {name}"
