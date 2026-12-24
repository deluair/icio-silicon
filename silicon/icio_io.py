"""Binary wire format for `icio-silicon` (64-byte aligned, zero-copy mmap compatible).

Input format (`*.bin`):
  Header (64 bytes, 8 x uint64 LE):
    [0] magic     = 0x4F49434930303031  ("1000ICIO" LE)
    [1] N         = C * S (total country-sector nodes)
    [2] C         = number of countries/regions
    [3] S         = number of sectors per country
    [4] K         = number of counterfactual final-demand shock vectors
    [5] flags     = 0
    [6] reserved0 = 0
    [7] reserved1 = 0
  Payload (contiguous IEEE-754 FP64 LE):
    Z  [N * N]  intermediate transactions (row=origin, col=destination)
    X  [N]      gross output
    VA [N]      value added (with column closure Z^T 1 + VA = X)
    E  [N]      gross exports per country-sector
    dY [K * N]  counterfactual final-demand shock vectors

Output format (`*.out.bin`):
  Header (64 bytes, 8 x 8-byte LE fields):
    [0] magic            = 0x54554F4F49434931 ("1ICIOOUT" LE)  (uint64)
    [1] N                (uint64)
    [2] C                (uint64)
    [3] S                (uint64)
    [4] K                (uint64)
    [5] max_identity_err (float64: max_j |(v^T B)_j - 1.0|)
    [6] compute_ticks    (uint64: Apple Silicon CNTVCT_EL0 elapsed compute ticks)
    [7] cntfrq_hz        (uint64: Apple Silicon CNTFRQ_EL0 frequency in Hz)
  Payload (contiguous IEEE-754 FP64 LE):
    B     [N * N]  Leontief inverse (I - A)^{-1}
    v     [N]      value-added coefficients v_j = VA_j / X_j
    vB    [N]      column sums (v^T B)_j (identity check: all == 1.0)
    DVA   [N]      Domestic Value Added in gross exports
    FVA   [N]      Foreign Value Added in gross exports (backward GVC)
    DVX   [N]      Domestic VA embodied in foreign gross exports (forward GVC)
    c_E   [C]      country total gross exports
    c_DVA [C]      country total DVA
    c_FVA [C]      country total FVA
    c_DVX [C]      country total DVX
    dX    [K * N]  counterfactual output responses dX = B @ dY
    dVA   [K * C]  counterfactual country value-added responses
"""

from __future__ import annotations

import pathlib
import struct
from typing import Any

INPUT_MAGIC = 0x4F49434930303031
OUTPUT_MAGIC = 0x54554F4F49434931
HEADER_BYTES = 64


def expected_input_bytes(n: int, k: int) -> int:
    return HEADER_BYTES + (n * n + 3 * n + k * n) * 8


def expected_output_bytes(n: int, c: int, k: int) -> int:
    return HEADER_BYTES + (n * n + 5 * n + 4 * c + k * n + k * c) * 8


def write_input_bin(
    path: pathlib.Path,
    *,
    c: int,
    s: int,
    z: Any,
    x: Any,
    va: Any,
    e: Any,
    dy: Any | None = None,
) -> int:
    """Write a 64-byte-header ICIO binary input file from numpy arrays or sequences."""
    import numpy as np

    n = c * s
    z_a = np.ascontiguousarray(z, dtype="<f8").reshape(n, n)
    x_a = np.ascontiguousarray(x, dtype="<f8").reshape(n)
    va_a = np.ascontiguousarray(va, dtype="<f8").reshape(n)
    e_a = np.ascontiguousarray(e, dtype="<f8").reshape(n)
    if dy is None:
        dy_a = np.zeros((0, n), dtype="<f8")
        k = 0
    else:
        dy_a = np.ascontiguousarray(dy, dtype="<f8")
        if dy_a.ndim == 1:
            dy_a = dy_a.reshape(1, n)
        k = int(dy_a.shape[0])
        assert dy_a.shape == (k, n)

    hdr = struct.pack("<8Q", INPUT_MAGIC, n, c, s, k, 0, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(hdr)
        fh.write(z_a.tobytes())
        fh.write(x_a.tobytes())
        fh.write(va_a.tobytes())
        fh.write(e_a.tobytes())
        if k > 0:
            fh.write(dy_a.tobytes())
    return expected_input_bytes(n, k)


def read_input_bin(path: pathlib.Path) -> dict[str, Any]:
    """Read an ICIO binary input file into numpy FP64 arrays."""
    import numpy as np

    raw = path.read_bytes()
    magic, n, c, s, k, flags, _, _ = struct.unpack_from("<8Q", raw, 0)
    if magic != INPUT_MAGIC:
        raise ValueError(f"Bad input magic: {magic:#x} (expected {INPUT_MAGIC:#x})")
    if c * s != n:
        raise ValueError(f"Inconsistent dimensions: C={c}, S={s}, N={n}")
    exp = expected_input_bytes(n, k)
    if len(raw) != exp:
        raise ValueError(f"Input size mismatch: got {len(raw)}, expected {exp}")

    off = HEADER_BYTES
    z = np.frombuffer(raw, dtype="<f8", count=n * n, offset=off).reshape(n, n).copy()
    off += n * n * 8
    x = np.frombuffer(raw, dtype="<f8", count=n, offset=off).copy()
    off += n * 8
    va = np.frombuffer(raw, dtype="<f8", count=n, offset=off).copy()
    off += n * 8
    e = np.frombuffer(raw, dtype="<f8", count=n, offset=off).copy()
    off += n * 8
    dy = np.frombuffer(raw, dtype="<f8", count=k * n, offset=off).reshape(k, n).copy()
    return {
        "N": n,
        "C": c,
        "S": s,
        "K": k,
        "flags": flags,
        "Z": z,
        "X": x,
        "VA": va,
        "E": e,
        "dY": dy,
    }


def read_output_bin(path: pathlib.Path) -> dict[str, Any]:
    """Read an ICIO binary output file produced by `icio_arm64` or `icio_c`."""
    import numpy as np

    raw = path.read_bytes()
    magic, n, c, s, k, max_id_err, ticks, freq = struct.unpack_from("<5Qd2Q", raw, 0)
    if magic != OUTPUT_MAGIC:
        raise ValueError(f"Bad output magic: {magic:#x} (expected {OUTPUT_MAGIC:#x})")
    exp = expected_output_bytes(n, c, k)
    if len(raw) != exp:
        raise ValueError(f"Output size mismatch: got {len(raw)}, expected {exp}")

    off = HEADER_BYTES

    def _take(count: int, shape: tuple[int, ...] | None = None) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(raw, dtype="<f8", count=count, offset=off).copy()
        off += count * 8
        return arr.reshape(shape) if shape is not None else arr

    b = _take(n * n, (n, n))
    v = _take(n)
    vb = _take(n)
    dva = _take(n)
    fva = _take(n)
    dvx = _take(n)
    c_e = _take(c)
    c_dva = _take(c)
    c_fva = _take(c)
    c_dvx = _take(c)
    dx = _take(k * n, (k, n))
    dva_shock = _take(k * c, (k, c))

    compute_ms = (ticks / freq) * 1000.0 if freq > 0 else 0.0
    return {
        "N": n,
        "C": c,
        "S": s,
        "K": k,
        "max_identity_err": max_id_err,
        "compute_ticks": ticks,
        "cntfrq_hz": freq,
        "compute_ms": compute_ms,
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


def write_output_bin(path: pathlib.Path, result: dict[str, Any]) -> int:
    """Write an ICIO binary output file matching the exact layout of `icio_arm64` and `icio_c`."""
    import numpy as np

    n = int(result["N"])
    c = int(result["C"])
    s = int(result["S"])
    k = int(result["K"])
    max_id_err = float(result["max_identity_err"])
    ticks = int(result.get("compute_ticks", 0))
    freq = int(result.get("cntfrq_hz", 0))

    hdr = struct.pack("<5Qd2Q", OUTPUT_MAGIC, n, c, s, k, max_id_err, ticks, freq)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(hdr)
        for key in ("B", "v", "vB", "DVA", "FVA", "DVX", "c_E", "c_DVA", "c_FVA", "c_DVX"):
            fh.write(np.ascontiguousarray(result[key], dtype="<f8").tobytes())
        if k > 0:
            fh.write(np.ascontiguousarray(result["dX"], dtype="<f8").tobytes())
            fh.write(np.ascontiguousarray(result["dVA"], dtype="<f8").tobytes())
    return expected_output_bytes(n, c, k)
