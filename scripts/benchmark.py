"""Fair, matched-algorithm, interleaved benchmark & editorial figure generator for `icio-silicon`.

Measures BOTH compute-only timing and end-to-end CLI latency across all 4 real
OECD ICIO 2025 (2022 benchmark year) datasets (N = 64, 128, 256, 512):
  1. `dist/icio_arm64`    — Raw ARM64 + 128-bit NEON FP64 machine code (16.24 KiB, 0 external calls)
  2. `build/icio_c`       — Fair matched 4-row x 4-wide NEON-C baseline (`clang -O3 -mcpu=native`)
  3. `icio_c_plain`       — Plain auto-vectorized C (`clang -O3 -mcpu=native -DICIO_NO_NEON_INTRINSICS`)
  4. `NumPy / Accelerate` — `numpy.linalg.solve` (Apple Accelerate BLAS/LAPACK, zero SciPy import)
  5. `SciPy / Accelerate` — `scipy.linalg.inv` parity oracle

All CLI engines run the EXACT same CLI contract (`<input.bin> <output.out.bin>`),
equal repetition counts (15 reps for N <= 256, 9 reps for N = 512), and interleaved
execution order across engines to eliminate thermal/frequency drift bias.

Outputs:
  - `benchmarks/results.json`
  - `assets/icio_benchmark.png` (2-panel editorial figure)
"""

from __future__ import annotations

import json
import pathlib
import platform
import subprocess
import sys
import tempfile
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.python.icio_oracle import solve_file, solve_icio_numpy  # noqa: E402
from silicon.icio_io import read_input_bin, read_output_bin  # noqa: E402

DATASETS = [
    ("oecd_icio_2022_8x8", "8x8 (N=64)"),
    ("oecd_icio_2022_16x8", "16x8 (N=128)"),
    ("oecd_icio_2022_16x16", "16x16 (N=256)"),
    ("oecd_icio_2022_32x16", "32x16 (N=512)"),
]


def _stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
    }


def _run_interleaved_bench(
    arm_bin: pathlib.Path,
    c_bin: pathlib.Path,
    c_plain_bin: pathlib.Path,
    inp_path: pathlib.Path,
    tmp: pathlib.Path,
    ds_name: str,
    reps: int,
    warmup: int = 3,
) -> tuple[dict, dict, dict, dict]:
    arm_out = tmp / f"{ds_name}_arm.out.bin"
    c_out = tmp / f"{ds_name}_c.out.bin"
    cp_out = tmp / f"{ds_name}_cplain.out.bin"
    np_out = tmp / f"{ds_name}_np.out.bin"

    arm_cmd = [str(arm_bin), str(inp_path), str(arm_out)]
    c_cmd = [str(c_bin), str(inp_path), str(c_out)]
    cp_cmd = [str(c_plain_bin), str(inp_path), str(cp_out)]
    np_cmd = [sys.executable, "-m", "baselines.python.icio_oracle", str(inp_path), str(np_out)]
    env_cwd = str(ROOT)

    # Preload input in memory for NumPy compute-only timing (matches in-binary timer excluding I/O)
    in_data = read_input_bin(inp_path)

    # Equal warm-up across all four engines
    for _ in range(warmup):
        subprocess.run(arm_cmd, check=True, cwd=env_cwd)
        subprocess.run(c_cmd, check=True, cwd=env_cwd)
        subprocess.run(cp_cmd, check=True, cwd=env_cwd)
        subprocess.run(np_cmd, check=True, cwd=env_cwd)
        solve_icio_numpy(in_data, use_scipy_inv=False)

    arm_comp: list[float] = []
    arm_e2e: list[float] = []
    c_comp: list[float] = []
    c_e2e: list[float] = []
    cp_comp: list[float] = []
    cp_e2e: list[float] = []
    np_comp: list[float] = []
    np_e2e: list[float] = []

    last_arm = None
    last_c = None
    last_cp = None
    last_np = None

    # Interleaved repetitions with rotating engine order to remove ordering/thermal bias
    engines = ("arm", "c", "c_plain", "np")
    n_eng = len(engines)
    for rep in range(reps):
        order = engines[rep % n_eng :] + engines[: rep % n_eng]
        for eng in order:
            if eng == "arm":
                t0 = time.perf_counter()
                subprocess.run(arm_cmd, check=True, cwd=env_cwd)
                t1 = time.perf_counter()
                last_arm = read_output_bin(arm_out)
                arm_e2e.append((t1 - t0) * 1000.0)
                arm_comp.append(float(last_arm["compute_ms"]))
            elif eng == "c":
                t0 = time.perf_counter()
                subprocess.run(c_cmd, check=True, cwd=env_cwd)
                t1 = time.perf_counter()
                last_c = read_output_bin(c_out)
                c_e2e.append((t1 - t0) * 1000.0)
                c_comp.append(float(last_c["compute_ms"]))
            elif eng == "c_plain":
                t0 = time.perf_counter()
                subprocess.run(cp_cmd, check=True, cwd=env_cwd)
                t1 = time.perf_counter()
                last_cp = read_output_bin(cp_out)
                cp_e2e.append((t1 - t0) * 1000.0)
                cp_comp.append(float(last_cp["compute_ms"]))
            else:
                # Warm in-process compute-only timing
                last_np = solve_icio_numpy(in_data, use_scipy_inv=False)
                np_comp.append(float(last_np["compute_ms"]))
                # Full fresh-process CLI E2E timing (read .bin + solve + write .out.bin, zero SciPy)
                t0 = time.perf_counter()
                subprocess.run(np_cmd, check=True, cwd=env_cwd)
                t1 = time.perf_counter()
                np_e2e.append((t1 - t0) * 1000.0)

    def _pack(comp: list[float], e2e: list[float], out_obj: dict) -> dict:
        cs = _stats(comp)
        es = _stats(e2e)
        return {
            "compute_ms_median": cs["median"],
            "compute_ms_min": cs["min"],
            "compute_ms_p25": cs["p25"],
            "compute_ms_p75": cs["p75"],
            "e2e_ms_median": es["median"],
            "e2e_ms_min": es["min"],
            "e2e_ms_p25": es["p25"],
            "e2e_ms_p75": es["p75"],
            "output": out_obj,
        }

    return (
        _pack(arm_comp, arm_e2e, last_arm),
        _pack(c_comp, c_e2e, last_c),
        _pack(cp_comp, cp_e2e, last_cp),
        _pack(np_comp, np_e2e, last_np),
    )


def _get_hw_info() -> dict[str, str]:
    cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    macos = platform.mac_ver()[0]
    clang_v = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()
    cfg = np.show_config(mode="dicts")
    blas_name = str(cfg.get("Build Dependencies", {}).get("blas", {}).get("name", "unknown"))
    lapack_name = str(cfg.get("Build Dependencies", {}).get("lapack", {}).get("name", "unknown"))
    return {
        "cpu": cpu,
        "macos": macos,
        "clang": clang_v,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numpy_blas": blas_name,
        "numpy_lapack": lapack_name,
    }


def _generate_figure(results: dict, out_png: pathlib.Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#0F172A",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    # -------------------------------------------------------------------------
    # LEFT PANEL: Real OECD ICIO 2025 (2022) TiVA-Style GVC Positioning (FVA% vs DVX%)
    # -------------------------------------------------------------------------
    gvc_rows = [r for r in results["primary_gvc_economies"] if r["iso"] != "ROW"]
    fva = np.array([r["fva_pct"] for r in gvc_rows])
    dvx = np.array([r["dvx_pct"] for r in gvc_rows])
    exp_b = np.array([r["gross_exports_usd_b"] for r in gvc_rows])
    isos = [r["iso"] for r in gvc_rows]

    sizes = 55.0 + 420.0 * (exp_b / exp_b.max()) ** 0.75
    colors = ["#0284C7" if f >= d else "#D97706" for f, d in zip(fva, dvx)]

    ax1.set_facecolor("#F8FAFC")
    ax1.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, color="#94A3B8", zorder=0)

    diag = np.linspace(0, 26, 50)
    ax1.plot(diag, diag, linestyle=":", linewidth=1.2, color="#64748B", zorder=1)
    ax1.text(
        19.5, 23.2, "Upstream\n(DVX > FVA)", fontsize=8.3, color="#B45309",
        fontweight="bold", ha="center", va="bottom",
    )
    ax1.text(
        42.5, 5.2, "Downstream Assembly\n(FVA > DVX)", fontsize=8.3, color="#0369A1",
        fontweight="bold", ha="center", va="bottom",
    )

    ax1.scatter(
        fva, dvx, s=sizes, c=colors, alpha=0.88,
        edgecolors="#0F172A", linewidths=0.9, zorder=3,
    )

    offsets = {
        "USA": (2.2, 0.9),
        "CHN": (-4.8, 1.8),
        "DEU": (2.6, 1.9),
        "JPN": (-2.4, 1.7),
        "GBR": (-0.6, 1.8),
        "FRA": (-2.4, 2.1),
        "KOR": (2.0, 0.8),
        "IND": (0.2, -2.1),
        "MEX": (-3.4, -1.6),
        "CAN": (-3.8, -0.7),
        "ITA": (2.1, -1.7),
        "NLD": (2.0, 0.7),
        "TWN": (2.0, 0.8),
        "VNM": (-4.4, 1.2),
        "BGD": (1.8, -0.4),
    }
    clustered = {"DEU", "FRA", "ITA", "GBR", "CAN", "IND", "MEX"}
    for iso, x_val, y_val in zip(isos, fva, dvx):
        dx, dy = offsets.get(iso, (1.5, 0.6))
        arrow = (
            {"arrowstyle": "-", "color": "#64748B", "lw": 0.7, "shrinkA": 2, "shrinkB": 4}
            if iso in clustered
            else None
        )
        ax1.annotate(
            iso,
            xy=(x_val, y_val),
            xytext=(x_val + dx, y_val + dy),
            fontsize=8.3,
            fontweight="bold",
            color="#0F172A",
            arrowprops=arrow,
            zorder=4,
        )

    ax1.set_xlim(4, 54)
    ax1.set_ylim(3.5, 25.5)
    ax1.set_xlabel(
        "Backward GVC Participation: Foreign VA in Exports, FVA (%)",
        fontsize=9.6, fontweight="bold",
    )
    ax1.set_ylabel(
        "Forward GVC: Domestic VA in Foreign Exports, DVX (%)",
        fontsize=9.6, fontweight="bold",
    )
    ax1.set_title(
        "OECD ICIO 2025 (Year 2022, N=256): TiVA-Style GVC Positioning",
        fontsize=10.6, fontweight="bold", pad=10, color="#0F172A",
    )
    ax1.text(
        0.02, 0.03,
        "15 named economies (ROW omitted from scatter) | Bubble ~ Gross Exports ($B) | "
        f"max|v'B - 1| = {results['primary_max_identity_err']:.2e}",
        transform=ax1.transAxes, fontsize=7.2, color="#475569",
    )

    # -------------------------------------------------------------------------
    # RIGHT PANEL: Compute-Only & End-to-End Scaling (ARM64 vs 4-Row C vs NumPy)
    # -------------------------------------------------------------------------
    rows = results["benchmarks"]
    ns = np.array([r["N"] for r in rows], dtype=float)
    arm_comp = np.array([r["arm64"]["compute_ms_median"] for r in rows])
    c_comp = np.array([r["c_o3"]["compute_ms_median"] for r in rows])
    np_comp = np.array([r["numpy_accelerate"]["compute_ms_median"] for r in rows])

    arm_e2e = np.array([r["arm64"]["e2e_ms_median"] for r in rows])
    c_e2e = np.array([r["c_o3"]["e2e_ms_median"] for r in rows])
    np_e2e = np.array([r["numpy_accelerate"]["e2e_ms_median"] for r in rows])

    bin_kib = results["binary_bytes"] / 1024.0

    ax2.set_facecolor("#F8FAFC")
    ax2.grid(True, which="both", linestyle="--", linewidth=0.55, alpha=0.45, color="#94A3B8", zorder=0)

    ax2.loglog(
        ns, arm_comp, marker="o", linewidth=2.4, markersize=7,
        color="#059669", label=f"ARM64 NEON compute ({bin_kib:.2f} KiB)", zorder=4,
    )
    ax2.loglog(
        ns, c_comp, marker="s", linewidth=2.0, markersize=6, linestyle="--",
        color="#2563EB", label="Fair NEON-C -O3 compute (matched 4-row)", zorder=3,
    )
    ax2.loglog(
        ns, np_comp, marker="^", linewidth=2.1, markersize=6.5,
        color="#DC2626", label="NumPy / Accelerate BLAS compute", zorder=3,
    )
    ax2.loglog(
        ns, arm_e2e, marker="o", linewidth=1.4, markersize=5, linestyle=":",
        color="#047857", alpha=0.9, label="ARM64 NEON end-to-end CLI", zorder=2,
    )
    ax2.loglog(
        ns, c_e2e, marker="s", linewidth=1.4, markersize=4.8, linestyle="-.",
        color="#1D4ED8", alpha=0.85, label="Fair NEON-C -O3 end-to-end CLI", zorder=2,
    )
    ax2.loglog(
        ns, np_e2e, marker="^", linewidth=1.4, markersize=5, linestyle=":",
        color="#991B1B", alpha=0.9, label="NumPy / Accelerate end-to-end CLI", zorder=2,
    )

    ax2.set_xticks(ns)
    ax2.set_xticklabels([f"{int(n)}\n({r['label'].split()[0]})" for n, r in zip(ns, rows)], fontsize=8.5)
    ax2.xaxis.set_minor_formatter(plt.NullFormatter())
    ax2.set_xlabel(
        "ICIO System Dimension N = Countries x Sectors (log scale)",
        fontsize=9.6, fontweight="bold",
    )
    ax2.set_ylabel("Median Latency, ms (log scale — lower is faster)", fontsize=9.6, fontweight="bold")
    ax2.set_title(
        f"Apple Silicon ({results['hardware']['cpu']}): Interleaved Compute & E2E CLI Scaling",
        fontsize=10.6, fontweight="bold", pad=10, color="#0F172A",
    )
    ax2.set_ylim(0.025, 1600.0)
    ax2.legend(loc="upper left", fontsize=7.2, framealpha=0.96, edgecolor="#CBD5E1", ncol=1)

    # Dynamically compute first N where Accelerate BLAS-3 beats ARM64 NEON compute
    crossover_idx = next((i for i in range(len(ns)) if np_comp[i] < arm_comp[i]), None)
    if crossover_idx is not None:
        cross_n = int(ns[crossover_idx])
        ax2.annotate(
            f"Accelerate BLAS-3\nwins compute at N >= {cross_n}",
            xy=(cross_n, np_comp[crossover_idx]),
            xytext=(180, 0.065),
            fontsize=8.0,
            color="#991B1B",
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": "#991B1B", "lw": 1.1},
        )

    fig.suptitle(
        "icio-silicon: OECD ICIO Leontief Inverse & TiVA Value-Added in Gross Exports (Raw ARM64 NEON)",
        fontsize=12.0, fontweight="bold", color="#0F172A", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def main() -> int:
    arm_bin = ROOT / "dist" / "icio_arm64"
    c_bin = ROOT / "build" / "icio_c"
    if not arm_bin.is_file() or not c_bin.is_file():
        raise FileNotFoundError("Build dist/icio_arm64 and build/icio_c before running benchmark.py")

    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    hw = _get_hw_info()

    bench_rows = []
    primary_gvc = []
    primary_shocks = []
    primary_max_id_err = 0.0

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        c_plain_bin = tmp / "icio_c_plain"
        subprocess.run(
            [
                "clang", "-O3", "-mcpu=native", "-DICIO_NO_NEON_INTRINSICS",
                str(ROOT / "baselines" / "c" / "icio_c.c"), "-o", str(c_plain_bin), "-lm",
            ],
            check=True,
        )
        for ds_name, label in DATASETS:
            inp_path = ROOT / "data" / f"{ds_name}.bin"
            reps = 15 if "32x16" not in ds_name else 9

            arm_res, c_res, cp_res, np_res = _run_interleaved_bench(
                arm_bin, c_bin, c_plain_bin, inp_path, tmp, ds_name, reps=reps, warmup=3
            )
            sp_out = solve_file(inp_path, use_scipy_inv=True)
            in_raw = read_input_bin(inp_path)

            arm_o = arm_res["output"]
            c_o = c_res["output"]
            np_o = np_res["output"]

            max_b_err_sp = float(np.max(np.abs(arm_o["B"] - sp_out["B"])))
            max_b_err_np = float(np.max(np.abs(arm_o["B"] - np_o["B"])))
            max_b_err_c = float(np.max(np.abs(arm_o["B"] - c_o["B"])))

            all_keys = ("B", "v", "vB", "DVA", "FVA", "DVX", "c_E", "c_DVA", "c_FVA", "c_DVX", "dX", "dVA")
            max_all_err_c = max(float(np.max(np.abs(arm_o[k] - c_o[k]))) for k in all_keys)
            max_all_rel_err_c = max(
                float(np.max(np.abs(arm_o[k] - c_o[k])) / max(1.0, float(np.max(np.abs(c_o[k])))))
                for k in all_keys
            )
            diff_count_all_c = sum(int(np.sum(arm_o[k] != c_o[k])) for k in all_keys)

            max_tiva_rel = max(
                float(np.max(np.abs(arm_o[k] - sp_out[k])) / max(1.0, float(np.max(np.abs(sp_out[k])))))
                for k in ("DVA", "FVA", "DVX", "c_E", "c_DVA", "c_FVA", "c_DVX", "dX", "dVA")
            )
            global_e = float(arm_o["c_E"].sum())
            fva_dvx_rel = abs(float(arm_o["c_FVA"].sum()) - float(arm_o["c_DVX"].sum())) / max(global_e, 1.0)
            sec_dva_fva_rel = float(
                np.max(np.abs(arm_o["DVA"] + arm_o["FVA"] - in_raw["E"]))
            ) / max(global_e, 1.0)
            ctry_dva_fva_rel = float(
                np.max(np.abs(arm_o["c_DVA"] + arm_o["c_FVA"] - arm_o["c_E"]))
            ) / max(global_e, 1.0)

            assert max_b_err_sp < 1e-12 and arm_o["max_identity_err"] < 1e-12

            row = {
                "dataset": ds_name,
                "label": label,
                "N": int(arm_o["N"]),
                "C": int(arm_o["C"]),
                "S": int(arm_o["S"]),
                "K": int(arm_o["K"]),
                "reps": reps,
                "interleaved": True,
                "parity_class": "Class A (<1e-12)",
                "max_b_err_vs_scipy": max_b_err_sp,
                "max_b_err_vs_numpy": max_b_err_np,
                "max_b_err_vs_c": max_b_err_c,
                "max_all_arrays_err_vs_c": max_all_err_c,
                "max_all_arrays_rel_err_vs_c": max_all_rel_err_c,
                "diff_count_all_arrays_vs_c": diff_count_all_c,
                "max_tiva_rel_err_vs_scipy": max_tiva_rel,
                "max_vB_minus_1": float(arm_o["max_identity_err"]),
                "global_fva_minus_dvx_rel": fva_dvx_rel,
                "sector_dva_plus_fva_minus_e_rel": sec_dva_fva_rel,
                "country_dva_plus_fva_minus_e_rel": ctry_dva_fva_rel,
                "arm64": {k: v for k, v in arm_res.items() if k != "output"},
                "c_o3": {k: v for k, v in c_res.items() if k != "output"},
                "c_o3_plain": {k: v for k, v in cp_res.items() if k != "output"},
                "numpy_accelerate": {k: v for k, v in np_res.items() if k != "output"},
                "speedup_arm_vs_c_compute": c_res["compute_ms_median"] / arm_res["compute_ms_median"],
                "speedup_arm_vs_c_e2e": c_res["e2e_ms_median"] / arm_res["e2e_ms_median"],
                "speedup_arm_vs_c_plain_compute": (
                    cp_res["compute_ms_median"] / arm_res["compute_ms_median"]
                ),
                "speedup_arm_vs_c_plain_e2e": cp_res["e2e_ms_median"] / arm_res["e2e_ms_median"],
                "speedup_arm_vs_numpy_compute": np_res["compute_ms_median"] / arm_res["compute_ms_median"],
                "speedup_arm_vs_numpy_e2e": np_res["e2e_ms_median"] / arm_res["e2e_ms_median"],
            }
            bench_rows.append(row)

            if ds_name == manifest["primary_dataset"]:
                primary_max_id_err = float(arm_o["max_identity_err"])
                ds_meta = manifest["datasets"][ds_name]
                for idx, iso in enumerate(ds_meta["countries"]):
                    ce = float(arm_o["c_E"][idx])
                    cdva = float(arm_o["c_DVA"][idx])
                    cfva = float(arm_o["c_FVA"][idx])
                    cdvx = float(arm_o["c_DVX"][idx])
                    primary_gvc.append({
                        "iso": iso,
                        "name": ds_meta["country_names"][iso],
                        "gross_exports_usd_b": ce / 1000.0,
                        "dva_usd_b": cdva / 1000.0,
                        "fva_usd_b": cfva / 1000.0,
                        "dvx_usd_b": cdvx / 1000.0,
                        "dva_pct": 100.0 * cdva / ce,
                        "fva_pct": 100.0 * cfva / ce,
                        "dvx_pct": 100.0 * cdvx / ce,
                        "gvc_participation_pct": 100.0 * (cfva + cdvx) / ce,
                    })
                for k_idx, sm in enumerate(ds_meta["shocks"]):
                    dy_sum = float(in_raw["dY"][k_idx].sum())
                    dva_sum = float(arm_o["dVA"][k_idx].sum())
                    dx_sum = float(arm_o["dX"][k_idx].sum())
                    primary_shocks.append({
                        "id": sm["id"],
                        "label": sm["label"],
                        "calibration": sm["calibration"],
                        "countries": sm["countries"],
                        "sectors": sm["sectors"],
                        "global_demand_shock_usd_b": dy_sum / 1000.0,
                        "global_output_response_usd_b": dx_sum / 1000.0,
                        "global_va_response_usd_b": dva_sum / 1000.0,
                        "va_identity_err_usd_m": abs(dva_sum - dy_sum),
                        "usa_dva_usd_b": float(arm_o["dVA"][k_idx, 0]) / 1000.0,
                        "chn_dva_usd_b": float(arm_o["dVA"][k_idx, 1]) / 1000.0,
                        "deu_dva_usd_b": float(arm_o["dVA"][k_idx, 2]) / 1000.0,
                    })

            print(
                f"[{label:13s}] ARM64={row['arm64']['compute_ms_median']:6.3f}ms "
                f"(e2e={row['arm64']['e2e_ms_median']:5.2f}ms) | "
                f"FairC={row['c_o3']['compute_ms_median']:6.3f}ms "
                f"(e2e={row['c_o3']['e2e_ms_median']:5.2f}ms, "
                f"comp {row['speedup_arm_vs_c_compute']:.3f}x, e2e {row['speedup_arm_vs_c_e2e']:.2f}x) | "
                f"PlainC={row['c_o3_plain']['compute_ms_median']:6.3f}ms "
                f"(comp {row['speedup_arm_vs_c_plain_compute']:.3f}x) | "
                f"NumPy={row['numpy_accelerate']['compute_ms_median']:6.3f}ms "
                f"(e2e={row['numpy_accelerate']['e2e_ms_median']:5.1f}ms, "
                f"e2e {row['speedup_arm_vs_numpy_e2e']:.1f}x) | "
                f"diffs_vs_C={diff_count_all_c}"
            )

    bin_bytes = arm_bin.stat().st_size
    out_payload = {
        "hardware": hw,
        "binary_bytes": bin_bytes,
        "binary_kib": round(bin_bytes / 1024.0, 2),
        "methodology": {
            "interleaved": True,
            "equal_reps_all_engines": True,
            "equal_cli_contract_with_output_write": True,
            "scipy_imported_on_numpy_cli_path": False,
            "c_o3_baseline": (
                "Fair matched 4-row x 4-wide <arm_neon.h> NEON-C (-O3 -mcpu=native, strict IEEE-754)"
            ),
            "c_o3_plain_baseline": (
                "Plain auto-vectorized C (-O3 -mcpu=native -DICIO_NO_NEON_INTRINSICS, strict IEEE-754)"
            ),
        },
        "primary_dataset": manifest["primary_dataset"],
        "primary_max_identity_err": primary_max_id_err,
        "benchmarks": bench_rows,
        "primary_gvc_economies": primary_gvc,
        "primary_shocks": primary_shocks,
    }
    res_path = ROOT / "benchmarks" / "results.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")

    fig_path = ROOT / "assets" / "icio_benchmark.png"
    _generate_figure(out_payload, fig_path)
    print(f"Wrote {res_path} and {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
