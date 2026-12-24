"""Fair, matched-algorithm benchmark & editorial figure generator for `icio-silicon`.

Measures BOTH compute-only timing and end-to-end CLI latency across all 4 real
OECD ICIO 2025 (2022 benchmark year) datasets (N = 64, 128, 256, 512):
  1. `dist/icio_arm64`   — Raw ARM64 + 128-bit NEON FP64 machine code (16.6 KiB, 0 libc/libm)
  2. `build/icio_c`      — Matched-algorithm C baseline (`clang -O3 -mcpu=native`)
  3. `NumPy / Accelerate` — `numpy.linalg.solve` (Apple Accelerate BLAS/LAPACK + AMX/SME2)
  4. `SciPy / Accelerate` — `scipy.linalg.inv` parity oracle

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


def _run_subprocess_bench(cmd: list[str], out_path: pathlib.Path, reps: int, warmup: int = 3) -> dict:
    for _ in range(warmup):
        subprocess.run(cmd, check=True)
    wall_ms: list[float] = []
    comp_ms: list[float] = []
    last_out = None
    for _ in range(reps):
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        t1 = time.perf_counter()
        last_out = read_output_bin(out_path)
        wall_ms.append((t1 - t0) * 1000.0)
        comp_ms.append(float(last_out["compute_ms"]))
    return {
        "compute_ms_median": float(np.median(comp_ms)),
        "compute_ms_min": float(np.min(comp_ms)),
        "e2e_ms_median": float(np.median(wall_ms)),
        "e2e_ms_min": float(np.min(wall_ms)),
        "output": last_out,
    }


def _run_numpy_bench(inp_path: pathlib.Path, reps: int, warmup: int = 3) -> dict:
    data = read_input_bin(inp_path)
    for _ in range(warmup):
        solve_icio_numpy(data, use_scipy_inv=False)
    comp_ms: list[float] = []
    last_out = None
    for _ in range(reps):
        last_out = solve_icio_numpy(data, use_scipy_inv=False)
        comp_ms.append(float(last_out["compute_ms"]))

    # Honest end-to-end fresh Python interpreter CLI invocation latency
    py_exe = sys.executable
    snippet = (
        "import pathlib, sys; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "from baselines.python.icio_oracle import solve_file; "
        f"r = solve_file(pathlib.Path({str(inp_path)!r}), use_scipy_inv=False); "
        "assert r['max_identity_err'] < 1e-12"
    )
    subprocess.run([py_exe, "-c", snippet], check=True)  # 1 warm-up for filesystem cache
    e2e_ms: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        subprocess.run([py_exe, "-c", snippet], check=True)
        t1 = time.perf_counter()
        e2e_ms.append((t1 - t0) * 1000.0)

    return {
        "compute_ms_median": float(np.median(comp_ms)),
        "compute_ms_min": float(np.min(comp_ms)),
        "e2e_ms_median": float(np.median(e2e_ms)),
        "e2e_ms_min": float(np.min(e2e_ms)),
        "output": last_out,
    }


def _get_hw_info() -> dict[str, str]:
    cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    macos = platform.mac_ver()[0]
    clang_v = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()
    return {"cpu": cpu, "macos": macos, "clang": clang_v, "python": platform.python_version()}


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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    # -------------------------------------------------------------------------
    # LEFT PANEL: Real OECD ICIO 2025 (2022) GVC Participation (FVA% vs DVX%)
    # -------------------------------------------------------------------------
    gvc_rows = [r for r in results["primary_gvc_economies"] if r["iso"] != "ROW"]
    fva = np.array([r["fva_pct"] for r in gvc_rows])
    dvx = np.array([r["dvx_pct"] for r in gvc_rows])
    exp_b = np.array([r["gross_exports_usd_b"] for r in gvc_rows])
    isos = [r["iso"] for r in gvc_rows]

    # Bubble area scaled by gross exports ($B)
    sizes = 55.0 + 420.0 * (exp_b / exp_b.max()) ** 0.75
    colors = ["#0284C7" if f >= d else "#D97706" for f, d in zip(fva, dvx)]

    ax1.set_facecolor("#F8FAFC")
    ax1.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, color="#94A3B8", zorder=0)

    # 45-degree balanced GVC position reference line (FVA% == DVX%)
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

    # Carefully placed non-overlapping annotations with subtle leader lines where clustered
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
        fontsize=9.8, fontweight="bold",
    )
    ax1.set_ylabel(
        "Forward GVC Participation: Indirect Domestic VA, DVX (%)",
        fontsize=9.8, fontweight="bold",
    )
    ax1.set_title(
        "OECD ICIO 2025 (Year 2022, N=256): Global Value Chain Positioning",
        fontsize=10.8, fontweight="bold", pad=10, color="#0F172A",
    )
    ax1.text(
        0.02, 0.03,
        "Bubble area ~ Gross Exports ($B) | Exact identity max|v'B - 1| = "
        f"{results['primary_max_identity_err']:.2e}",
        transform=ax1.transAxes, fontsize=7.6, color="#475569",
    )

    # -------------------------------------------------------------------------
    # RIGHT PANEL: Compute-Only & End-to-End Scaling (ARM64 NEON vs C -O3 vs NumPy)
    # -------------------------------------------------------------------------
    rows = results["benchmarks"]
    ns = np.array([r["N"] for r in rows], dtype=float)
    arm_comp = np.array([r["arm64"]["compute_ms_median"] for r in rows])
    c_comp = np.array([r["c_o3"]["compute_ms_median"] for r in rows])
    np_comp = np.array([r["numpy_accelerate"]["compute_ms_median"] for r in rows])

    arm_e2e = np.array([r["arm64"]["e2e_ms_median"] for r in rows])
    np_e2e = np.array([r["numpy_accelerate"]["e2e_ms_median"] for r in rows])

    ax2.set_facecolor("#F8FAFC")
    ax2.grid(True, which="both", linestyle="--", linewidth=0.55, alpha=0.45, color="#94A3B8", zorder=0)

    ax2.loglog(
        ns, arm_comp, marker="o", linewidth=2.4, markersize=7,
        color="#059669", label="ARM64 NEON (compute-only, 16.6 KiB)", zorder=4,
    )
    ax2.loglog(
        ns, c_comp, marker="s", linewidth=2.0, markersize=6, linestyle="--",
        color="#2563EB", label="C -O3 -mcpu=native (compute-only, matched)", zorder=3,
    )
    ax2.loglog(
        ns, np_comp, marker="^", linewidth=2.1, markersize=6.5,
        color="#DC2626", label="NumPy / Accelerate BLAS (compute-only, AMX)", zorder=3,
    )
    ax2.loglog(
        ns, arm_e2e, marker="o", linewidth=1.4, markersize=5, linestyle=":",
        color="#047857", alpha=0.85, label="ARM64 NEON (end-to-end CLI)", zorder=2,
    )
    ax2.loglog(
        ns, np_e2e, marker="^", linewidth=1.4, markersize=5, linestyle=":",
        color="#991B1B", alpha=0.85, label="NumPy / Accelerate (end-to-end CLI)", zorder=2,
    )

    ax2.set_xticks(ns)
    ax2.set_xticklabels([f"{int(n)}\n({r['label'].split()[0]})" for n, r in zip(ns, rows)], fontsize=8.5)
    ax2.xaxis.set_minor_formatter(plt.NullFormatter())
    ax2.set_xlabel(
        "ICIO System Dimension N = Countries x Sectors (log scale)",
        fontsize=9.8, fontweight="bold",
    )
    ax2.set_ylabel("Median Latency, ms (log scale — lower is faster)", fontsize=9.8, fontweight="bold")
    ax2.set_title(
        f"Apple Silicon ({results['hardware']['cpu']}): Compute & CLI Latency Scaling",
        fontsize=10.8, fontweight="bold", pad=10, color="#0F172A",
    )
    ax2.set_ylim(0.025, 1100.0)
    ax2.legend(loc="upper left", fontsize=7.5, framealpha=0.96, edgecolor="#CBD5E1", ncol=1)

    # Annotate crossover honestly in open lower-right whitespace
    ax2.annotate(
        "Accelerate AMX / BLAS-3\nwins compute at N >= 128",
        xy=(256, np_comp[2]),
        xytext=(190, 0.065),
        fontsize=8.0,
        color="#991B1B",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#991B1B", "lw": 1.1},
    )

    fig.suptitle(
        "icio-silicon: OECD ICIO Leontief Inverse & KWW/TiVA Decomposition in Raw ARM64 NEON",
        fontsize=12.4, fontweight="bold", color="#0F172A", y=0.99,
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
        for ds_name, label in DATASETS:
            inp_path = ROOT / "data" / f"{ds_name}.bin"
            arm_out = tmp / f"{ds_name}_arm.out.bin"
            c_out = tmp / f"{ds_name}_c.out.bin"
            reps = 15 if "32x16" not in ds_name else 9

            arm_res = _run_subprocess_bench([str(arm_bin), str(inp_path), str(arm_out)], arm_out, reps=reps)
            c_res = _run_subprocess_bench([str(c_bin), str(inp_path), str(c_out)], c_out, reps=reps)
            np_res = _run_numpy_bench(inp_path, reps=reps)
            sp_out = solve_file(inp_path, use_scipy_inv=True)

            arm_o = arm_res["output"]
            c_o = c_res["output"]
            np_o = np_res["output"]

            max_b_err_sp = float(np.max(np.abs(arm_o["B"] - sp_out["B"])))
            max_b_err_np = float(np.max(np.abs(arm_o["B"] - np_o["B"])))
            max_b_err_c = float(np.max(np.abs(arm_o["B"] - c_o["B"])))
            max_tiva_rel = max(
                float(np.max(np.abs(arm_o[k] - sp_out[k])) / max(1.0, float(np.max(np.abs(sp_out[k])))))
                for k in ("DVA", "FVA", "DVX", "c_E", "c_DVA", "c_FVA", "c_DVX", "dX", "dVA")
            )
            global_e = float(arm_o["c_E"].sum())
            fva_dvx_rel = abs(float(arm_o["c_FVA"].sum()) - float(arm_o["c_DVX"].sum())) / max(global_e, 1.0)
            dva_fva_rel = float(np.max(np.abs(arm_o["c_DVA"] + arm_o["c_FVA"] - arm_o["c_E"]))) / max(
                global_e, 1.0
            )

            assert max_b_err_sp < 1e-12 and arm_o["max_identity_err"] < 1e-12

            row = {
                "dataset": ds_name,
                "label": label,
                "N": int(arm_o["N"]),
                "C": int(arm_o["C"]),
                "S": int(arm_o["S"]),
                "K": int(arm_o["K"]),
                "parity_class": "Class A (<1e-12)",
                "max_b_err_vs_scipy": max_b_err_sp,
                "max_b_err_vs_numpy": max_b_err_np,
                "max_b_err_vs_c": max_b_err_c,
                "max_tiva_rel_err_vs_scipy": max_tiva_rel,
                "max_vB_minus_1": float(arm_o["max_identity_err"]),
                "global_fva_minus_dvx_rel": fva_dvx_rel,
                "dva_plus_fva_minus_e_rel": dva_fva_rel,
                "arm64": {k: v for k, v in arm_res.items() if k != "output"},
                "c_o3": {k: v for k, v in c_res.items() if k != "output"},
                "numpy_accelerate": {k: v for k, v in np_res.items() if k != "output"},
                "speedup_arm_vs_c_compute": c_res["compute_ms_median"] / arm_res["compute_ms_median"],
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
                in_raw = read_input_bin(inp_path)
                for k_idx, sm in enumerate(ds_meta["shocks"]):
                    dy_sum = float(in_raw["dY"][k_idx].sum())
                    dva_sum = float(arm_o["dVA"][k_idx].sum())
                    dx_sum = float(arm_o["dX"][k_idx].sum())
                    primary_shocks.append({
                        "id": sm["id"],
                        "label": sm["label"],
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
                f"C -O3={row['c_o3']['compute_ms_median']:6.3f}ms ({row['speedup_arm_vs_c_compute']:.2f}x) | "
                f"NumPy/Acc={row['numpy_accelerate']['compute_ms_median']:6.3f}ms "
                f"(e2e={row['numpy_accelerate']['e2e_ms_median']:5.1f}ms, "
                f"e2e {row['speedup_arm_vs_numpy_e2e']:.1f}x) | "
                f"max|B-SP|={max_b_err_sp:.2e} | max|vB-1|={arm_o['max_identity_err']:.2e}"
            )

    out_payload = {
        "hardware": hw,
        "binary_bytes": arm_bin.stat().st_size,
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
