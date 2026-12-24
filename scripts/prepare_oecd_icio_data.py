"""Aggregate official OECD ICIO 2025 Edition (2022 benchmark year) into multi-scale binary tables.

Primary source:
  OECD Inter-Country Input-Output (ICIO) Tables, 2025 Edition (benchmark year 2022)
  Landing page: https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html
  Archive URLs:
    https://webfs-sti.oecd.org/files/STI-PIE/ICIO/2025/ICIO2025econZ.zip      (ICIO2025econZ.RData)
    https://webfs-sti.oecd.org/files/STI-PIE/ICIO/2025/ICIO2025econOTHER.zip  (X, VA, FD .RData)
  85 entities (80 economies + ROW + CN1/CN2 + MX1/MX2) x 50 ISIC Rev.4 industries (4,250 x 4,250)
  Units: millions of current USD.
  Licence: OECD Terms and Conditions (https://www.oecd.org/en/about/terms-conditions.html).

Every aggregation is an exact mutually exclusive, collectively exhaustive (MECE) partition
of the entire global economy: 100% of world gross output (~$199.69T) and world GDP (~$96.28T)
is preserved with zero leakage and zero double-counting of OECD's split China/Mexico rows.

All counterfactual shocks `dY` are calibrated strictly from cross-border final demand
(`FD_exp_i = sum_{d != c(i)} FD_{i, d}`), never from gross exports `E_i` (which include
endogenous intermediate exports `Z_exp_i` and would double-count intermediate flows in a
global Leontief model).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.python.icio_oracle import solve_icio_numpy  # noqa: E402
from silicon.icio_io import read_input_bin, write_input_bin  # noqa: E402

# Official OECD ICIO 2025 row/column entity ordering (85 entities)
ICIO_2025_COUNTRIES: list[str] = [
    "AGO", "ARE", "ARG", "AUS", "AUT", "BEL", "BGD", "BGR", "BLR", "BRA",
    "BRN", "CAN", "CHE", "CHL", "CHN", "CIV", "CMR", "COD", "COL", "CRI",
    "CYP", "CZE", "DEU", "DNK", "EGY", "ESP", "EST", "FIN", "FRA", "GBR",
    "GRC", "HKG", "HRV", "HUN", "IDN", "IND", "IRL", "ISL", "ISR", "ITA",
    "JOR", "JPN", "KAZ", "KHM", "KOR", "LAO", "LTU", "LUX", "LVA", "MAR",
    "MEX", "MLT", "MMR", "MYS", "NGA", "NLD", "NOR", "NZL", "PAK", "PER",
    "PHL", "POL", "PRT", "ROU", "RUS", "SAU", "SEN", "SGP", "STP", "SVK",
    "SVN", "SWE", "THA", "TUN", "TUR", "TWN", "UKR", "USA", "VNM", "ZAF",
    "ROW", "MX1", "MX2", "CN1", "CN2",
]

# Official OECD ICIO 2025 ISIC Rev.4 industry ordering (50 industries)
ICIO_2025_INDUSTRIES: list[str] = [
    "01", "02", "03", "05", "06", "07", "08", "09", "10T12", "13T15",
    "16", "17T18", "19", "20", "21", "22", "23", "24A", "24B", "25",
    "26", "27", "28", "29", "301", "302T309", "31T33", "35", "36T39", "41T43",
    "45T47", "49", "50", "51", "52", "53", "55T56", "58T60", "61", "62T63",
    "64T66", "68", "69T75", "77T82", "84", "85", "86T88", "90T93", "94T96", "97T98",
]

# MECE 16-sector ISIC Rev.4 partition of all 50 OECD ICIO 2025 industries
SECTORS_16: list[tuple[str, str, list[str]]] = [
    ("AGR", "Agriculture, forestry & fishing", ["01", "02", "03"]),
    ("MIN", "Mining, oil, gas & quarrying", ["05", "06", "07", "08", "09"]),
    ("FBT", "Food, beverages & tobacco", ["10T12"]),
    ("TEX", "Textiles, wearing apparel & leather", ["13T15"]),
    ("WPP", "Wood, paper & printing", ["16", "17T18"]),
    ("CHM", "Coke, petroleum, chemicals, pharma & plastics", ["19", "20", "21", "22"]),
    ("MET", "Non-metallic minerals, basic & fabricated metals", ["23", "24A", "24B", "25"]),
    ("ELC", "Computer, electronic, optical & electrical equip.", ["26", "27"]),
    ("MCH", "Machinery & equipment n.e.c.", ["28"]),
    ("TRN", "Motor vehicles & transport equipment", ["29", "301", "302T309"]),
    ("OMF", "Furniture & other manufacturing", ["31T33"]),
    ("UTL", "Electricity, gas, water & construction", ["35", "36T39", "41T43"]),
    ("TRD", "Wholesale, retail trade & hospitality", ["45T47", "55T56"]),
    ("LOG", "Transport, warehousing & postal logistics", ["49", "50", "51", "52", "53"]),
    ("ICT", "Telecom, IT, finance, real estate & prof. services", [
        "58T60", "61", "62T63", "64T66", "68", "69T75", "77T82",
    ]),
    ("PUB", "Public admin, education, health & other services", [
        "84", "85", "86T88", "90T93", "94T96", "97T98",
    ]),
]

# MECE 8-sector ISIC Rev.4 partition (pairs of SECTORS_16)
SECTORS_8: list[tuple[str, str, list[str]]] = [
    ("PRI", "Agriculture, mining & energy extraction", ["01", "02", "03", "05", "06", "07", "08", "09"]),
    ("LGT", "Food, textiles, apparel, wood & paper", ["10T12", "13T15", "16", "17T18"]),
    ("HVY", "Chemicals, petroleum, plastics & metals", ["19", "20", "21", "22", "23", "24A", "24B", "25"]),
    ("TEC", "Electronics, machinery & transport equip.", ["26", "27", "28", "29", "301", "302T309", "31T33"]),
    ("UTL", "Utilities & construction", ["35", "36T39", "41T43"]),
    ("TRD", "Trade, hospitality & transport logistics", ["45T47", "55T56", "49", "50", "51", "52", "53"]),
    ("BUS", "ICT, finance, real estate & business services", [
        "58T60", "61", "62T63", "64T66", "68", "69T75", "77T82",
    ]),
    ("PUB", "Public, education, health & community services", [
        "84", "85", "86T88", "90T93", "94T96", "97T98",
    ]),
]

# Country lists (last element is always ROW = exact residual of all remaining 85 entities)
COUNTRIES_8 = ["USA", "CHN", "DEU", "JPN", "GBR", "IND", "VNM", "ROW"]
COUNTRIES_16 = [
    "USA", "CHN", "DEU", "JPN", "GBR", "FRA", "KOR", "IND",
    "MEX", "CAN", "ITA", "NLD", "TWN", "VNM", "BGD", "ROW",
]
COUNTRIES_32 = [
    "USA", "CHN", "DEU", "JPN", "GBR", "FRA", "KOR", "IND",
    "MEX", "CAN", "ITA", "NLD", "TWN", "VNM", "BGD", "BRA",
    "AUS", "ESP", "CHE", "NOR", "MYS", "THA", "IDN", "POL",
    "BEL", "SWE", "TUR", "SAU", "IRL", "AUT", "ZAF", "ROW",
]

COUNTRY_NAMES = {
    "USA": "United States", "CHN": "China", "DEU": "Germany", "JPN": "Japan",
    "GBR": "United Kingdom", "FRA": "France", "KOR": "Korea", "IND": "India",
    "MEX": "Mexico", "CAN": "Canada", "ITA": "Italy", "NLD": "Netherlands",
    "TWN": "Chinese Taipei", "VNM": "Viet Nam", "BGD": "Bangladesh", "BRA": "Brazil",
    "AUS": "Australia", "ESP": "Spain", "CHE": "Switzerland", "NOR": "Norway",
    "MYS": "Malaysia", "THA": "Thailand", "IDN": "Indonesia", "POL": "Poland",
    "BEL": "Belgium", "SWE": "Sweden", "TUR": "Turkiye", "SAU": "Saudi Arabia",
    "IRL": "Ireland", "AUT": "Austria", "ZAF": "South Africa", "ROW": "Rest of World",
}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_f64_array(arr: np.ndarray) -> str:
    """Deterministic SHA-256 of canonical little-endian IEEE-754 FP64 array bytes."""
    return hashlib.sha256(np.ascontiguousarray(arr, dtype="<f8").tobytes()).hexdigest()


def validate_oecd_split_entities(
    z_raw: np.ndarray,
    x_raw: np.ndarray,
    va_raw: np.ndarray,
    fd_raw: np.ndarray,
) -> dict[str, float]:
    """Verify OECD ICIO 2025 extended-table split-entity invariant (zero double-counting).

    In OECD ICIO 2025 extended tables:
      - Production (X, VA, Z rows/cols, FD supply rows) for China and Mexico resides
        exclusively on split rows (CN1/CN2, MX1/MX2); aggregate CHN/MEX rows are identically 0.
      - Final-demand destination columns (FD[:, c]) reside exclusively on aggregate CHN/MEX
        columns; split CN1/CN2 and MX1/MX2 destination columns are identically 0.
    """
    c_map = {iso: i for i, iso in enumerate(ICIO_2025_COUNTRIES)}
    for agg_iso, splits in (("CHN", ("CN1", "CN2")), ("MEX", ("MX1", "MX2"))):
        ai = c_map[agg_iso]
        sl = slice(ai * 50, (ai + 1) * 50)
        assert float(np.max(np.abs(x_raw[sl]))) == 0.0, f"{agg_iso} X row is non-zero!"
        assert float(np.max(np.abs(va_raw[sl]))) == 0.0, f"{agg_iso} VA row is non-zero!"
        assert float(np.max(np.abs(z_raw[sl, :]))) == 0.0, f"{agg_iso} Z rows are non-zero!"
        assert float(np.max(np.abs(z_raw[:, sl]))) == 0.0, f"{agg_iso} Z cols are non-zero!"
        assert float(np.max(np.abs(fd_raw[sl, :]))) == 0.0, f"{agg_iso} FD supply rows are non-zero!"
        assert float(fd_raw[:, ai].sum()) > 0.0, f"{agg_iso} FD destination column is zero!"
        for sp_iso in splits:
            si = c_map[sp_iso]
            sp_sl = slice(si * 50, (si + 1) * 50)
            assert float(x_raw[sp_sl].sum()) > 0.0, f"{sp_iso} X row is zero!"
            assert float(np.max(np.abs(fd_raw[:, si]))) == 0.0, f"{sp_iso} FD dest col is non-zero!"

    return {
        "chn_agg_production_max_abs": 0.0,
        "mex_agg_production_max_abs": 0.0,
        "cn1_cn2_fd_dest_max_abs": 0.0,
        "mx1_mx2_fd_dest_max_abs": 0.0,
    }


def load_from_rdata_dir(
    rdata_dir: pathlib.Path, year: int = 2022
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
    """Load official OECD ICIO 2025 .RData files directly via `pyreadr` and validate axis order."""
    try:
        import pyreadr
    except ImportError as exc:
        raise RuntimeError(
            "pyreadr is required for --rdata-dir. Install with `pip install pyreadr`."
        ) from exc

    files = {
        "Z": rdata_dir / "ICIO2025econZ.RData",
        "X": rdata_dir / "ICIO2025econX.RData",
        "VA": rdata_dir / "ICIO2025econVA.RData",
        "FD": rdata_dir / "ICIO2025econFD.RData",
    }
    file_hashes = {f.name: sha256_file(f) for f in files.values()}

    z_da = next(iter(pyreadr.read_r(str(files["Z"])).values()))
    x_df = next(iter(pyreadr.read_r(str(files["X"])).values()))
    va_df = next(iter(pyreadr.read_r(str(files["VA"])).values()))
    fd_da = next(iter(pyreadr.read_r(str(files["FD"])).values()))

    expected_nodes = [f"{c}_{ind}" for c in ICIO_2025_COUNTRIES for ind in ICIO_2025_INDUSTRIES]
    if list(x_df.columns) != expected_nodes:
        raise ValueError("X_RData column labels do not match ICIO_2025_COUNTRIES x ICIO_2025_INDUSTRIES")
    if list(va_df.columns) != expected_nodes:
        raise ValueError("VA_RData column labels do not match ICIO_2025_COUNTRIES x ICIO_2025_INDUSTRIES")

    yr = str(year)
    z_idx = list(z_da.coords[z_da.dims[0]].values).index(yr)
    fd_idx = list(fd_da.coords[fd_da.dims[0]].values).index(yr)

    z_raw = np.nan_to_num(z_da.values[z_idx].astype(np.float64), nan=0.0)
    x_raw = np.nan_to_num(x_df.loc[yr].values.astype(np.float64), nan=0.0)
    va_raw = np.nan_to_num(va_df.loc[yr].values.astype(np.float64), nan=0.0)
    fd_raw = np.nan_to_num(fd_da.values[fd_idx].astype(np.float64), nan=0.0)
    return z_raw, x_raw, va_raw, fd_raw, file_hashes


def build_aggregation_matrix(
    countries: list[str],
    sectors: list[tuple[str, str, list[str]]],
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact MECE aggregation matrices P_node (N_agg x 4250) and P_ctry (C_agg x 85).

    Merges OECD split China (CHN + CN1 + CN2 -> CHN) and split Mexico (MEX + MX1 + MX2 -> MEX)
    cleanly (validated disjoint between production rows and final-demand destination columns).
    All unlisted economies map into the final ROW bucket.
    """
    assert countries[-1] == "ROW"
    c_agg = len(countries)
    s_agg = len(sectors)
    n_agg = c_agg * s_agg

    ctry_to_idx = {code: i for i, code in enumerate(countries)}
    row_idx = ctry_to_idx["ROW"]

    # Verify sectors are an exact MECE partition of all 50 ISIC Rev.4 industries
    ind_to_sec: dict[str, int] = {}
    for s_i, (_, _, codes) in enumerate(sectors):
        for code in codes:
            assert code not in ind_to_sec, f"Duplicate industry {code}"
            ind_to_sec[code] = s_i
    assert set(ind_to_sec.keys()) == set(ICIO_2025_INDUSTRIES), "Sector map is not MECE"

    p_ctry = np.zeros((c_agg, len(ICIO_2025_COUNTRIES)), dtype=np.float64)
    p_node = np.zeros((n_agg, len(ICIO_2025_COUNTRIES) * len(ICIO_2025_INDUSTRIES)), dtype=np.float64)

    for raw_c_idx, raw_iso in enumerate(ICIO_2025_COUNTRIES):
        if raw_iso in ("CN1", "CN2"):
            target_iso = "CHN"
        elif raw_iso in ("MX1", "MX2"):
            target_iso = "MEX"
        else:
            target_iso = raw_iso
        agg_c = ctry_to_idx.get(target_iso, row_idx)
        p_ctry[agg_c, raw_c_idx] = 1.0
        for raw_s_idx, ind_code in enumerate(ICIO_2025_INDUSTRIES):
            agg_s = ind_to_sec[ind_code]
            p_node[agg_c * s_agg + agg_s, raw_c_idx * 50 + raw_s_idx] = 1.0

    # Verify exact partition: every raw column sums to 1.0
    assert np.all(p_ctry.sum(axis=0) == 1.0)
    assert np.all(p_node.sum(axis=0) == 1.0)
    return p_node, p_ctry


def build_policy_shocks(
    countries: list[str],
    sectors: list[tuple[str, str, list[str]]],
    fd_export_vec: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, str]]]:
    """Build K=4 counterfactual exogenous final-demand shock vectors `dY` (USD millions).

    All 4 shocks are calibrated strictly from cross-border final demand (`fd_export_vec`:
    exports of final goods and services, `sum_{d != c(i)} FD_{i, d}`). Endogenous
    intermediate exports (`Z` off-diagonal flows) are excluded to avoid double-counting
    intermediate production inside `dX = (I - A)^{-1} dY`.
    """
    c = len(countries)
    s = len(sectors)
    n = c * s
    c_idx = {code: i for i, code in enumerate(countries)}
    s_idx = {code: i for i, (code, _, _) in enumerate(sectors)}
    s_isic = {code: ",".join(isic) for code, _, isic in sectors}

    shocks = np.zeros((4, n), dtype=np.float64)
    meta: list[dict[str, str]] = []

    # Shock 0: +10% global cross-border final demand (exports of final goods & services)
    shocks[0, :] = 0.10 * fd_export_vec
    meta.append({
        "id": "global_final_export_demand_10pct",
        "label": "+10% Global Cross-Border Final Demand (Final Exports)",
        "calibration": "0.10 * FD_exp across all N country-sector nodes (excludes intermediate exports)",
        "countries": "ALL",
        "sectors": "ALL",
    })

    # Shock 1: 25% CHN electronics/tech final-export demand reallocation to peer hubs,
    # distributed proportionally to each peer's baseline cross-border final demand in that sector
    tech_code = "ELC" if "ELC" in s_idx else "TEC"
    tech_sec = s_idx[tech_code]
    chn_node = c_idx["CHN"] * s + tech_sec
    shift_amt = 0.25 * fd_export_vec[chn_node]
    shocks[1, chn_node] = -shift_amt
    peers = [p for p in ("USA", "MEX", "VNM", "TWN", "IND", "KOR") if p in c_idx]
    peer_nodes = [c_idx[p] * s + tech_sec for p in peers]
    weights = np.array([max(fd_export_vec[idx], 1.0) for idx in peer_nodes])
    weights /= weights.sum()
    for idx, w in zip(peer_nodes, weights):
        shocks[1, idx] += shift_amt * w
    peer_str = "/".join(peers)
    meta.append({
        "id": "chn_electronics_final_demand_reallocation_25pct",
        "label": f"25% CHN {tech_code} Final-Export Reallocation to {peer_str}",
        "calibration": (
            f"-25% CHN {tech_code} (ISIC {s_isic[tech_code]}) FD_exp reallocated to {peer_str} "
            "proportional to baseline peer FD_exp weights (zero net global dY)"
        ),
        "countries": f"CHN -> {peer_str}",
        "sectors": f"{tech_code} (ISIC {s_isic[tech_code]})",
    })

    # Shock 2: +15% DEU/FRA/ITA/NLD machinery, electronics & utilities/construction final exports
    eu_list = [p for p in ("DEU", "FRA", "ITA", "NLD") if p in c_idx]
    eu_sec_codes = [k for k in ("MCH", "ELC", "TEC", "UTL") if k in s_idx]
    for p in eu_list:
        for sc_code in eu_sec_codes:
            node = c_idx[p] * s + s_idx[sc_code]
            shocks[2, node] += 0.15 * fd_export_vec[node]
    eu_str = "/".join(eu_list)
    eu_sec_str = "+".join(f"{k}[{s_isic[k]}]" for k in eu_sec_codes)
    meta.append({
        "id": "eu4_machinery_elec_util_const_final_demand_15pct",
        "label": f"+15% {eu_str} Machinery, Electronics & Utilities/Construction Final Exports",
        "calibration": (
            f"+15% FD_exp in {eu_str} across {eu_sec_str} "
            "(note: UTL includes ISIC 41T43 construction alongside utilities 35, 36T39)"
        ),
        "countries": eu_str,
        "sectors": eu_sec_str,
    })

    # Shock 3: +20% BGD/VNM/IND textiles/apparel (or light mfg at S=8) final exports
    asia_list = [p for p in ("BGD", "VNM", "IND") if p in c_idx]
    rmg_code = "TEX" if "TEX" in s_idx else "LGT"
    rmg_sec = s_idx[rmg_code]
    for p in asia_list:
        node = c_idx[p] * s + rmg_sec
        shocks[3, node] += 0.20 * fd_export_vec[node]
    asia_str = "/".join(asia_list)
    meta.append({
        "id": "bgd_vnm_ind_textiles_final_demand_20pct",
        "label": f"+20% {asia_str} {rmg_code} Final-Export Demand Surge",
        "calibration": f"+20% FD_exp in {asia_str} for {rmg_code} (ISIC {s_isic[rmg_code]})",
        "countries": asia_str,
        "sectors": f"{rmg_code} (ISIC {s_isic[rmg_code]})",
    })

    return shocks, meta


def aggregate_and_save(
    name: str,
    z_raw: np.ndarray,
    x_raw: np.ndarray,
    va_raw: np.ndarray,
    fd_raw: np.ndarray,
    countries: list[str],
    sectors: list[tuple[str, str, list[str]]],
    out_dir: pathlib.Path,
) -> dict:
    p_node, p_ctry = build_aggregation_matrix(countries, sectors)
    c = len(countries)
    s = len(sectors)
    n = c * s

    z_agg = p_node @ z_raw @ p_node.T
    fd_agg = p_node @ fd_raw @ p_ctry.T  # (N, C)
    x_oecd = p_node @ x_raw
    va_oecd = p_node @ va_raw

    # Exact column-balance closure (standard OECD TiVA convention):
    # VA_closed = X_oecd - Z^T 1 (absorbs tiny OECD net taxes/statistical rounding ~1.37e-5 relative),
    # guaranteeing sum_i A_ij + v_j == 1.0 identically and v^T (I - A)^{-1} == 1^T to machine precision.
    va_closed = x_oecd - z_agg.sum(axis=0)
    max_raw_va_rel_diff = float(np.max(np.abs(va_closed - va_oecd) / np.maximum(x_oecd, 1.0)))

    # Verify positive gross output everywhere and non-negative transactions
    assert np.all(x_oecd > 0.0), f"Zero/negative output in {name}"
    assert np.all(z_agg >= 0.0), f"Negative Z entry in {name}"

    # Split gross exports into intermediate exports and cross-border final demand exports:
    #   Z_exp_i  = sum_{j not in c(i)} Z_{ij}
    #   FD_exp_i = sum_{d != c(i)} FD_{i, d}
    #   E_i      = Z_exp_i + FD_exp_i
    z_export_vec = np.zeros(n, dtype=np.float64)
    fd_export_vec = np.zeros(n, dtype=np.float64)
    for ci in range(c):
        lo = ci * s
        hi = lo + s
        z_dom = z_agg[lo:hi, lo:hi].sum(axis=1)
        z_tot = z_agg[lo:hi, :].sum(axis=1)
        fd_dom = fd_agg[lo:hi, ci]
        fd_tot = fd_agg[lo:hi, :].sum(axis=1)
        z_export_vec[lo:hi] = z_tot - z_dom
        fd_export_vec[lo:hi] = fd_tot - fd_dom

    e_vec = z_export_vec + fd_export_vec
    assert np.all(fd_export_vec >= 0.0), f"Negative cross-border final demand in {name}"

    # Build counterfactual shocks strictly from cross-border final demand (NO intermediate double-counting)
    shocks, shock_meta = build_policy_shocks(countries, sectors, fd_export_vec)

    bin_path = out_dir / f"{name}.bin"
    nbytes = write_input_bin(
        bin_path,
        c=c,
        s=s,
        z=z_agg,
        x=x_oecd,
        va=va_closed,
        e=e_vec,
        dy=shocks,
    )

    # Verify with live SciPy oracle
    parsed = read_input_bin(bin_path)
    oracle = solve_icio_numpy(parsed, use_scipy_inv=True)
    global_e = float(oracle["c_E"].sum())
    global_dva = float(oracle["c_DVA"].sum())
    global_fva = float(oracle["c_FVA"].sum())
    global_dvx = float(oracle["c_DVX"].sum())
    fva_dvx_rel_gap = abs(global_fva - global_dvx) / max(global_e, 1.0)
    sec_dva_fva_rel = float(np.max(np.abs(oracle["DVA"] + oracle["FVA"] - e_vec)) / max(global_e, 1.0))
    ctry_dva_fva_rel = float(
        np.max(np.abs(oracle["c_DVA"] + oracle["c_FVA"] - oracle["c_E"])) / max(global_e, 1.0)
    )

    assert oracle["max_identity_err"] < 1e-12, f"Identity error too large: {oracle['max_identity_err']}"
    assert fva_dvx_rel_gap < 1e-12, f"Global FVA != DVX: {fva_dvx_rel_gap}"
    assert sec_dva_fva_rel < 1e-12 and ctry_dva_fva_rel < 1e-12

    meta_entry = {
        "name": name,
        "file": bin_path.name,
        "bytes": nbytes,
        "sha256": sha256_file(bin_path),
        "N": n,
        "C": c,
        "S": s,
        "K": int(shocks.shape[0]),
        "countries": countries,
        "country_names": {code: COUNTRY_NAMES[code] for code in countries},
        "sectors": [{"code": code, "label": lbl, "isic_rev4": codes} for code, lbl, codes in sectors],
        "shocks": shock_meta,
        "totals_usd_millions": {
            "world_gross_output": round(float(x_oecd.sum()), 2),
            "world_value_added": round(float(va_closed.sum()), 2),
            "world_final_demand": round(float(fd_agg.sum()), 2),
            "world_gross_exports": round(global_e, 2),
            "world_intermediate_exports": round(float(z_export_vec.sum()), 2),
            "world_final_exports": round(float(fd_export_vec.sum()), 2),
            "world_dva": round(global_dva, 2),
            "world_fva": round(global_fva, 2),
            "world_dvx": round(global_dvx, 2),
        },
        "accounting_verification": {
            "max_raw_oecd_va_closure_rel_diff": max_raw_va_rel_diff,
            "max_vB_minus_1": oracle["max_identity_err"],
            "sector_dva_plus_fva_minus_e_rel": sec_dva_fva_rel,
            "country_dva_plus_fva_minus_e_rel": ctry_dva_fva_rel,
            "global_fva_minus_dvx_rel": fva_dvx_rel_gap,
        },
    }

    print(
        f"[{name}] N={n:3d} ({c:2d}x{s:2d}) | {nbytes / 1024:7.1f} KiB | "
        f"World X=${x_oecd.sum()/1e6:.2f}T, VA=${va_closed.sum()/1e6:.2f}T, "
        f"E=${global_e/1e6:.2f}T (FD_exp=${fd_export_vec.sum()/1e6:.2f}T, "
        f"Z_exp=${z_export_vec.sum()/1e6:.2f}T) | "
        f"max|v^T B - 1|={oracle['max_identity_err']:.2e}"
    )

    if name == "oecd_icio_2022_16x16":
        print("\n  Real OECD ICIO 2025 (2022) TiVA-Style GVC Positioning (N=256, 16x16):")
        hdr = (
            f"  {'ISO':<5} {'Exports ($B)':>12} {'DVA %':>8} "
            f"{'FVA % (Bwd)':>12} {'DVX % (Fwd)':>12} {'GVC %':>8}"
        )
        print(hdr)
        for idx, iso in enumerate(countries):
            ce = oracle["c_E"][idx]
            dva_p = 100.0 * oracle["c_DVA"][idx] / ce
            fva_p = 100.0 * oracle["c_FVA"][idx] / ce
            dvx_p = 100.0 * oracle["c_DVX"][idx] / ce
            print(f"  {iso:<5} {ce/1e3:12.1f} {dva_p:8.2f} {fva_p:12.2f} {dvx_p:12.2f} {fva_p+dvx_p:8.2f}")
        print("\n  Counterfactual Cross-Border Final-Demand Shocks (N=256):")
        for k_i, sm in enumerate(shock_meta):
            dy_b = shocks[k_i].sum() / 1e3
            dx_b = oracle["dX"][k_i].sum() / 1e3
            dva_b = oracle["dVA"][k_i].sum() / 1e3
            print(
                f"    [{k_i}] {sm['label']}: "
                f"dY=${dy_b:+.2f}B, dX=${dx_b:+.2f}B, dVA=${dva_b:+.2f}B | "
                f"USA={oracle['dVA'][k_i, 0]/1e3:+.2f}B, "
                f"CHN={oracle['dVA'][k_i, 1]/1e3:+.2f}B, "
                f"DEU={oracle['dVA'][k_i, 2]/1e3:+.2f}B"
            )
        print()

    return meta_entry


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare OECD ICIO 2025 (2022) binary datasets.")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        "--src-dir",
        type=pathlib.Path,
        help="Directory containing pre-extracted Z_2022.npz, X_2022.npz, VA_2022.npz, FD_2022.npz",
    )
    src_group.add_argument(
        "--rdata-dir",
        type=pathlib.Path,
        help="Directory containing official OECD ICIO2025econ{Z,X,VA,FD}.RData files (parsed via pyreadr)",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=ROOT / "data",
        help="Destination directory for binary datasets and manifest.json",
    )
    args = parser.parse_args()

    if args.rdata_dir is not None:
        z_raw, x_raw, va_raw, fd_raw, input_file_hashes = load_from_rdata_dir(args.rdata_dir, year=2022)
        ingest_mode = "direct_oecd_rdata_pyreadr"
    else:
        z_raw = np.load(args.src_dir / "Z_2022.npz")["data"].astype(np.float64)
        x_raw = np.load(args.src_dir / "X_2022.npz")["data"].astype(np.float64)
        va_raw = np.load(args.src_dir / "VA_2022.npz")["data"].astype(np.float64)
        fd_raw = np.load(args.src_dir / "FD_2022.npz")["data"].astype(np.float64)
        input_file_hashes = {
            f"{m}_2022.npz": sha256_file(args.src_dir / f"{m}_2022.npz") for m in ("Z", "X", "VA", "FD")
        }
        ingest_mode = "pre_extracted_npz_from_oecd_rdata"

    assert z_raw.shape == (4250, 4250)
    assert x_raw.shape == (4250,)
    assert va_raw.shape == (4250,)
    assert fd_raw.shape == (4250, 85)

    split_checks = validate_oecd_split_entities(z_raw, x_raw, va_raw, fd_raw)

    specs = [
        ("oecd_icio_2022_8x8", COUNTRIES_8, SECTORS_8),
        ("oecd_icio_2022_16x8", COUNTRIES_16, SECTORS_8),
        ("oecd_icio_2022_16x16", COUNTRIES_16, SECTORS_16),
        ("oecd_icio_2022_32x16", COUNTRIES_32, SECTORS_16),
    ]

    datasets = {}
    for name, c_list, s_list in specs:
        datasets[name] = aggregate_and_save(
            name, z_raw, x_raw, va_raw, fd_raw, c_list, s_list, args.out_dir
        )

    manifest = {
        "schema_version": "1.1",
        "primary_dataset": "oecd_icio_2022_16x16",
        "source": {
            "name": "OECD Inter-Country Input-Output (ICIO) Tables, 2025 Edition",
            "benchmark_year": 2022,
            "raw_dimensions": "85 entities x 50 ISIC Rev.4 industries (4,250 x 4,250)",
            "units": "Millions of current USD",
            "url": "https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html",
            "tiva_url": "https://www.oecd.org/en/topics/sub-issues/trade-in-value-added.html",
            "archive_urls": [
                "https://webfs-sti.oecd.org/files/STI-PIE/ICIO/2025/ICIO2025econZ.zip",
                "https://webfs-sti.oecd.org/files/STI-PIE/ICIO/2025/ICIO2025econOTHER.zip",
            ],
            "licence": "OECD Terms and Conditions (https://www.oecd.org/en/about/terms-conditions.html)",
            "extraction_date": "2026-04-07",
            "ingest_mode": ingest_mode,
            "reproduction_note": (
                "Download ICIO2025econZ.zip and ICIO2025econOTHER.zip from the OECD archive URLs, "
                "extract ICIO2025econ{Z,X,VA,FD}.RData (use 7z for Deflate64 econZ.zip), and run "
                "`python scripts/prepare_oecd_icio_data.py --rdata-dir <dir>` to verify axis labels "
                "and regenerate all four .bin files identically."
            ),
            "split_entity_validation": split_checks,
            "raw_array_f64le_sha256": {
                "Z_2022": sha256_f64_array(z_raw),
                "X_2022": sha256_f64_array(x_raw),
                "VA_2022": sha256_f64_array(va_raw),
                "FD_2022": sha256_f64_array(fd_raw),
            },
            "raw_input_file_sha256": input_file_hashes,
        },
        "citations": [
            (
                "Leontief, W. (1936). Quantitative Input and Output Relations in the Economic "
                "Systems of the United States. Review of Economics and Statistics, 18(3), 105-125."
            ),
            (
                "OECD (2025). OECD Inter-Country Input-Output (ICIO) Tables, 2025 Edition & "
                "Trade in Value Added (TiVA) Database."
            ),
            (
                "Koopman, R., Wang, Z., & Wei, S.-J. (2014). Tracing Value-Added and Double "
                "Counting in Gross Exports. American Economic Review, 104(2), 459-494."
            ),
            (
                "Wang, Z., Wei, S.-J., & Zhu, K. (2013/2018). Quantifying International "
                "Production Sharing at the Bilateral and Sector Levels. NBER Working Paper 19677."
            ),
        ],
        "datasets": datasets,
    }

    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote manifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
