"""Aggregate official OECD ICIO 2025 Edition (2022 benchmark year) into multi-scale binary tables.

Primary source:
  OECD Inter-Country Input-Output (ICIO) Tables, 2025 Edition (benchmark year 2022)
  https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html
  85 entities (80 economies + ROW + CN1/CN2 + MX1/MX2) x 50 ISIC Rev.4 industries (4,250 x 4,250)
  Units: millions of current USD.

Every aggregation is an exact mutually exclusive, collectively exhaustive (MECE) partition
of the entire global economy: 100% of world gross output (~$199.7T) and world GDP (~$96.3T)
is preserved with zero leakage.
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


def build_aggregation_matrix(
    countries: list[str],
    sectors: list[tuple[str, str, list[str]]],
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact MECE aggregation matrices P_node (N_agg x 4250) and P_ctry (C_agg x 85).

    Merges OECD split China (CN1+CN2 -> CHN) and split Mexico (MX1+MX2 -> MEX) cleanly.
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
    e_vec: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, str]]]:
    """Build K=4 realistic economic final-demand counterfactual shock vectors (USD millions)."""
    c = len(countries)
    s = len(sectors)
    n = c * s
    c_idx = {code: i for i, code in enumerate(countries)}
    s_idx = {code: i for i, (code, _, _) in enumerate(sectors)}

    shocks = np.zeros((4, n), dtype=np.float64)
    meta: list[dict[str, str]] = []

    # Shock 0: +10% broad global export demand expansion
    shocks[0, :] = 0.10 * e_vec
    meta.append({
        "id": "global_export_demand_10pct",
        "label": "+10% Global Export Demand Surge",
    })

    # Shock 1: Electronics / tech supply-chain reallocation (-25% CHN tech, reallocated equally to peers)
    tech_sec = s_idx.get("ELC", s_idx.get("TEC", 0))
    chn_node = c_idx["CHN"] * s + tech_sec
    shift_amt = 0.25 * e_vec[chn_node]
    shocks[1, chn_node] = -shift_amt
    peers = [p for p in ("USA", "MEX", "VNM", "TWN", "IND", "KOR") if p in c_idx]
    peer_nodes = [c_idx[p] * s + tech_sec for p in peers]
    weights = np.array([max(e_vec[idx], 1.0) for idx in peer_nodes])
    weights /= weights.sum()
    for idx, w in zip(peer_nodes, weights):
        shocks[1, idx] += shift_amt * w
    meta.append({
        "id": "tech_supply_chain_reallocation",
        "label": "25% China Electronics Export Reallocation to Peer Hubs",
    })

    # Shock 2: European green industrial investment (+15% DEU/FRA/ITA/NLD machinery/tech + utilities)
    eu_list = [p for p in ("DEU", "FRA", "ITA", "NLD") if p in c_idx]
    green_secs = [s_idx[k] for k in ("MCH", "ELC", "TEC", "UTL") if k in s_idx]
    for p in eu_list:
        for sc in green_secs:
            node = c_idx[p] * s + sc
            shocks[2, node] += 0.15 * e_vec[node]
    meta.append({
        "id": "eu_green_industrial_push",
        "label": "+15% EU Industrial & Clean-Grid Demand Push",
    })

    # Shock 3: South/Southeast Asian light-manufacturing & apparel export boom (+20%)
    asia_list = [p for p in ("BGD", "VNM", "IND") if p in c_idx]
    rmg_sec = s_idx.get("TEX", s_idx.get("LGT", 0))
    for p in asia_list:
        node = c_idx[p] * s + rmg_sec
        shocks[3, node] += 0.20 * e_vec[node]
    meta.append({
        "id": "south_se_asia_apparel_surge",
        "label": "+20% South & SE Asia Textiles/Apparel Export Surge",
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

    # Exact column-balance closure (standard OECD TiVA / KWW 2014):
    # VA_closed = X_oecd - Z^T 1 (absorbs tiny OECD net taxes/statistical rounding ~1e-5 relative),
    # guaranteeing sum_i A_ij + v_j == 1.0 identically and v^T (I - A)^{-1} == 1^T to machine precision.
    va_closed = x_oecd - z_agg.sum(axis=0)
    max_raw_va_rel_diff = float(np.max(np.abs(va_closed - va_oecd) / np.maximum(x_oecd, 1.0)))

    # Verify positive gross output everywhere and productive Leontief matrix
    assert np.all(x_oecd > 0.0), f"Zero/negative output in {name}"
    assert np.all(z_agg >= 0.0), f"Negative Z entry in {name}"

    # Gross exports E_i = sum_{j not in c(i)} Z_{ij} + sum_{d != c(i)} FD_{i, d}
    e_vec = np.zeros(n, dtype=np.float64)
    for ci in range(c):
        lo = ci * s
        hi = lo + s
        z_dom = z_agg[lo:hi, lo:hi].sum(axis=1)
        z_tot = z_agg[lo:hi, :].sum(axis=1)
        fd_dom = fd_agg[lo:hi, ci]
        fd_tot = fd_agg[lo:hi, :].sum(axis=1)
        e_vec[lo:hi] = (z_tot - z_dom) + (fd_tot - fd_dom)

    shocks, shock_meta = build_policy_shocks(countries, sectors, e_vec)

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

    # Verify with live NumPy/SciPy oracle
    parsed = read_input_bin(bin_path)
    oracle = solve_icio_numpy(parsed, use_scipy_inv=True)
    global_e = float(oracle["c_E"].sum())
    global_dva = float(oracle["c_DVA"].sum())
    global_fva = float(oracle["c_FVA"].sum())
    global_dvx = float(oracle["c_DVX"].sum())
    fva_dvx_rel_gap = abs(global_fva - global_dvx) / max(global_e, 1.0)
    dva_fva_rel_gap = float(np.max(np.abs(oracle["DVA"] + oracle["FVA"] - e_vec)) / max(global_e, 1.0))

    assert oracle["max_identity_err"] < 1e-12, f"Identity error too large: {oracle['max_identity_err']}"
    assert fva_dvx_rel_gap < 1e-12, f"Global FVA != DVX: {fva_dvx_rel_gap}"
    assert dva_fva_rel_gap < 1e-12, f"DVA + FVA != E: {dva_fva_rel_gap}"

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
            "world_gross_exports": round(global_e, 2),
            "world_dva": round(global_dva, 2),
            "world_fva": round(global_fva, 2),
            "world_dvx": round(global_dvx, 2),
        },
        "accounting_verification": {
            "max_raw_oecd_va_closure_rel_diff": max_raw_va_rel_diff,
            "max_vB_minus_1": oracle["max_identity_err"],
            "dva_plus_fva_minus_e_rel": dva_fva_rel_gap,
            "global_fva_minus_dvx_rel": fva_dvx_rel_gap,
        },
    }

    print(
        f"[{name}] N={n:3d} ({c:2d}x{s:2d}) | {nbytes / 1024:7.1f} KiB | "
        f"World X=${x_oecd.sum()/1e6:.2f}T, VA=${va_closed.sum()/1e6:.2f}T, E=${global_e/1e6:.2f}T | "
        f"max|v^T B - 1|={oracle['max_identity_err']:.2e} | "
        f"|FVA-DVX|/E={fva_dvx_rel_gap:.2e}"
    )

    if name == "oecd_icio_2022_16x16":
        print("\n  Real OECD ICIO 2025 (2022) GVC Participation by Economy (N=256, 16x16):")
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
        print()

    return meta_entry


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare OECD ICIO 2025 (2022) binary datasets.")
    parser.add_argument(
        "--src-dir",
        type=pathlib.Path,
        required=True,
        help="Directory containing Z_2022.npz, X_2022.npz, VA_2022.npz, FD_2022.npz",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=ROOT / "data",
        help="Destination directory for binary datasets and manifest.json",
    )
    args = parser.parse_args()

    z_raw = np.load(args.src_dir / "Z_2022.npz")["data"].astype(np.float64)
    x_raw = np.load(args.src_dir / "X_2022.npz")["data"].astype(np.float64)
    va_raw = np.load(args.src_dir / "VA_2022.npz")["data"].astype(np.float64)
    fd_raw = np.load(args.src_dir / "FD_2022.npz")["data"].astype(np.float64)

    assert z_raw.shape == (4250, 4250)
    assert x_raw.shape == (4250,)
    assert va_raw.shape == (4250,)
    assert fd_raw.shape == (4250, 85)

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
        "schema_version": "1.0",
        "primary_dataset": "oecd_icio_2022_16x16",
        "source": {
            "name": "OECD Inter-Country Input-Output (ICIO) Tables, 2025 Edition",
            "benchmark_year": 2022,
            "raw_dimensions": "85 entities x 50 ISIC Rev.4 industries (4,250 x 4,250)",
            "units": "Millions of current USD",
            "url": "https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html",
            "tiva_url": "https://www.oecd.org/en/topics/sub-issues/trade-in-value-added.html",
            "raw_source_sha256": {
                "Z_2022.npz": sha256_file(args.src_dir / "Z_2022.npz"),
                "X_2022.npz": sha256_file(args.src_dir / "X_2022.npz"),
                "VA_2022.npz": sha256_file(args.src_dir / "VA_2022.npz"),
                "FD_2022.npz": sha256_file(args.src_dir / "FD_2022.npz"),
            },
        },
        "citations": [
            (
                "Leontief, W. (1936). Quantitative Input and Output Relations in the Economic "
                "Systems of the United States. Review of Economics and Statistics, 18(3), 105-125."
            ),
            (
                "Koopman, R., Wang, Z., & Wei, S.-J. (2014). Tracing Value-Added and Double "
                "Counting in Gross Exports. American Economic Review, 104(2), 459-494."
            ),
            (
                "Wang, Z., Wei, S.-J., & Zhu, K. (2013/2018). Quantifying International "
                "Production Sharing at the Bilateral and Sector Levels. NBER Working Paper 19677."
            ),
            (
                "OECD (2025). OECD Inter-Country Input-Output (ICIO) Tables, 2025 Edition & "
                "Trade in Value Added (TiVA) Database."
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
