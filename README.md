![icio-silicon header](assets/header.jpg)

# `icio-silicon`

**Multi-Region Input-Output (OECD ICIO 2025) Leontief Inverse $(I - A)^{-1}$ & Koopman–Wang–Wei (KWW) / OECD TiVA Global Value Chain Decomposition in Pure Raw ARM64 + 128-bit NEON Machine Code on Apple Silicon.**

- **Zero C compiler, zero assembler, zero linker, zero `libc`/`libm`:** `silicon/build_icio.py` emits a standalone, ad-hoc SHA-256 signed macOS ARM64 Mach-O executable (`dist/icio_arm64`, **16,631 bytes**, **876 ARM64 instructions**, **101 NEON SIMD opcodes**, `nm -u` empty) using Python stdlib only and direct XNU kernel traps (`svc #0x80`).
- **Real Primary-Source Global Data (Zero Mock Data):** Official **OECD Inter-Country Input-Output (ICIO) Tables, 2025 Edition (benchmark year 2022)** aggregated as exact MECE partitions of the entire $199.69T global gross output / $96.28T world GDP economy across four scales: $N = 64$ ($8 \times 8$), $N = 128$ ($16 \times 8$), $N = 256$ ($16 \times 16$, primary), and $N = 512$ ($32 \times 16$), with SHA-256 receipts in [`data/manifest.json`](data/manifest.json).
- **Class A FP64 Numerical Parity (`< 1e-12`):** Exact Leontief inverse parity against `scipy.linalg.inv` (`3.77e-15` max error at $N = 256$), bit-for-bit identical (`0.00e+00`) against matched-algorithm `clang -O3 -mcpu=native`, and exact macroeconomic accounting identities:
  - $\max_j |(v^\top B)_j - 1| = 2.9976021664879227 \times 10^{-15}$
  - $\max_j |\text{DVA}_j + \text{FVA}_j - E_j| / E_{\text{world}} = 4.17 \times 10^{-17}$
  - $|\sum_j \text{FVA}_j - \sum_i \text{DVX}_i| / E_{\text{world}} = 0.00 \times 10^{0}$

---

## 1. Econometric & Accounting Formulation

Given an inter-country intermediate transaction matrix $Z \in \mathbb{R}^{N \times N}$ ($N = C \cdot S$ country-sectors), gross output $X \in \mathbb{R}^N_{>0}$, value added $\text{VA} = X - Z^\top \mathbf{1} \in \mathbb{R}^N$, gross exports $E \in \mathbb{R}^N$, and $K$ counterfactual final-demand shock vectors $\Delta Y^{(k)} \in \mathbb{R}^N$:

1. **Technical & Value-Added Coefficients (Leontief 1936):**
   $$A_{ij} = \frac{Z_{ij}}{X_j}, \qquad v_j = \frac{\text{VA}_j}{X_j} = 1 - \sum_{i=1}^N A_{ij}$$
2. **Global Leontief Inverse via Partial-Pivoting LU ($P(I - A) = LU$):**
   $$B = (I - A)^{-1}, \qquad L Y = P, \quad U B = Y$$
   By column closure, $v^\top = \mathbf{1}^\top (I - A) \implies v^\top B = \mathbf{1}^\top$ identically for every country-sector column.
3. **Value-Added in Trade Matrix & KWW / OECD TiVA GVC Decomposition (Koopman, Wang & Wei 2014, *AER*; Wang, Wei & Zhu 2013/2018):**
   Let $T = \hat{V} B \hat{E}$ with entry $T_{ij} = v_i B_{ij} E_j$. For each country $c \in \{0,\dots,C-1\}$ occupying block $\mathcal{I}_c = [cS, (c+1)S)$:
   - **Domestic Value Added in Exports:** $\text{DVA}_j = \left(\sum_{i \in \mathcal{I}_{c(j)}} v_i B_{ij}\right) E_j$
   - **Foreign Value Added in Exports (Backward GVC Participation):** $\text{FVA}_j = \left(\sum_{i \notin \mathcal{I}_{c(j)}} v_i B_{ij}\right) E_j$
   - **Indirect Domestic Value Added in Third-Country Exports (Forward GVC Participation):** $\text{DVX}_i = v_i \sum_{j \notin \mathcal{I}_{c(i)}} B_{ij} E_j$
   - **Global Exactness:** $\text{DVA}_j + \text{FVA}_j = E_j$ for every sector $j$, and $\sum_{j=1}^N \text{FVA}_j = \sum_{i=1}^N \text{DVX}_i$ globally.
4. **Multi-Scenario Counterfactual Demand Shocks:**
   $$\Delta X^{(k)} = B \Delta Y^{(k)}, \qquad \Delta \text{VA}_c^{(k)} = \sum_{i \in \mathcal{I}_c} v_i \Delta X_i^{(k)}, \qquad \sum_{c=1}^C \Delta \text{VA}_c^{(k)} = \sum_{i=1}^N \Delta Y_i^{(k)}$$

---

## 2. Benchmark & Real OECD ICIO 2025 (Year 2022) Results

![icio-silicon benchmark and OECD ICIO 2025 GVC positioning](assets/icio_benchmark.png)

### Compute-Only & End-to-End CLI Performance (`Apple M5`, macOS 27.3.1, `Apple clang 21.0.0`)

All timings are medians over warm repetitions (15 reps for $N \le 256$, 9 reps for $N = 512$). Compute-only timings for `icio_arm64` and `icio_c` are measured inside each binary via hardware `ISB + MRS CNTVCT_EL0` cycles (excluding file `open`/`mmap`/`write`). End-to-end CLI timings measure full subprocess wall-clock execution.

| Dataset (OECD ICIO 2025, 2022) | $N$ ($C \times S$) | `icio_arm64` Compute | `C -O3` Compute | ARM64 vs C | `NumPy/Acc` Compute | `icio_arm64` E2E CLI | `NumPy/Acc` E2E CLI | ARM64 vs NumPy E2E |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oecd_icio_2022_8x8` | 64 (8×8) | **0.044 ms** | 0.052 ms | **1.17×** | 0.074 ms | **2.19 ms** | 116.94 ms | **53.5×** |
| `oecd_icio_2022_16x8` | 128 (16×8) | **0.322 ms** | 0.348 ms | **1.08×** | 0.217 ms | **2.70 ms** | 126.88 ms | **47.0×** |
| `oecd_icio_2022_16x16` *(primary)* | 256 (16×16) | **3.519 ms** | 3.682 ms | **1.05×** | 0.837 ms | **6.20 ms** | 110.39 ms | **17.8×** |
| `oecd_icio_2022_32x16` | 512 (32×16) | **26.574 ms** | 28.022 ms | **1.05×** | 3.842 ms | **29.34 ms** | 113.50 ms | **3.9×** |

### Class A FP64 Parity & Exact Accounting Identity Audit (17-Digit Receipts)

| Dataset | Parity Class | $\max \|B_{\text{ARM}} - B_{\text{SciPy}}\|$ | $\max \|B_{\text{ARM}} - B_{\text{NumPy}}\|$ | $\max \|B_{\text{ARM}} - B_{\text{C}}\|$ | $\max \|(v^\top B)_j - 1\|$ | $\|\sum \text{FVA} - \sum \text{DVX}\| / E$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `8x8` ($N=64$) | **Class A** | `1.1102230246251565e-15` | `6.661338147750939e-16` | `0.0000000000000000e+00` | `1.3322676295501878e-15` | `5.10041755573625e-17` |
| `16x8` ($N=128$) | **Class A** | `2.8865798640254070e-15` | `6.661338147750939e-16` | `0.0000000000000000e+00` | `1.9984014443252818e-15` | `0.0000000000000000e+00` |
| `16x16` ($N=256$) | **Class A** | `3.7747582837255320e-15` | `4.440892098500626e-16` | `0.0000000000000000e+00` | `2.9976021664879227e-15` | `0.0000000000000000e+00` |
| `32x16` ($N=512$) | **Class A** | `5.7731597280508140e-15` | `6.661338147750939e-16` | `0.0000000000000000e+00` | `4.1078251911130790e-15` | `0.0000000000000000e+00` |

### Real OECD ICIO 2025 (Year 2022, $N=256$) GVC Decomposition Output from `dist/icio_arm64`

| Economy | Gross Exports ($B) | DVA (%) | FVA % (Backward GVC) | DVX % (Forward GVC) | Total GVC Participation (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **USA** (United States) | 2,649.2 | 91.76% | 8.24% | 20.60% | 28.84% |
| **CHN** (China) | 3,338.6 | 84.56% | 15.44% | 16.49% | 31.93% |
| **DEU** (Germany) | 1,697.1 | 74.34% | 25.66% | 14.24% | 39.91% |
| **JPN** (Japan) | 900.4 | 79.87% | 20.13% | 18.53% | 38.66% |
| **GBR** (United Kingdom) | 895.7 | 81.95% | 18.05% | 15.23% | 33.28% |
| **FRA** (France) | 889.8 | 74.72% | 25.28% | 14.29% | 39.57% |
| **KOR** (Korea) | 781.5 | 65.14% | 34.86% | 17.47% | 52.33% |
| **IND** (India) | 731.8 | 76.61% | 23.39% | 12.59% | 35.98% |
| **MEX** (Mexico) | 599.5 | 69.04% | 30.96% | 8.19% | 39.15% |
| **TWN** (Chinese Taipei) | 499.8 | 68.30% | 31.70% | 19.47% | 51.17% |
| **VNM** (Viet Nam) | 377.6 | 51.25% | 48.75% | 9.39% | 58.14% |
| **BGD** (Bangladesh) | 49.2 | 89.00% | 11.00% | 5.65% | 16.65% |

**Multi-Scenario Counterfactual Shocks ($K = 4$, computed inside the same `icio_arm64` pass):**

| Policy Shock Scenario | Global $\Delta Y$ ($B) | Global $\Delta X$ ($B) | Global $\Delta \text{VA}$ ($B) | USA $\Delta \text{VA}$ ($B) | CHN $\Delta \text{VA}$ ($B) | DEU $\Delta \text{VA}$ ($B) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| +10% Global Export Demand Surge | +2,231.87 | +5,151.76 | +2,231.87 | +297.64 | +337.35 | +150.32 |
| 25% China Electronics Reallocation to Peer Hubs | 0.00 | -187.34 | 0.00 | +37.31 | -164.81 | -0.08 |
| +15% EU Industrial & Clean-Grid Push | +93.46 | +230.64 | +93.46 | +2.28 | +4.00 | +40.01 |
| +20% South & SE Asia Apparel Surge | +26.97 | +78.27 | +26.97 | +0.52 | +3.18 | +0.14 |

---

## 3. Raw ARM64 + NEON Machine-Code Disassembly (`otool -tvj dist/icio_arm64`)

The $O(N^3)$ bottlenecks (LU elimination, forward substitution $LY=P$, and backward substitution $UB=Y$) share a single 4-row register-blocked 128-bit NEON kernel (`_row_axpy_neg_4`) that loads the pivot row once from L1 into `q4, q5` and executes 8 independent `fmls.2d` instructions per iteration across four destination rows simultaneously:

| Virtual Address | Raw Hex Word | ARM64 / NEON Disassembly | Role |
| :--- | :--- | :--- | :--- |
| `0x1000019f8` | `acc11424` | `ldp q4, q5, [x1], #0x20` | Load 4 FP64 pivot elements once (post-inc +32 B) |
| `0x1000019fc` | `ad404410` | `ldp q16, q17, [x0]` | Load 4 FP64 elements from destination row $i$ |
| `0x100001a00` | `ad404c92` | `ldp q18, q19, [x4]` | Load 4 FP64 elements from destination row $i+1$ |
| `0x100001a04` | `ad4054b4` | `ldp q20, q21, [x5]` | Load 4 FP64 elements from destination row $i+2$ |
| `0x100001a08` | `ad405cd6` | `ldp q22, q23, [x6]` | Load 4 FP64 elements from destination row $i+3$ |
| `0x100001a0c` | `4ee0cc90` | `fmls.2d v16, v4, v0` | Row $i$: $d_{0:1} \leftarrow d_{0:1} - s_0 \cdot p_{0:1}$ |
| `0x100001a10` | `4ee0ccb1` | `fmls.2d v17, v5, v0` | Row $i$: $d_{2:3} \leftarrow d_{2:3} - s_0 \cdot p_{2:3}$ |
| `0x100001a14` | `4ee1cc92` | `fmls.2d v18, v4, v1` | Row $i+1$: $d_{0:1} \leftarrow d_{0:1} - s_1 \cdot p_{0:1}$ |
| `0x100001a18` | `4ee1ccb3` | `fmls.2d v19, v5, v1` | Row $i+1$: $d_{2:3} \leftarrow d_{2:3} - s_1 \cdot p_{2:3}$ |
| `0x100001a1c` | `4ee2cc94` | `fmls.2d v20, v4, v2` | Row $i+2$: $d_{0:1} \leftarrow d_{0:1} - s_2 \cdot p_{0:1}$ |
| `0x100001a20` | `4ee2ccb5` | `fmls.2d v21, v5, v2` | Row $i+2$: $d_{2:3} \leftarrow d_{2:3} - s_2 \cdot p_{2:3}$ |
| `0x100001a24` | `4ee3cc96` | `fmls.2d v22, v4, v3` | Row $i+3$: $d_{0:1} \leftarrow d_{0:1} - s_3 \cdot p_{0:1}$ |
| `0x100001a28` | `4ee3ccb7` | `fmls.2d v23, v5, v3` | Row $i+3$: $d_{2:3} \leftarrow d_{2:3} - s_3 \cdot p_{2:3}$ |
| `0x100001a2c` | `ac814410` | `stp q16, q17, [x0], #0x20` | Store 4 updated FP64 elements back to row $i$ |
| `0x100001bf8` | `4e64cc40` | `fmla.2d v0, v2, v4` | `_dot_neon` dual-accumulator FP64 dot product (`DVX`, `dX`, `dVA`) |
| `0x100001c28` | `7e70d800` | `faddp.2d d0, v0` | Horizontal 2-lane FP64 reduction into scalar `d0` |

**Binary Footprint & Hygiene:**
- Total signed Mach-O size: **16,631 bytes** (text code = 3,504 bytes / 876 instructions; rodata = 16 bytes)
- NEON opcodes: **101** (47 `.2d`/`.16b` vector ALU + 54 128-bit `q` load/store)
- External symbols (`nm -u`): **0** (`no symbols`)
- Code signature (`codesign -vvv`): **valid on disk** (inline SHA-256 `LC_CODE_SIGNATURE`)

---

## 4. Scope, Limitations & Where We Lose

We report trade-offs transparently rather than cherry-picking favorable sizes:

1. **Where Apple Accelerate / AMX / SME2 Dominates (`N >= 128` Compute-Only):** `numpy.linalg.solve` delegates to Apple's Accelerate `dgetrf`/`dgetrs`, which runs cache-blocked Level-3 BLAS (`dgemm`/`dtrsm`) on Apple Silicon's dedicated **AMX / SME2 matrix coprocessor** with multi-threading. At $N = 256$, Accelerate compute is **4.2× faster** (`0.84 ms` vs `3.52 ms`); at $N = 512$, Accelerate is **6.9× faster** (`3.84 ms` vs `26.57 ms`); and on full unaggregated OECD ICIO tables ($N = 4,250$, ~138 MB dense matrix), single-threaded Level-2 NEON LU is uncompetitive against multi-threaded AMX/SME2 BLAS-3 (and should not be used there).
2. **Where `icio_arm64` Wins:**
   - **Matched-algorithm efficiency:** Beats `clang -O3 -mcpu=native` by **1.05×–1.17×** across every tested scale ($N = 64$ to $N = 512$) with **bit-for-bit identical (`0.00e+00`) FP64 output**, using 4-row register-blocked NEON `fmls.2d` loops.
   - **Zero-startup CLI & embedded latency:** For small-to-medium regional/multi-country IO systems ($N \le 512$), `icio_arm64` completes end-to-end (process spawn + mmap + solve + TiVA + 4 counterfactuals + output write) in **2.2–29.3 ms**, outperforming fresh Python+NumPy CLI invocations by **3.9×–53.5×**. At $N = 64$, `icio_arm64` even beats Accelerate on **compute-only** (`0.044 ms` vs `0.074 ms`, **1.66×**).
   - **Cryptographic auditability & zero runtime dependencies:** The entire solver is 876 inspectable ARM64 instructions inside a 16.6 KiB signed binary with zero dynamic library calls.
3. **Platform & Numerical Scope:** Targets Apple Silicon macOS (`arm64-apple-darwin`) via raw XNU syscalls. Assumes productive, non-singular $(I - A)$ matrices (spectral radius $\rho(A) < 1$); rank-deficient or singular input tables are outside scope.

---

## 5. Quickstart & Local 6-Gate Verification

```bash
# 1. Emit the standalone ARM64 NEON binary (Python stdlib only — zero dependencies)
python3 silicon/build_icio.py

# 2. Run on real OECD ICIO 2025 (year 2022, 16 economies x 16 sectors, N=256)
./dist/icio_arm64 data/oecd_icio_2022_16x16.bin /tmp/icio_256.out.bin

# 3. Run all 6 mandatory local verification gates (build, binary hygiene, Class-A parity,
#    SHA-256 manifest integrity, ruff lint, and zero-hosted-CI guard)
./scripts/verify.sh

# 4. Re-run full benchmarks & regenerate assets/icio_benchmark.png
.venv/bin/python scripts/benchmark.py
```

---

## 6. Primary Data Sources & Citations

- **OECD (2025).** *OECD Inter-Country Input-Output (ICIO) Tables, 2025 Edition* (benchmark year 2022) & *Trade in Value Added (TiVA) Database*. [https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html](https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html)
- **Leontief, W. (1936).** Quantitative Input and Output Relations in the Economic Systems of the United States. *Review of Economics and Statistics*, 18(3), 105–125.
- **Koopman, R., Wang, Z., & Wei, S.-J. (2014).** Tracing Value-Added and Double Counting in Gross Exports. *American Economic Review*, 104(2), 459–494.
- **Wang, Z., Wei, S.-J., & Zhu, K. (2013/2018).** Quantifying International Production Sharing at the Bilateral and Sector Levels. *NBER Working Paper 19677*.

MIT License — Md Deluair Hossen.
