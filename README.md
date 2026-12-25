![icio-silicon header](assets/header.jpg)

# `icio-silicon`

**Multi-Region Input-Output (OECD ICIO 2025) Leontief Inverse $(I - A)^{-1}$ & TiVA-Style Value-Added in Gross Exports (`DVA`, `FVA`, `DVX`) in Pure Raw ARM64 + 128-bit NEON Machine Code on Apple Silicon.**

- **Zero C compiler, zero assembler, zero linker, zero `libc`/`libm` calls:** `silicon/build_icio.py` emits a standalone, ad-hoc SHA-256 signed macOS ARM64 Mach-O executable (`dist/icio_arm64`, **16,631 bytes / 16.24 KiB**, **884 ARM64 instructions**, **101 NEON SIMD opcodes**, `nm -u` empty) using Python stdlib only and direct XNU kernel traps (`svc #0x80`). *(The Mach-O header declares `/usr/lib/dyld` and `/usr/lib/libSystem.B.dylib` as required by the macOS ARM64 loader, while making zero calls into any external library.)*
- **Real Primary-Source Global Data (Zero Mock Data):** Official **OECD Inter-Country Input-Output (ICIO) Tables, 2025 Edition (benchmark year 2022)** aggregated as exact MECE partitions of the entire $199.69T global gross output / $96.28T world GDP economy across four scales: $N = 64$ ($8 \times 8$), $N = 128$ ($16 \times 8$), $N = 256$ ($16 \times 16$, primary), and $N = 512$ ($32 \times 16$), with canonical FP64 array and binary SHA-256 receipts in [`data/manifest.json`](data/manifest.json).
- **Class A FP64 Numerical Parity (`< 1e-12`):** Exact Leontief inverse parity against `scipy.linalg.inv` (`3.77e-15` max error at $N = 256$), **bit-for-bit identical (`0.00e+00` max abs / `0.00e+00` max rel, 0 differing elements across all 12 output arrays)** against the fair matched 4-row × 4-wide `<arm_neon.h>` `clang -O3 -mcpu=native` NEON-C baseline, and machine-precision macroeconomic accounting identities at $N = 256$:
  - $\max_j |(v^\top B)_j - 1| = 2.9976021664879227 \times 10^{-15}$
  - Sector-level $\max_j |\text{DVA}_j + \text{FVA}_j - E_j| / E_{\text{world}} = 3.13 \times 10^{-17}$
  - Country-level $\max_c |\text{c\_DVA}_c + \text{c\_FVA}_c - \text{c\_E}_c| / E_{\text{world}} = 4.17 \times 10^{-17}$
  - Global $|\sum_j \text{FVA}_j - \sum_i \text{DVX}_i| / E_{\text{world}} = 0.00 \times 10^{0}$

---

## 1. Econometric & Accounting Formulation

Given an inter-country intermediate transaction matrix $Z \in \mathbb{R}^{N \times N}$ ($N = C \cdot S$ country-sectors), gross output $X \in \mathbb{R}^N_{>0}$, value added $\text{VA} = X - Z^\top \mathbf{1} \in \mathbb{R}^N$, gross exports $E = Z^{\text{exp}} + \text{FD}^{\text{exp}} \in \mathbb{R}^N$, and $K$ exogenous counterfactual final-demand shock vectors $\Delta Y^{(k)} \in \mathbb{R}^N$ calibrated strictly from cross-border final demand $\text{FD}^{\text{exp}}_i = \sum_{d \neq c(i)} \text{FD}_{i,d}$:

1. **Technical & Value-Added Coefficients (Leontief 1936):**
   $$A_{ij} = \frac{Z_{ij}}{X_j}, \qquad v_j = \frac{\text{VA}_j}{X_j} = 1 - \sum_{i=1}^N A_{ij}$$
2. **Global Leontief Inverse via Partial-Pivoting LU ($P(I - A) = LU$):**
   $$B = (I - A)^{-1}, \qquad L Y = P, \quad U B = Y$$
   Under column closure, $v^\top = \mathbf{1}^\top (I - A) \implies v^\top B = \mathbf{1}^\top$ holds identically for every country-sector column.
3. **OECD TiVA-Style Value-Added in Gross Exports Decomposition (`DVA`, `FVA`, `DVX`):**
   Let $T = \hat{V} B \hat{E}$ with entry $T_{ij} = v_i B_{ij} E_j$. For each country $c \in \{0,\dots,C-1\}$ occupying block $\mathcal{I}_c = [cS, (c+1)S)$:
   - **Domestic Value Added in Exports:** $\text{DVA}_j = \left(\sum_{i \in \mathcal{I}_{c(j)}} v_i B_{ij}\right) E_j$
   - **Foreign Value Added in Exports (Backward GVC Participation):** $\text{FVA}_j = \left(\sum_{i \notin \mathcal{I}_{c(j)}} v_i B_{ij}\right) E_j$
   - **Domestic Value Added Embodied in Foreign Gross Exports (Forward GVC Participation):** $\text{DVX}_i = v_i \sum_{j \notin \mathcal{I}_{c(i)}} B_{ij} E_j$ *(note: includes domestic value added returning home via partners' exports; full 9-term KWW separation of returned domestic VA `RDV` and pure double counting `PDC` is out of scope — see Section 4)*
   - **Accounting Identities:** $\text{DVA}_j + \text{FVA}_j = E_j$ for every sector $j$, and $\sum_{j=1}^N \text{FVA}_j = \sum_{i=1}^N \text{DVX}_i$ globally.
4. **Multi-Scenario Counterfactual Final-Demand Shocks (No Intermediate Double-Counting):**
   $$\Delta X^{(k)} = B \Delta Y^{(k)}, \qquad \Delta \text{VA}_c^{(k)} = \sum_{i \in \mathcal{I}_c} v_i \Delta X_i^{(k)}, \qquad \sum_{c=1}^C \Delta \text{VA}_c^{(k)} = \sum_{i=1}^N \Delta Y_i^{(k)}$$
   Because intermediate transactions are endogenous inside $(I - A)^{-1}$, all shocks $\Delta Y^{(k)}$ are calibrated strictly from cross-border final demand ($\text{FD}^{\text{exp}}$, `$8.90T` at $N=256$) rather than gross exports ($E$, `$22.32T`, of which `$13.42T` is intermediate).

---

## 2. Benchmark & Real OECD ICIO 2025 (Year 2022) Results

![icio-silicon benchmark and OECD ICIO 2025 TiVA-style GVC positioning](assets/icio_benchmark.png)

### Interleaved Compute-Only & End-to-End CLI Performance (`Apple M5 Max`, macOS 27.3.1, `Apple clang 21.0.0`, `NumPy 2.5.5 / Accelerate`)

All timings are medians from **interleaved, equal-repetition** runs (3 warmups + 15 reps for $N \le 256$, 9 reps for $N = 512$, rotating 4-engine order each iteration). All CLI engines execute the identical contract (`<input.bin> <output.out.bin>`), including output serialization; the NumPy CLI path never imports SciPy. Compute-only timings for `icio_arm64` and `icio_c` (strict IEEE-754 `clang -O3 -mcpu=native`, zero `-ffast-math`, upgraded to matched 4-row × 4-wide `<arm_neon.h>` NEON intrinsics and 2-pair dual-accumulator dot product) use in-binary `ISB + MRS CNTVCT_EL0` hardware ticks; NumPy compute-only runs warm in-process. Full `[min, p25, median, p75]` distributions — including the plain auto-vectorized C variant (`-DICIO_NO_NEON_INTRINSICS`) — are logged in [`benchmarks/results.json`](benchmarks/results.json).

| Dataset (OECD ICIO 2025, 2022) | $N$ ($C \times S$) | `icio_arm64` Compute | Fair NEON-C (`-O3 -mcpu=native`) | Fair-C / ARM64 | Plain `-O3` C (no intrinsics) | `NumPy/Acc` Compute | `icio_arm64` E2E CLI | Fair NEON-C E2E CLI | `NumPy/Acc` E2E CLI | ARM vs NumPy E2E |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oecd_icio_2022_8x8` | 64 (8×8) | 0.042 ms | **0.039 ms** | `0.92×` | 0.041 ms (`0.97×`) | 0.241 ms | 2.79 ms | **2.44 ms** | 39.89 ms | **14.3×** |
| `oecd_icio_2022_16x8` | 128 (16×8) | 0.269 ms | **0.261 ms** | `0.97×` | 0.285 ms (`1.06×`) | 0.387 ms | 3.33 ms | **3.05 ms** | 40.54 ms | **12.2×** |
| `oecd_icio_2022_16x16` *(primary)* | 256 (16×16) | 2.954 ms | **2.913 ms** | **`0.99×`** | 3.243 ms (`1.10×`) | **1.065 ms** | 6.16 ms | **5.87 ms** | 42.84 ms | **7.0×** |
| `oecd_icio_2022_32x16` | 512 (32×16) | 24.086 ms | **23.924 ms** | **`0.99×`** | 26.348 ms (`1.09×`) | **4.347 ms** | 27.63 ms | **27.39 ms** | 46.87 ms | **1.7×** |

> **Fair-C Parity Root-Cause Note (Why the ratio moved from `1.09×`–`1.10×` to `0.99×`):** The earlier `baselines/c/icio_c.c` was plain scalar C without `<arm_neon.h>` intrinsics (`PLAIN_C_ONLY`). Under `clang -O3 -mcpu=native`, Apple Clang 21's loop vectorizer lowered plain-C `row_axpy_neg_4` at VF=2, UF=1 (single `ldr q`/`str q` per row, reusing one vector register, plus 5 pointer-increment `add`s per 2 FP64 in backward substitution — 32–40 instructions per 4 columns vs. 20 in `icio_arm64`). Matching `icio_c.c` with explicit 4-row × 4-wide `<arm_neon.h>` intrinsics (strict IEEE-754, zero `-ffast-math`) causes Clang to emit the identical 5× `ldp q` + 8× `fmls.2d` + 4× `stp q` inner loops, closing the entire gap to dead-heat parity (`0.986×` at $N=256$, `0.993×` at $N=512$) with **0 differing bits (`max_abs = 0.00e+00`, `max_rel = 0.00e+00`)** across all 12 output arrays.

### Class A FP64 Parity & Exact Accounting Identity Audit (17-Digit Receipts)

Against Fair NEON-C (`clang -O3 -mcpu=native`, strict IEEE-754), all 12 output arrays (`B`, `v`, `vB`, `DVA`, `FVA`, `DVX`, `c_E`, `c_DVA`, `c_FVA`, `c_DVX`, `dX`, `dVA`) are **0-ULP bit-for-bit identical (`0` differing entries, `max_abs = 0.00e+00`, `max_rel = 0.00e+00` across all four scales)**. Against `scipy.linalg.inv` and `numpy.linalg.solve`, `B` matches within `4.4e-16`–`5.8e-15` absolute and all TiVA/shock arrays match within `5.0e-16`–`2.3e-15` relative (standard 1–2 ULP BLAS/LAPACK reduction-order differences).

| Dataset | Parity Class | $\max \|B_{\text{ARM}} - B_{\text{SciPy}}\|$ | $\max \|B_{\text{ARM}} - B_{\text{NumPy}}\|$ | All-12-Array Diffs vs C | $\max \|(v^\top B)_j - 1\|$ | Sector $\max_j \|\text{DVA}_j+\text{FVA}_j-E_j\|/E$ | Country $\max_c \|\text{c\_DVA}_c+\text{c\_FVA}_c-\text{c\_E}_c\|/E$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `8x8` ($N=64$) | **Class A** | `1.1102230246251565e-15` | `6.661338147750939e-16` | `0` (`0.00e+00`) | `1.3322676295501878e-15` | `3.83e-17` | `5.10e-17` |
| `16x8` ($N=128$) | **Class A** | `2.8865798640254070e-15` | `6.661338147750939e-16` | `0` (`0.00e+00`) | `1.9984014443252818e-15` | `3.13e-17` | `4.17e-17` |
| `16x16` ($N=256$) | **Class A** | `3.7747582837255320e-15` | `4.440892098500626e-16` | `0` (`0.00e+00`) | `2.9976021664879227e-15` | `3.13e-17` | `4.17e-17` |
| `32x16` ($N=512$) | **Class A** | `5.7731597280508140e-15` | `6.661338147750939e-16` | `0` (`0.00e+00`) | `4.1078251911130790e-15` | `4.09e-17` | `1.09e-16` |

### Real OECD ICIO 2025 (Year 2022, $N=256$) TiVA-Style GVC Output from `dist/icio_arm64` (All 16 Regions)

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
| **CAN** (Canada) | 679.2 | 79.19% | 20.81% | 13.38% | 34.18% |
| **ITA** (Italy) | 706.7 | 72.27% | 27.73% | 13.15% | 40.88% |
| **NLD** (Netherlands) | 550.0 | 68.12% | 31.88% | 14.75% | 46.63% |
| **TWN** (Chinese Taipei) | 499.8 | 68.30% | 31.70% | 19.47% | 51.17% |
| **VNM** (Viet Nam) | 377.6 | 51.25% | 48.75% | 9.39% | 58.14% |
| **BGD** (Bangladesh) | 49.2 | 89.00% | 11.00% | 5.65% | 16.65% |
| **ROW** (Rest of World) | 6,972.7 | 89.11% | 10.89% | 22.09% | 32.99% |

**Multi-Scenario Exogenous Final-Demand Shocks ($K = 4$, $N=256$, calibrated strictly from cross-border final demand $\text{FD}^{\text{exp}}$):**

These are static, fixed-price Leontief final-demand injections ($\Delta X = B \Delta Y$), not general-equilibrium structural trade reallocations.

| Counterfactual Final-Demand Scenario (Exact Scope & Weights) | Global $\Delta Y$ ($B) | Global $\Delta X$ ($B) | Global $\Delta \text{VA}$ ($B) | USA $\Delta \text{VA}$ ($B) | CHN $\Delta \text{VA}$ ($B) | DEU $\Delta \text{VA}$ ($B) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **+10% Global Cross-Border Final Demand** (all 16 regions × 16 sectors, `0.10 * FD_exp`) | +890.20 | +2,148.24 | +890.20 | +120.76 | +163.60 | +65.60 |
| **25% CHN `ELC` (ISIC 26–27) Final-Export Reallocation** to `USA/MEX/VNM/TWN/IND/KOR` (baseline `FD_exp`-weighted; zero net $\Delta Y$) | 0.00 | -100.32 | 0.00 | +22.82 | -88.78 | -0.02 |
| **+15% `DEU/FRA/ITA/NLD` Machinery, Electronics & Utilities/Construction** (`MCH[28]+ELC[26,27]+UTL[35,36T39,41T43]`, includes construction `41T43`) | +50.67 | +125.48 | +50.67 | +1.23 | +2.17 | +20.89 |
| **+20% `BGD/VNM/IND` Textiles, Apparel & Leather** (`TEX[13T15]` `FD_exp`) | +20.86 | +60.13 | +20.86 | +0.39 | +2.49 | +0.11 |

---

## 3. Raw ARM64 + NEON Machine-Code Disassembly (`otool -tvj dist/icio_arm64`)

The $O(N^3)$ bottlenecks (LU elimination, forward substitution $LY=P$, and backward substitution $UB=Y$) share a single 4-row register-blocked 128-bit NEON kernel (`_row_axpy_neg_4`) that loads the pivot row once from L1 into `q4, q5` and executes 8 independent `fmls.2d` instructions per iteration across four destination rows simultaneously:

| Virtual Address | Raw Hex Word | ARM64 / NEON Disassembly | Role |
| :--- | :--- | :--- | :--- |
| `0x100001a18` | `acc11424` | `ldp q4, q5, [x1], #0x20` | Load 4 FP64 pivot elements once (post-inc +32 B) |
| `0x100001a1c` | `ad404410` | `ldp q16, q17, [x0]` | Load 4 FP64 elements from destination row $i$ |
| `0x100001a20` | `ad404c92` | `ldp q18, q19, [x4]` | Load 4 FP64 elements from destination row $i+1$ |
| `0x100001a24` | `ad4054b4` | `ldp q20, q21, [x5]` | Load 4 FP64 elements from destination row $i+2$ |
| `0x100001a28` | `ad405cd6` | `ldp q22, q23, [x6]` | Load 4 FP64 elements from destination row $i+3$ |
| `0x100001a2c` | `4ee0cc90` | `fmls.2d v16, v4, v0` | Row $i$: $d_{0:1} \leftarrow d_{0:1} - s_0 \cdot p_{0:1}$ |
| `0x100001a30` | `4ee0ccb1` | `fmls.2d v17, v5, v0` | Row $i$: $d_{2:3} \leftarrow d_{2:3} - s_0 \cdot p_{2:3}$ |
| `0x100001a34` | `4ee1cc92` | `fmls.2d v18, v4, v1` | Row $i+1$: $d_{0:1} \leftarrow d_{0:1} - s_1 \cdot p_{0:1}$ |
| `0x100001a38` | `4ee1ccb3` | `fmls.2d v19, v5, v1` | Row $i+1$: $d_{2:3} \leftarrow d_{2:3} - s_1 \cdot p_{2:3}$ |
| `0x100001a3c` | `4ee2cc94` | `fmls.2d v20, v4, v2` | Row $i+2$: $d_{0:1} \leftarrow d_{0:1} - s_2 \cdot p_{0:1}$ |
| `0x100001a40` | `4ee2ccb5` | `fmls.2d v21, v5, v2` | Row $i+2$: $d_{2:3} \leftarrow d_{2:3} - s_2 \cdot p_{2:3}$ |
| `0x100001a44` | `4ee3cc96` | `fmls.2d v22, v4, v3` | Row $i+3$: $d_{0:1} \leftarrow d_{0:1} - s_3 \cdot p_{0:1}$ |
| `0x100001a48` | `4ee3cc97` | `fmls.2d v23, v5, v3` | Row $i+3$: $d_{2:3} \leftarrow d_{2:3} - s_3 \cdot p_{2:3}$ |
| `0x100001a4c` | `ac814410` | `stp q16, q17, [x0], #0x20` | Store 4 updated FP64 elements back to row $i$ |
| `0x100001c18` | `4e64cc40` | `fmla.2d v0, v2, v4` | `_dot_neon` dual-accumulator FP64 dot product (`DVX`, `dX`, `dVA`) |
| `0x100001c48` | `7e70d800` | `faddp.2d d0, v0` | Horizontal 2-lane FP64 reduction into scalar `d0` |

**Binary Footprint & Hygiene:**
- Total signed Mach-O size: **16,631 bytes** (**16.24 KiB**; text code = 3,536 bytes / **884 instructions**; rodata = 16 bytes)
- NEON opcodes: **101** (47 `.2d`/`.16b` vector ALU + 54 128-bit `q` load/store)
- External symbols (`nm -u`): **0** (`no symbols`; exits 0 with empty stdout)
- Dynamic loader metadata: `LC_LOAD_DYLINKER` (`/usr/lib/dyld`) + `LC_LOAD_DYLIB` (`/usr/lib/libSystem.B.dylib`), required by macOS ARM64 `execve`, with zero library calls
- Memory allocation safety: XNU `SYS_mmap` checks the carry flag (`b.cc`) and exits cleanly with code `6` on allocation failure
- Code signature (`codesign -vvv`): **valid on disk** (inline SHA-256 `LC_CODE_SIGNATURE`)

---

## 4. Scope, Limitations & Where We Lose

We report trade-offs transparently rather than cherry-picking favorable sizes:

1. **Where Apple Accelerate BLAS/LAPACK Dominates (`N >= 256` Compute-Only):** `numpy.linalg.solve` links against Apple's Accelerate BLAS/LAPACK (`np.show_config()` reports `blas: accelerate`, `lapack: accelerate`), which uses cache-blocked Level-3 BLAS (`dgetrf`/`dgetrs`). At $N = 256$, Accelerate compute is **2.8× faster** (`1.065 ms` vs `2.954 ms`); at $N = 512$, Accelerate is **5.5× faster** (`4.347 ms` vs `24.086 ms`). On full unaggregated OECD ICIO tables ($N = 4,250$, a `144.5 MB` / `137.8 MiB` dense FP64 matrix), single-threaded Level-2 NEON LU is uncompetitive against Level-3 BLAS and should not be used there. *(We verify Accelerate linkage via `np.show_config()`, without claiming unverified hardware micro-architecture dispatch such as SME2 or unmeasured $N=4,250$ runtimes.)*
2. **Fair Matched NEON-C (`clang -O3 -mcpu=native` + `<arm_neon.h>`) Matches or Slightly Beats Hand-Written ASM at Every Scale:** Once `baselines/c/icio_c.c` uses matched 4-row × 4-wide `<arm_neon.h>` NEON intrinsics (strict IEEE-754, zero `-ffast-math`), Fair NEON-C achieves `0.92×` at $N = 64$ (`0.039 ms` vs `0.042 ms`), `0.97×` at $N = 128$ (`0.261 ms` vs `0.269 ms`), `0.99×` at $N = 256$ (`2.913 ms` vs `2.954 ms`), and `0.99×` at $N = 512$ (`23.924 ms` vs `24.086 ms`), and edges `icio_arm64` on E2E CLI (`2.44–27.39 ms` vs `2.79–27.63 ms`), with bit-identical (`0.00e+00`) FP64 results across all 12 output arrays. The previous `1.09×`–`1.10×` gap came solely from Clang auto-vectorizing plain scalar C `row_axpy_neg_4` at VF=2, UF=1 instead of 4-wide `ldp q`/`stp q`.
3. **Where `icio_arm64` Wins:**
   - **Zero-startup CLI latency (`N <= 512`):** Completes end-to-end (process spawn + mmap + solve + TiVA + 4 counterfactuals + output write) in **2.79–27.63 ms**, outperforming fresh Python+NumPy CLI invocations (`39.89–46.87 ms`, zero SciPy import) by **1.7×–14.3×**, and beats NumPy/Accelerate on **compute-only** at $N = 64$ (**5.70×**) and $N = 128$ (**1.44×**).
   - **Cryptographic auditability & zero compiler/library calls:** 884 inspectable ARM64 instructions inside a **16.24 KiB** signed Mach-O emitted directly from Python stdlib.
4. **TiVA-Style Scope vs. Full 9-Term KWW Decomposition:** This solver implements TiVA-style `DVA`, `FVA` (backward GVC), and `DVX` (domestic VA embodied in foreign countries' gross exports). It does **not** implement the full 9-term Koopman–Wang–Wei (2014) decomposition separating returned domestic value added (`RDV`) and pure double counting (`PDC`) via local vs. global Leontief inverses. Under column closure ($\text{VA} = X - Z^\top \mathbf{1}$, absorbing OECD's statistical discrepancy of at most `1.37e-5` relative), $v^\top B = \mathbf{1}^\top$ holds by construction; numerical results are verified algebraically against `scipy.linalg.inv` and `numpy.linalg.solve` (not directly benchmarked against OECD's unaggregated 85-economy published TiVA series).
5. **Aggregation Bias & OECD ICIO 2025 Provenance:** Aggregating economies into `ROW` reclassifies intra-ROW trade as domestic, so measured world gross exports rise with disaggregation: `$18.26T` (`FD_exp = $7.37T`) at $C=8$, `$22.32T` (`FD_exp = $8.90T`) at $C=16$, and `$25.63T` (`FD_exp = $10.17T`) at $C=32$. In OECD ICIO 2025 extended tables (85 entities), production rows for China and Mexico reside solely on split entities (`CN1`/`CN2`, `MX1`/`MX2`) while final-demand destination columns reside solely on aggregate `CHN`/`MEX`; `scripts/prepare_oecd_icio_data.py` asserts exact zero-overlap (`0.00` max abs) before merging so zero double-counting occurs. Anyone can reproduce all four `.bin` files directly from official OECD archives (`ICIO2025econZ.zip`, `ICIO2025econOTHER.zip`; OECD Terms & Conditions) via `scripts/prepare_oecd_icio_data.py --rdata-dir <dir>` (which validates exact axis labels against `ICIO_2025_COUNTRIES` × `ICIO_2025_INDUSTRIES`).
6. **Platform & Numerical Scope:** Targets Apple Silicon macOS (`arm64-apple-darwin`) via raw XNU syscalls. Assumes non-singular $(I - A)$ matrices; rank-deficient or singular input tables are outside scope.

---

## 5. Quickstart & Local 6-Gate Verification

```bash
# 1. Emit the standalone ARM64 NEON binary (Python stdlib only — zero dependencies)
python3 silicon/build_icio.py

# 2. Run on real OECD ICIO 2025 (year 2022, 16 economies x 16 sectors, N=256)
./dist/icio_arm64 data/oecd_icio_2022_16x16.bin /tmp/icio_256.out.bin

# 3. Run all 6 mandatory local verification gates (build, binary hygiene, Class-A parity
#    + LU pivoting test, SHA-256 manifest integrity, ruff lint, and zero-hosted-CI guard)
./scripts/verify.sh

# 4. Re-run interleaved benchmarks & regenerate assets/icio_benchmark.png
.venv/bin/python scripts/benchmark.py

# 5. (Optional) Reproduce binary datasets directly from official OECD ICIO 2025 .RData files
.venv/bin/python scripts/prepare_oecd_icio_data.py --rdata-dir /path/to/oecd_icio_2025_rdata
```

---

## 6. Primary Data Sources & Citations

- **OECD (2025).** *OECD Inter-Country Input-Output (ICIO) Tables, 2025 Edition* (benchmark year 2022) & *Trade in Value Added (TiVA) Database*. [https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html](https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html) (Archives: `ICIO2025econZ.zip`, `ICIO2025econOTHER.zip` under `https://webfs-sti.oecd.org/files/STI-PIE/ICIO/2025/`; OECD Terms and Conditions).
- **Leontief, W. (1936).** Quantitative Input and Output Relations in the Economic Systems of the United States. *Review of Economics and Statistics*, 18(3), 105–125.
- **Koopman, R., Wang, Z., & Wei, S.-J. (2014).** Tracing Value-Added and Double Counting in Gross Exports. *American Economic Review*, 104(2), 459–494.
- **Wang, Z., Wei, S.-J., & Zhu, K. (2013/2018).** Quantifying International Production Sharing at the Bilateral and Sector Levels. *NBER Working Paper 19677*.

MIT License — Md Deluair Hossen.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (`icio-silicon`, Live Apple M5 Max Fair-C Re-Audit):** **Use Rust / C with explicit `<arm_neon.h>` NEON intrinsics — or Apple Accelerate BLAS-3 for $N \ge 256$ (`0.986×` vs. Fair `-O3 -mcpu=native` NEON-C, exact dead-heat tie).** Hand-written ARM64+NEON matches Fair NEON-C within `1.4%` (`2.954 ms` vs `2.913 ms`, 0 bit diffs across all 12 arrays) and beats Python CLI E2E by `7.0×`, while Apple Accelerate BLAS-3 beats single-core NEON by `2.8×` at $N = 256$ and `5.5×` at $N = 512$.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Fair `-O3 -mcpu=native` NEON-C (`<arm_neon.h>`) | Plain `-O3 -mcpu=native` C (no intrinsics) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`OECD ICIO 2025 16×16 (N=256) Leontief & TiVA DVA/FVA/DVX`) | **`2.954 ms`** (`1.00×`) | **`2.913 ms`** (**`0.986×`**, `0` bit diffs) | `3.243 ms` (`1.10×`, LLVM VF=2/UF=1) | **`1.065 ms`** Accelerate BLAS-3 (`0.36×` compute; `7.0×` faster E2E CLI) |
| **Binary Footprint & Imports** | **`16,631 B`**, `101` NEON/Q ops, **`0` libc/libm imports** | `33,896 B` (`33.1 KiB`, `clang`/LLVM; same backend as `rustc`) | `33,904 B` (`33.1 KiB`, `clang`/LLVM) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.
