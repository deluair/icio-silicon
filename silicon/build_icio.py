"""Pure Raw ARM64 + 128-bit NEON FP64 Machine-Code Emitter for `icio_arm64`.

Zero C compiler, zero assembler, zero linker, zero libc/libm: emits a standalone,
ad-hoc SHA-256 signed Apple Silicon Mach-O executable directly from Python stdlib.

Implements:
  1. Technical coefficients M = I - A and value-added coefficients v = VA / X
  2. Partial-pivoting LU factorization P * M = L * U (4-wide NEON fmls.2d inner loops)
  3. Row-major forward (L Y = P) and backward (U B = Y) solves -> B = (I - A)^{-1}
  4. OECD TiVA-style Value-Added in Gross Exports decomposition:
       vB = v^T B (identity check), DVA, FVA (backward GVC),
       DVX (domestic VA embodied in foreign gross exports; forward GVC),
       country totals (c_E, c_DVA, c_FVA, c_DVX)
  5. Multi-scenario counterfactual final-demand shock batching:
       dX^{(k)} = B * dY^{(k)}, dVA^{(k)}_c = sum_{i in c} v_i * dX^{(k)}_i
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.arm64 import SP, Arm64Asm  # noqa: E402
from silicon.icio_io import HEADER_BYTES, INPUT_MAGIC, OUTPUT_MAGIC  # noqa: E402
from silicon.macho import emit_macho_arm64  # noqa: E402
from silicon.runtime_helpers import (  # noqa: E402
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_write_file_subroutine,
)

# Stack-frame layout in _start (288 bytes, 16-byte aligned; ZERO `mov x*, sp`!)
ST_IN_PATH = 0
ST_OUT_PATH = 8
ST_IN_BASE = 16
ST_N = 24
ST_C = 32
ST_S = 40
ST_K = 48
ST_Z_PTR = 56
ST_X_PTR = 64
ST_VA_PTR = 72
ST_E_PTR = 80
ST_DY_PTR = 88
ST_WS_BASE = 96
ST_M_PTR = 104
ST_INVX_PTR = 112
ST_DVAS_PTR = 120
ST_FVAS_PTR = 128
ST_PIV_PTR = 136
ST_OUT_BASE = 144
ST_OUT_BYTES = 152
ST_B_PTR = 160
ST_V_PTR = 168
ST_VB_PTR = 176
ST_DVA_PTR = 184
ST_FVA_PTR = 192
ST_DVX_PTR = 200
ST_CE_PTR = 208
ST_CDVA_PTR = 216
ST_CFVA_PTR = 224
ST_CDVX_PTR = 232
ST_DX_PTR = 240
ST_DVA_SHK_PTR = 248
ST_T0_TICKS = 256
ST_CNTFRQ = 264
ST_ROW_STRIDE = 272
FRAME_SIZE = 288


def _emit_isb(asm: Arm64Asm) -> None:
    asm.emit(0xD5033FDF)  # ISB SY


def _emit_mrs_cntfrq(asm: Arm64Asm, rd: int) -> None:
    asm.emit(0xD53BE000 | (rd & 0x1F))  # MRS Xd, CNTFRQ_EL0


def _emit_mrs_cntvct(asm: Arm64Asm, rd: int) -> None:
    asm.emit(0xD53BE040 | (rd & 0x1F))  # MRS Xd, CNTVCT_EL0


def _emit_row_axpy_subroutine(asm: Arm64Asm, fn_label: str, subtract: bool) -> None:
    """Leaf NEON FP64 subroutine: dst[0..n-1] (-/+=) scale * src[0..n-1].

    Inputs: x0 = dst, x1 = src, x2 = count, d0 = scale.
    Clobbers: x0-x3, v0-v5. Preserves all callee-saved registers & SP.
    Uses 4-wide unrolled 128-bit NEON (`ldp_q` + 2x `fmls.2d`/`fmla.2d` + `stp_q`),
    2-wide NEON tail, and 1-wide scalar tail.
    """
    asm.label(fn_label)
    asm.cbz(2, f"{fn_label}_done")
    asm.dup_2d_elem0(0, 0)  # v0.2d = {scale, scale}

    # 4-wide unrolled loop (2 x 128-bit NEON vectors = 4 FP64 elements / iter)
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", f"{fn_label}_loop2_chk")
    asm.label(f"{fn_label}_loop4")
    asm.ldp_q(1, 2, 0, 0)  # q1, q2 = dst[0..3]
    asm.ldp_q_post(3, 4, 1, 32)  # q3, q4 = src[0..3], src += 32
    if subtract:
        asm.fmls_2d(1, 3, 0)
        asm.fmls_2d(2, 4, 0)
    else:
        asm.fmla_2d(1, 3, 0)
        asm.fmla_2d(2, 4, 0)
    asm.stp_q_post(1, 2, 0, 32)  # dst[0..3] = q1, q2; dst += 32
    asm.sub_imm(2, 2, 4)
    asm.cmp_imm(2, 4)
    asm.b_cond("hs", f"{fn_label}_loop4")

    # 2-wide NEON tail
    asm.label(f"{fn_label}_loop2_chk")
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", f"{fn_label}_tail1_chk")
    asm.ldr_q(1, 0, 0)
    asm.ldr_q_post(3, 1, 16)
    if subtract:
        asm.fmls_2d(1, 3, 0)
    else:
        asm.fmla_2d(1, 3, 0)
    asm.str_q_post(1, 0, 16)
    asm.sub_imm(2, 2, 2)

    # 1-wide scalar tail
    asm.label(f"{fn_label}_tail1_chk")
    asm.cbz(2, f"{fn_label}_done")
    asm.ldr_d(1, 0, 0)
    asm.ldr_d(3, 1, 0)
    if subtract:
        asm.fmsub_d(1, 3, 0, 1)  # d1 = d1 - d3 * d0
    else:
        asm.fmadd_d(1, 3, 0, 1)  # d1 = d1 + d3 * d0
    asm.str_d(1, 0, 0)

    asm.label(f"{fn_label}_done")
    asm.ret()


def _emit_row_axpy_neg_4_subroutine(asm: Arm64Asm, fn_label: str = "_row_axpy_neg_4") -> None:
    """4-row register-blocked NEON FP64 rank-1 update:
    for r in 0..3: dst_r[0..n-1] -= scale_r * src[0..n-1].

    Loads `src` ONCE from L1 and runs 8 independent `fmls.2d` instructions across 4 rows
    to saturate Apple Silicon's wide NEON FP64 FMA pipes.
    Inputs: x0 = dst0, x1 = src, x2 = count, x3 = row_stride_bytes, d0..d3 = scales.
    Clobbers: x0-x6, v0-v5, v16-v23. Preserves x19-x28 and d8-d15.
    """
    asm.label(fn_label)
    asm.cbz(2, f"{fn_label}_done")
    asm.add(4, 0, 3)  # dst1 = dst0 + stride
    asm.add(5, 4, 3)  # dst2 = dst1 + stride
    asm.add(6, 5, 3)  # dst3 = dst2 + stride
    asm.dup_2d_elem0(0, 0)
    asm.dup_2d_elem0(1, 1)
    asm.dup_2d_elem0(2, 2)
    asm.dup_2d_elem0(3, 3)

    # 4-wide x 4-row (16 FP64 / iter, 8 independent fmls.2d)
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", f"{fn_label}_chk2")
    asm.label(f"{fn_label}_loop4")
    asm.ldp_q_post(4, 5, 1, 32)
    asm.ldp_q(16, 17, 0, 0)
    asm.ldp_q(18, 19, 4, 0)
    asm.ldp_q(20, 21, 5, 0)
    asm.ldp_q(22, 23, 6, 0)
    asm.fmls_2d(16, 4, 0)
    asm.fmls_2d(17, 5, 0)
    asm.fmls_2d(18, 4, 1)
    asm.fmls_2d(19, 5, 1)
    asm.fmls_2d(20, 4, 2)
    asm.fmls_2d(21, 5, 2)
    asm.fmls_2d(22, 4, 3)
    asm.fmls_2d(23, 5, 3)
    asm.stp_q_post(16, 17, 0, 32)
    asm.stp_q_post(18, 19, 4, 32)
    asm.stp_q_post(20, 21, 5, 32)
    asm.stp_q_post(22, 23, 6, 32)
    asm.sub_imm(2, 2, 4)
    asm.cmp_imm(2, 4)
    asm.b_cond("hs", f"{fn_label}_loop4")

    # 2-wide x 4-row tail
    asm.label(f"{fn_label}_chk2")
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", f"{fn_label}_chk1")
    asm.ldr_q_post(4, 1, 16)
    asm.ldr_q(16, 0, 0)
    asm.ldr_q(18, 4, 0)
    asm.ldr_q(20, 5, 0)
    asm.ldr_q(22, 6, 0)
    asm.fmls_2d(16, 4, 0)
    asm.fmls_2d(18, 4, 1)
    asm.fmls_2d(20, 4, 2)
    asm.fmls_2d(22, 4, 3)
    asm.str_q_post(16, 0, 16)
    asm.str_q_post(18, 4, 16)
    asm.str_q_post(20, 5, 16)
    asm.str_q_post(22, 6, 16)
    asm.sub_imm(2, 2, 2)

    # 1-wide scalar x 4-row tail
    asm.label(f"{fn_label}_chk1")
    asm.cbz(2, f"{fn_label}_done")
    asm.ldr_d(4, 1, 0)
    asm.ldr_d(16, 0, 0)
    asm.ldr_d(18, 4, 0)
    asm.ldr_d(20, 5, 0)
    asm.ldr_d(22, 6, 0)
    asm.fmsub_d(16, 4, 0, 16)
    asm.fmsub_d(18, 4, 1, 18)
    asm.fmsub_d(20, 4, 2, 20)
    asm.fmsub_d(22, 4, 3, 22)
    asm.str_d(16, 0, 0)
    asm.str_d(18, 4, 0)
    asm.str_d(20, 5, 0)
    asm.str_d(22, 6, 0)

    asm.label(f"{fn_label}_done")
    asm.ret()


def _emit_row_scale_subroutine(asm: Arm64Asm, fn_label: str = "_row_scale") -> None:
    """Leaf NEON FP64 subroutine: dst[0..n-1] *= scale.

    Inputs: x0 = dst, x1 = count, d0 = scale. Clobbers: x0-x1, v0-v2.
    """
    asm.label(fn_label)
    asm.cbz(1, f"{fn_label}_done")
    asm.dup_2d_elem0(0, 0)

    asm.cmp_imm(1, 4)
    asm.b_cond("lo", f"{fn_label}_chk2")
    asm.label(f"{fn_label}_loop4")
    asm.ldp_q(1, 2, 0, 0)
    asm.fmul_2d(1, 1, 0)
    asm.fmul_2d(2, 2, 0)
    asm.stp_q_post(1, 2, 0, 32)
    asm.sub_imm(1, 1, 4)
    asm.cmp_imm(1, 4)
    asm.b_cond("hs", f"{fn_label}_loop4")

    asm.label(f"{fn_label}_chk2")
    asm.cmp_imm(1, 2)
    asm.b_cond("lo", f"{fn_label}_chk1")
    asm.ldr_q(1, 0, 0)
    asm.fmul_2d(1, 1, 0)
    asm.str_q_post(1, 0, 16)
    asm.sub_imm(1, 1, 2)

    asm.label(f"{fn_label}_chk1")
    asm.cbz(1, f"{fn_label}_done")
    asm.ldr_d(1, 0, 0)
    asm.fmul_d(1, 1, 0)
    asm.str_d(1, 0, 0)

    asm.label(f"{fn_label}_done")
    asm.ret()


def _emit_row_swap_subroutine(asm: Arm64Asm, fn_label: str = "_row_swap") -> None:
    """Leaf NEON 128-bit subroutine: swap a[0..n-1] and b[0..n-1] (FP64).

    Inputs: x0 = a, x1 = b, x2 = count. Clobbers: x0-x2, v0-v3.
    """
    asm.label(fn_label)
    asm.cbz(2, f"{fn_label}_done")
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", f"{fn_label}_chk2")
    asm.label(f"{fn_label}_loop4")
    asm.ldp_q(0, 1, 0, 0)
    asm.ldp_q(2, 3, 1, 0)
    asm.stp_q_post(2, 3, 0, 32)
    asm.stp_q_post(0, 1, 1, 32)
    asm.sub_imm(2, 2, 4)
    asm.cmp_imm(2, 4)
    asm.b_cond("hs", f"{fn_label}_loop4")

    asm.label(f"{fn_label}_chk2")
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", f"{fn_label}_chk1")
    asm.ldr_q(0, 0, 0)
    asm.ldr_q(2, 1, 0)
    asm.str_q_post(2, 0, 16)
    asm.str_q_post(0, 1, 16)
    asm.sub_imm(2, 2, 2)

    asm.label(f"{fn_label}_chk1")
    asm.cbz(2, f"{fn_label}_done")
    asm.ldr_d(0, 0, 0)
    asm.ldr_d(2, 1, 0)
    asm.str_d(2, 0, 0)
    asm.str_d(0, 1, 0)

    asm.label(f"{fn_label}_done")
    asm.ret()


def _emit_dot_neon_subroutine(asm: Arm64Asm, fn_label: str = "_dot_neon") -> None:
    """Leaf NEON FP64 dot product: returns sum_{j=0}^{n-1} a[j] * b[j] in d0.

    Inputs: x0 = a, x1 = b, x2 = count. Output: d0.
    Clobbers: x0-x2, v0-v5.
    """
    asm.label(fn_label)
    asm.eor_v16b(0, 0, 0)  # acc0 = {0.0, 0.0}
    asm.eor_v16b(1, 1, 1)  # acc1 = {0.0, 0.0}
    asm.cbz(2, f"{fn_label}_done")

    asm.cmp_imm(2, 4)
    asm.b_cond("lo", f"{fn_label}_chk2")
    asm.label(f"{fn_label}_loop4")
    asm.ldp_q_post(2, 3, 0, 32)
    asm.ldp_q_post(4, 5, 1, 32)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.sub_imm(2, 2, 4)
    asm.cmp_imm(2, 4)
    asm.b_cond("hs", f"{fn_label}_loop4")

    asm.fadd_2d(0, 0, 1)

    asm.label(f"{fn_label}_chk2")
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", f"{fn_label}_reduce")
    asm.ldr_q_post(2, 0, 16)
    asm.ldr_q_post(4, 1, 16)
    asm.fmla_2d(0, 2, 4)
    asm.sub_imm(2, 2, 2)

    asm.label(f"{fn_label}_reduce")
    asm.faddp_d(0, 0)  # d0 = acc0[0] + acc0[1]

    asm.cbz(2, f"{fn_label}_done")
    asm.ldr_d(2, 0, 0)
    asm.ldr_d(4, 1, 0)
    asm.fmadd_d(0, 2, 4, 0)

    asm.label(f"{fn_label}_done")
    asm.ret()


def build_icio_binary(out_path: pathlib.Path | None = None) -> dict:
    """Assemble and emit the standalone signed ARM64 Mach-O executable `dist/icio_arm64`."""
    if out_path is None:
        out_path = ROOT / "dist" / "icio_arm64"

    asm = Arm64Asm()
    asm.add_f64_const("_const_one", 1.0)
    asm.add_f64_const("_const_neg_one", -1.0)

    # =========================================================================
    # ENTRY POINT: _start(x0=argc, x1=argv)
    # =========================================================================
    asm.label("_start")
    asm.sub_imm(SP, SP, FRAME_SIZE)

    # Check argc == 3
    asm.cmp_imm(0, 3)
    asm.b_cond("eq", "_argc_ok")
    emit_exit(asm, 1)
    asm.label("_argc_ok")

    # Save argv[1] (input) and argv[2] (output)
    asm.ldr(2, 1, 8)
    asm.ldr(3, 1, 16)
    asm.str(2, SP, ST_IN_PATH)
    asm.str(3, SP, ST_OUT_PATH)

    # Open & mmap input file RO (min_size = 64 bytes)
    asm.mov(0, 2)
    asm.movz(1, HEADER_BYTES)
    asm.bl("_open_mmap_ro")  # x0 = in_base, x1 = file_size
    asm.str(0, SP, ST_IN_BASE)
    asm.mov(19, 0)  # x19 = in_base
    asm.mov(20, 1)  # x20 = file_size

    # Validate INPUT_MAGIC
    asm.ldr(2, 19, 0)
    asm.mov_imm64(3, INPUT_MAGIC)
    asm.cmp(2, 3)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 3)
    asm.label("_magic_ok")

    # Load N, C, S, K from header
    asm.ldr(21, 19, 8)   # x21 = N
    asm.ldr(22, 19, 16)  # x22 = C
    asm.ldr(23, 19, 24)  # x23 = S
    asm.ldr(24, 19, 32)  # x24 = K

    # Validate N > 0 and C * S == N
    asm.cbnz(21, "_n_nonzero")
    emit_exit(asm, 3)
    asm.label("_n_nonzero")
    asm.mul(4, 22, 23)
    asm.cmp(4, 21)
    asm.b_cond("eq", "_cs_ok")
    emit_exit(asm, 3)
    asm.label("_cs_ok")

    # Validate file_size >= 64 + (N*N + 3*N + K*N) * 8
    asm.mul(4, 21, 21)  # N*N
    asm.add(5, 21, 21)  # 2*N
    asm.add(5, 5, 21)   # 3*N
    asm.add(4, 4, 5)
    asm.madd(4, 24, 21, 4)  # N*N + 3*N + K*N
    asm.lsl_imm(4, 4, 3)
    asm.add_imm(4, 4, HEADER_BYTES)
    asm.cmp(20, 4)
    asm.b_cond("hs", "_in_size_ok")
    emit_exit(asm, 3)
    asm.label("_in_size_ok")

    asm.str(21, SP, ST_N)
    asm.str(22, SP, ST_C)
    asm.str(23, SP, ST_S)
    asm.str(24, SP, ST_K)
    asm.lsl_imm(4, 21, 3)  # row_stride = N * 8
    asm.str(4, SP, ST_ROW_STRIDE)

    # Compute input array pointers (Z, X, VA, E, dY)
    asm.add_imm(5, 19, HEADER_BYTES)  # Z_ptr
    asm.str(5, SP, ST_Z_PTR)
    asm.mul(6, 21, 21)
    asm.lsl_imm(6, 6, 3)  # N*N*8
    asm.add(5, 5, 6)      # X_ptr
    asm.str(5, SP, ST_X_PTR)
    asm.add(5, 5, 4)      # VA_ptr (+ N*8)
    asm.str(5, SP, ST_VA_PTR)
    asm.add(5, 5, 4)      # E_ptr (+ N*8)
    asm.str(5, SP, ST_E_PTR)
    asm.add(5, 5, 4)      # dY_ptr (+ N*8)
    asm.str(5, SP, ST_DY_PTR)

    # Allocate anonymous RW workspace via SYS_mmap:
    # M[N*N], invX[N], dva_share[N], fva_share[N], piv[N] (all 8-byte elements, zero-initialized)
    asm.mul(6, 21, 21)
    asm.lsl_imm(7, 21, 2)  # 4*N
    asm.add(6, 6, 7)
    asm.lsl_imm(6, 6, 3)   # bytes = (N*N + 4*N) * 8
    emit_mmap_anon(asm, 6, 25, err_code=6)  # x25 = ws_base
    asm.str(25, SP, ST_WS_BASE)
    asm.str(25, SP, ST_M_PTR)
    asm.mul(6, 21, 21)
    asm.lsl_imm(6, 6, 3)
    asm.add(7, 25, 6)  # invX_ptr
    asm.str(7, SP, ST_INVX_PTR)
    asm.ldr(4, SP, ST_ROW_STRIDE)
    asm.add(7, 7, 4)   # dva_share_ptr
    asm.str(7, SP, ST_DVAS_PTR)
    asm.add(7, 7, 4)   # fva_share_ptr
    asm.str(7, SP, ST_FVAS_PTR)
    asm.add(7, 7, 4)   # piv_ptr
    asm.str(7, SP, ST_PIV_PTR)

    # Allocate anonymous RW output buffer via SYS_mmap:
    # 64 + (N*N + 5*N + 4*C + K*N + K*C) * 8
    asm.mul(6, 21, 21)      # N*N
    asm.movz(7, 5)
    asm.madd(6, 21, 7, 6)   # + 5*N
    asm.lsl_imm(7, 22, 2)   # 4*C
    asm.add(6, 6, 7)        # + 4*C
    asm.madd(6, 24, 21, 6)  # + K*N
    asm.madd(6, 24, 22, 6)  # + K*C
    asm.lsl_imm(6, 6, 3)
    asm.add_imm(6, 6, HEADER_BYTES)
    asm.str(6, SP, ST_OUT_BYTES)
    emit_mmap_anon(asm, 6, 26, err_code=6)  # x26 = out_base
    asm.str(26, SP, ST_OUT_BASE)

    # Compute output array pointers
    asm.add_imm(7, 26, HEADER_BYTES)  # B_ptr
    asm.str(7, SP, ST_B_PTR)
    asm.mul(6, 21, 21)
    asm.lsl_imm(6, 6, 3)
    asm.add(7, 7, 6)   # v_ptr
    asm.str(7, SP, ST_V_PTR)
    asm.ldr(4, SP, ST_ROW_STRIDE)
    asm.add(7, 7, 4)   # vB_ptr
    asm.str(7, SP, ST_VB_PTR)
    asm.add(7, 7, 4)   # DVA_ptr
    asm.str(7, SP, ST_DVA_PTR)
    asm.add(7, 7, 4)   # FVA_ptr
    asm.str(7, SP, ST_FVA_PTR)
    asm.add(7, 7, 4)   # DVX_ptr
    asm.str(7, SP, ST_DVX_PTR)
    asm.add(7, 7, 4)   # c_E_ptr
    asm.str(7, SP, ST_CE_PTR)
    asm.lsl_imm(8, 22, 3)  # C * 8
    asm.add(7, 7, 8)   # c_DVA_ptr
    asm.str(7, SP, ST_CDVA_PTR)
    asm.add(7, 7, 8)   # c_FVA_ptr
    asm.str(7, SP, ST_CFVA_PTR)
    asm.add(7, 7, 8)   # c_DVX_ptr
    asm.str(7, SP, ST_CDVX_PTR)
    asm.add(7, 7, 8)   # dX_ptr
    asm.str(7, SP, ST_DX_PTR)
    asm.mul(9, 24, 21)
    asm.lsl_imm(9, 9, 3)  # K * N * 8
    asm.add(7, 7, 9)   # dVA_ptr
    asm.str(7, SP, ST_DVA_SHK_PTR)

    # =========================================================================
    # START COMPUTE-ONLY HARDWARE TIMER (CNTFRQ_EL0 / CNTVCT_EL0)
    # =========================================================================
    _emit_mrs_cntfrq(asm, 9)
    asm.str(9, SP, ST_CNTFRQ)
    _emit_isb(asm)
    _emit_mrs_cntvct(asm, 9)
    asm.str(9, SP, ST_T0_TICKS)

    # =========================================================================
    # STAGE 1: invX[j] = (X[j] > 0) ? 1/X[j] : 0, v[j] = VA[j]*invX[j], piv[j] = j
    #          M[i, j] = -Z[i, j] * invX[j] + delta_{ij}
    # =========================================================================
    asm.ldr(10, SP, ST_X_PTR)
    asm.ldr(11, SP, ST_VA_PTR)
    asm.ldr(12, SP, ST_INVX_PTR)
    asm.ldr(13, SP, ST_V_PTR)
    asm.ldr(14, SP, ST_PIV_PTR)
    asm.ldr_d_lit(6, "_const_one")
    asm.eor_v16b(7, 7, 7)  # d7 = 0.0
    asm.movz(15, 0)        # j = 0

    asm.label("_s1_vec_loop")
    asm.cmp(15, 21)
    asm.b_cond("hs", "_s1_vec_done")
    asm.ldr_d_reg_lsl3(0, 10, 15)  # d0 = X[j]
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_s1_x_pos")
    asm.fmov_d(1, 7)  # invX = 0.0
    asm.b("_s1_x_store")
    asm.label("_s1_x_pos")
    asm.fdiv_d(1, 6, 0)  # d1 = 1.0 / X[j]
    asm.label("_s1_x_store")
    asm.str_d_reg_lsl3(1, 12, 15)  # invX[j] = d1
    asm.ldr_d_reg_lsl3(2, 11, 15)  # d2 = VA[j]
    asm.fmul_d(2, 2, 1)            # d2 = VA[j] * invX[j]
    asm.str_d_reg_lsl3(2, 13, 15)  # v[j] = d2
    asm.str_reg_lsl3(15, 14, 15)   # piv[j] = j
    asm.add_imm(15, 15, 1)
    asm.b("_s1_vec_loop")
    asm.label("_s1_vec_done")

    # Build M = I - A using NEON 2-wide FP64: M[i, j] = -Z[i, j] * invX[j], M[i, i] += 1.0
    asm.ldr(19, SP, ST_Z_PTR)      # cur Z row
    asm.ldr(20, SP, ST_M_PTR)      # cur M row
    asm.ldr(25, SP, ST_INVX_PTR)   # invX base
    asm.ldr_d_lit(6, "_const_one")
    asm.ldr_d_lit(7, "_const_neg_one")
    asm.dup_2d_elem0(7, 7)         # v7.2d = {-1.0, -1.0}
    asm.movz(27, 0)                # i = 0

    asm.label("_s1_mat_i")
    asm.cmp(27, 21)
    asm.b_cond("hs", "_s1_mat_done")
    asm.mov(0, 19)   # z_ptr
    asm.mov(1, 20)   # m_ptr
    asm.mov(2, 25)   # invX_ptr
    asm.mov(3, 21)   # rem = N

    asm.cmp_imm(3, 2)
    asm.b_cond("lo", "_s1_mat_tail")
    asm.label("_s1_mat_j2")
    asm.ldr_q_post(0, 0, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.fmul_2d(0, 0, 1)
    asm.fmul_2d(0, 0, 7)  # negate
    asm.str_q_post(0, 1, 16)
    asm.sub_imm(3, 3, 2)
    asm.cmp_imm(3, 2)
    asm.b_cond("hs", "_s1_mat_j2")

    asm.label("_s1_mat_tail")
    asm.cbz(3, "_s1_mat_diag")
    asm.ldr_d(0, 0, 0)
    asm.ldr_d(1, 2, 0)
    asm.fmul_d(0, 0, 1)
    asm.fneg_d(0, 0)
    asm.str_d(0, 1, 0)

    asm.label("_s1_mat_diag")
    # M[i, i] += 1.0
    asm.ldr_d_reg_lsl3(0, 20, 27)
    asm.fadd_d(0, 0, 6)
    asm.str_d_reg_lsl3(0, 20, 27)

    asm.ldr(4, SP, ST_ROW_STRIDE)
    asm.add(19, 19, 4)
    asm.add(20, 20, 4)
    asm.add_imm(27, 27, 1)
    asm.b("_s1_mat_i")
    asm.label("_s1_mat_done")

    # =========================================================================
    # STAGE 2: Partial-Pivoting LU Factorization P * M = L * U (in-place on M)
    # =========================================================================
    # Persistent registers:
    #   x19 = M_base, x20 = row_stride (N*8), x21 = N, x22 = k, x23 = row_k_ptr
    asm.ldr(19, SP, ST_M_PTR)
    asm.ldr(20, SP, ST_ROW_STRIDE)
    asm.movz(22, 0)   # k = 0
    asm.mov(23, 19)   # row_k_ptr = M + 0

    asm.label("_lu_k_loop")
    asm.cmp(22, 21)
    asm.b_cond("hs", "_lu_done")

    # Pivot search: p = k, max_abs = |M[k, k]|
    asm.mov(24, 22)                  # x24 = p = k
    asm.ldr_d_reg_lsl3(0, 23, 22)    # d0 = M[k, k]
    asm.fabs_d(0, 0)                 # d0 = max_abs
    asm.add_imm(25, 22, 1)           # x25 = i = k + 1
    asm.add(26, 23, 20)              # x26 = row_i_ptr = row_k_ptr + stride

    asm.label("_lu_piv_loop")
    asm.cmp(25, 21)
    asm.b_cond("hs", "_lu_piv_done")
    asm.ldr_d_reg_lsl3(1, 26, 22)    # d1 = M[i, k]
    asm.fabs_d(1, 1)
    asm.fcmp_d(1, 0)
    asm.b_cond("le", "_lu_piv_next")
    asm.fmov_d(0, 1)
    asm.mov(24, 25)
    asm.label("_lu_piv_next")
    asm.add_imm(25, 25, 1)
    asm.add(26, 26, 20)
    asm.b("_lu_piv_loop")
    asm.label("_lu_piv_done")

    # Swap row k and row p if p != k
    asm.cmp(24, 22)
    asm.b_cond("eq", "_lu_no_swap")
    asm.mov(0, 23)        # row_k_ptr
    asm.madd(1, 24, 20, 19)  # row_p_ptr = M_base + p * stride
    asm.mov(2, 21)        # count = N
    asm.bl("_row_swap")
    # Swap piv[k] and piv[p]
    asm.ldr(4, SP, ST_PIV_PTR)
    asm.ldr_reg_lsl3(5, 4, 22)
    asm.ldr_reg_lsl3(6, 4, 24)
    asm.str_reg_lsl3(6, 4, 22)
    asm.str_reg_lsl3(5, 4, 24)
    asm.label("_lu_no_swap")

    # inv_piv = 1.0 / M[k, k] -> kept in d8 (callee-saved d8-d15!)
    asm.ldr_d_lit(6, "_const_one")
    asm.ldr_d_reg_lsl3(0, 23, 22)
    asm.fdiv_d(8, 6, 0)  # d8 = inv_piv

    # Eliminate rows i = k+1 .. N-1 (4-row register-blocked NEON, then 1-row tail)
    asm.add_imm(25, 22, 1)  # i = k + 1
    asm.sub(27, 21, 25)     # x27 = rem_cols = N - (k + 1)
    asm.cbz(27, "_lu_k_next")
    asm.lsl_imm(28, 25, 3)  # x28 = (k + 1) * 8 byte offset into row
    asm.add(26, 23, 20)     # x26 = row_i_ptr

    asm.label("_lu_elim_i4")
    asm.add_imm(9, 25, 4)
    asm.cmp(9, 21)
    asm.b_cond("hi", "_lu_elim_i")
    asm.add(10, 26, 20)            # row i+1
    asm.add(11, 10, 20)            # row i+2
    asm.add(12, 11, 20)            # row i+3
    asm.ldr_d_reg_lsl3(0, 26, 22)
    asm.ldr_d_reg_lsl3(1, 10, 22)
    asm.ldr_d_reg_lsl3(2, 11, 22)
    asm.ldr_d_reg_lsl3(3, 12, 22)
    asm.fmul_d(0, 0, 8)
    asm.fmul_d(1, 1, 8)
    asm.fmul_d(2, 2, 8)
    asm.fmul_d(3, 3, 8)
    asm.str_d_reg_lsl3(0, 26, 22)
    asm.str_d_reg_lsl3(1, 10, 22)
    asm.str_d_reg_lsl3(2, 11, 22)
    asm.str_d_reg_lsl3(3, 12, 22)
    asm.add(0, 26, 28)
    asm.add(1, 23, 28)
    asm.mov(2, 27)
    asm.mov(3, 20)
    asm.bl("_row_axpy_neg_4")
    asm.add_imm(25, 25, 4)
    asm.add(26, 26, 20, shift_lsl=2)  # row_i_ptr += 4 * stride
    asm.b("_lu_elim_i4")

    asm.label("_lu_elim_i")
    asm.cmp(25, 21)
    asm.b_cond("hs", "_lu_k_next")
    asm.ldr_d_reg_lsl3(0, 26, 22)  # d0 = M[i, k]
    asm.fmul_d(0, 0, 8)            # d0 = factor = M[i, k] * inv_piv
    asm.str_d_reg_lsl3(0, 26, 22)  # store L multiplier M[i, k] = factor
    asm.add(0, 26, 28)             # dst = &M[i, k+1]
    asm.add(1, 23, 28)             # src = &M[k, k+1]
    asm.mov(2, 27)                 # count = N - (k + 1)
    asm.bl("_row_axpy_neg")
    asm.add_imm(25, 25, 1)
    asm.add(26, 26, 20)
    asm.b("_lu_elim_i")

    asm.label("_lu_k_next")
    asm.add_imm(22, 22, 1)
    asm.add(23, 23, 20)
    asm.b("_lu_k_loop")
    asm.label("_lu_done")

    # =========================================================================
    # STAGE 3: Solve L Y = P and U B = Y for B = (I - A)^{-1}
    # =========================================================================
    # B is already zero-filled by MAP_ANON; set B[r, piv[r]] = 1.0
    asm.ldr(24, SP, ST_B_PTR)    # x24 = B_base
    asm.ldr(25, SP, ST_PIV_PTR)  # x25 = piv_base
    asm.ldr_d_lit(6, "_const_one")
    asm.movz(22, 0)              # r = 0
    asm.mov(23, 24)              # row_r_ptr = B_base

    asm.label("_init_p_loop")
    asm.cmp(22, 21)
    asm.b_cond("hs", "_init_p_done")
    asm.ldr_reg_lsl3(5, 25, 22)  # col = piv[r]
    asm.str_d_reg_lsl3(6, 23, 5)
    asm.add_imm(22, 22, 1)
    asm.add(23, 23, 20)
    asm.b("_init_p_loop")
    asm.label("_init_p_done")

    # Forward substitution: L Y = P (in-place on B)
    # x19 = M_base, x20 = stride, x21 = N, x24 = B_base
    asm.movz(22, 0)   # k = 0
    asm.mov(23, 24)   # B_row_k = B_base
    asm.mov(28, 19)   # M_row_k = M_base

    asm.label("_fwd_k_loop")
    asm.cmp(22, 21)
    asm.b_cond("hs", "_fwd_done")
    asm.add_imm(25, 22, 1)   # i = k + 1
    asm.add(26, 23, 20)      # B_row_i
    asm.add(27, 28, 20)      # M_row_i

    asm.label("_fwd_i4_loop")
    asm.add_imm(9, 25, 4)
    asm.cmp(9, 21)
    asm.b_cond("hi", "_fwd_i_loop")
    asm.add(10, 27, 20)
    asm.add(11, 10, 20)
    asm.add(12, 11, 20)
    asm.ldr_d_reg_lsl3(0, 27, 22)
    asm.ldr_d_reg_lsl3(1, 10, 22)
    asm.ldr_d_reg_lsl3(2, 11, 22)
    asm.ldr_d_reg_lsl3(3, 12, 22)
    asm.mov(0, 26)
    asm.mov(1, 23)
    asm.mov(2, 21)
    asm.mov(3, 20)
    asm.bl("_row_axpy_neg_4")
    asm.add_imm(25, 25, 4)
    asm.add(26, 26, 20, shift_lsl=2)
    asm.add(27, 27, 20, shift_lsl=2)
    asm.b("_fwd_i4_loop")

    asm.label("_fwd_i_loop")
    asm.cmp(25, 21)
    asm.b_cond("hs", "_fwd_k_next")
    asm.ldr_d_reg_lsl3(0, 27, 22)  # d0 = M[i, k] = L[i, k]
    asm.mov(0, 26)                 # dst = B_row_i
    asm.mov(1, 23)                 # src = B_row_k
    asm.mov(2, 21)                 # count = N
    asm.bl("_row_axpy_neg")
    asm.add_imm(25, 25, 1)
    asm.add(26, 26, 20)
    asm.add(27, 27, 20)
    asm.b("_fwd_i_loop")

    asm.label("_fwd_k_next")
    asm.add_imm(22, 22, 1)
    asm.add(23, 23, 20)
    asm.add(28, 28, 20)
    asm.b("_fwd_k_loop")
    asm.label("_fwd_done")

    # Backward substitution: U B = Y (in-place on B), k = N-1 down to 0
    asm.sub_imm(22, 21, 1)        # k = N - 1
    asm.madd(23, 22, 20, 24)      # B_row_k = B_base + k * stride
    asm.madd(28, 22, 20, 19)      # M_row_k = M_base + k * stride

    asm.label("_bwd_k_loop")
    # Scale B[k, 0..N-1] *= 1.0 / M[k, k]
    asm.ldr_d_lit(6, "_const_one")
    asm.ldr_d_reg_lsl3(0, 28, 22)
    asm.fdiv_d(0, 6, 0)           # d0 = inv_ukk
    asm.mov(0, 23)                # dst = B_row_k
    asm.mov(1, 21)                # count = N
    asm.bl("_row_scale")

    # Eliminate rows i = 0 .. k-1
    asm.cbz(22, "_bwd_done")
    asm.movz(25, 0)               # i = 0
    asm.mov(26, 24)               # B_row_i = B_base
    asm.mov(27, 19)               # M_row_i = M_base

    asm.label("_bwd_i4_loop")
    asm.add_imm(9, 25, 4)
    asm.cmp(9, 22)
    asm.b_cond("hi", "_bwd_i_loop")
    asm.add(10, 27, 20)
    asm.add(11, 10, 20)
    asm.add(12, 11, 20)
    asm.ldr_d_reg_lsl3(0, 27, 22)
    asm.ldr_d_reg_lsl3(1, 10, 22)
    asm.ldr_d_reg_lsl3(2, 11, 22)
    asm.ldr_d_reg_lsl3(3, 12, 22)
    asm.mov(0, 26)
    asm.mov(1, 23)
    asm.mov(2, 21)
    asm.mov(3, 20)
    asm.bl("_row_axpy_neg_4")
    asm.add_imm(25, 25, 4)
    asm.add(26, 26, 20, shift_lsl=2)
    asm.add(27, 27, 20, shift_lsl=2)
    asm.b("_bwd_i4_loop")

    asm.label("_bwd_i_loop")
    asm.cmp(25, 22)
    asm.b_cond("hs", "_bwd_k_prev")
    asm.ldr_d_reg_lsl3(0, 27, 22)  # d0 = M[i, k] = U[i, k]
    asm.mov(0, 26)
    asm.mov(1, 23)
    asm.mov(2, 21)
    asm.bl("_row_axpy_neg")
    asm.add_imm(25, 25, 1)
    asm.add(26, 26, 20)
    asm.add(27, 27, 20)
    asm.b("_bwd_i_loop")

    asm.label("_bwd_k_prev")
    asm.sub_imm(22, 22, 1)
    asm.sub(23, 23, 20)
    asm.sub(28, 28, 20)
    asm.b("_bwd_k_loop")
    asm.label("_bwd_done")

    # =========================================================================
    # STAGE 4: OECD TiVA-Style Value-Added in Exports & v^T B = 1 Identity Check
    # =========================================================================
    # Reload key dimensions: x21 = N, x22 = C, x23 = S, x20 = stride
    asm.ldr(22, SP, ST_C)
    asm.ldr(23, SP, ST_S)
    asm.movz(19, 0)  # ci = 0

    asm.label("_tiva_ci_loop")
    asm.cmp(19, 22)
    asm.b_cond("hs", "_tiva_ci_done")

    # lo = ci * S (x24), hi = lo + S (x25)
    asm.mul(24, 19, 23)
    asm.add(25, 24, 23)
    asm.mov(26, 24)  # i = lo

    asm.label("_tiva_i_loop")
    asm.cmp(26, 25)
    asm.b_cond("hs", "_tiva_ci_next")

    # Load vi = v[i] -> d8 (callee-saved!) and Bi = B + i * stride -> x27
    asm.ldr(4, SP, ST_V_PTR)
    asm.ldr_d_reg_lsl3(8, 4, 26)
    asm.ldr(5, SP, ST_B_PTR)
    asm.madd(27, 26, 20, 5)  # x27 = Bi

    # 1) vB[0..N-1] += vi * Bi[0..N-1]
    asm.ldr(0, SP, ST_VB_PTR)
    asm.mov(1, 27)
    asm.mov(2, 21)
    asm.fmov_d(0, 8)
    asm.bl("_row_axpy_pos")

    # 2) Domestic block: dva_share[lo..hi-1] += vi * Bi[lo..hi-1]
    asm.lsl_imm(28, 24, 3)  # lo_bytes = lo * 8
    asm.ldr(0, SP, ST_DVAS_PTR)
    asm.add(0, 0, 28)
    asm.add(1, 27, 28)
    asm.mov(2, 23)          # count = S
    asm.fmov_d(0, 8)
    asm.bl("_row_axpy_pos")

    # 3) Foreign prefix [0, lo): fva_share[0..lo-1] += vi * Bi[0..lo-1]
    asm.cbz(24, "_tiva_skip_pre_fva")
    asm.ldr(0, SP, ST_FVAS_PTR)
    asm.mov(1, 27)
    asm.mov(2, 24)
    asm.fmov_d(0, 8)
    asm.bl("_row_axpy_pos")
    asm.label("_tiva_skip_pre_fva")

    # 4) Foreign suffix [hi, N): fva_share[hi..N-1] += vi * Bi[hi..N-1]
    asm.sub(6, 21, 25)  # N - hi
    asm.cbz(6, "_tiva_skip_suf_fva")
    asm.lsl_imm(7, 25, 3)  # hi * 8
    asm.ldr(0, SP, ST_FVAS_PTR)
    asm.add(0, 0, 7)
    asm.add(1, 27, 7)
    asm.mov(2, 6)
    asm.fmov_d(0, 8)
    asm.bl("_row_axpy_pos")
    asm.label("_tiva_skip_suf_fva")

    # 5) Forward GVC DVX[i] = vi * (dot(Bi[0:lo], E[0:lo]) + dot(Bi[hi:N], E[hi:N]))
    asm.eor_v16b(9, 9, 9)  # d9 = acc = 0.0 (callee-saved!)
    asm.cbz(24, "_tiva_skip_pre_dvx")
    asm.mov(0, 27)
    asm.ldr(1, SP, ST_E_PTR)
    asm.mov(2, 24)
    asm.bl("_dot_neon")
    asm.fadd_d(9, 9, 0)
    asm.label("_tiva_skip_pre_dvx")

    asm.sub(6, 21, 25)  # N - hi
    asm.cbz(6, "_tiva_skip_suf_dvx")
    asm.lsl_imm(7, 25, 3)  # hi * 8
    asm.add(0, 27, 7)
    asm.ldr(1, SP, ST_E_PTR)
    asm.add(1, 1, 7)
    asm.mov(2, 6)
    asm.bl("_dot_neon")
    asm.fadd_d(9, 9, 0)
    asm.label("_tiva_skip_suf_dvx")

    asm.fmul_d(9, 9, 8)
    asm.ldr(4, SP, ST_DVX_PTR)
    asm.str_d_reg_lsl3(9, 4, 26)  # DVX[i] = vi * acc

    asm.add_imm(26, 26, 1)
    asm.b("_tiva_i_loop")

    asm.label("_tiva_ci_next")
    asm.add_imm(19, 19, 1)
    asm.b("_tiva_ci_loop")
    asm.label("_tiva_ci_done")

    # Compute DVA[j] = dva_share[j] * E[j], FVA[j] = fva_share[j] * E[j] (NEON 2-wide)
    # and max_identity_err = max_j |vB[j] - 1.0| -> d10
    asm.ldr(10, SP, ST_DVAS_PTR)
    asm.ldr(11, SP, ST_FVAS_PTR)
    asm.ldr(12, SP, ST_E_PTR)
    asm.ldr(13, SP, ST_DVA_PTR)
    asm.ldr(14, SP, ST_FVA_PTR)
    asm.mov(3, 21)

    asm.cmp_imm(3, 2)
    asm.b_cond("lo", "_mul_df_tail")
    asm.label("_mul_df_loop2")
    asm.ldr_q_post(0, 10, 16)
    asm.ldr_q_post(1, 11, 16)
    asm.ldr_q_post(2, 12, 16)
    asm.fmul_2d(0, 0, 2)
    asm.fmul_2d(1, 1, 2)
    asm.str_q_post(0, 13, 16)
    asm.str_q_post(1, 14, 16)
    asm.sub_imm(3, 3, 2)
    asm.cmp_imm(3, 2)
    asm.b_cond("hs", "_mul_df_loop2")

    asm.label("_mul_df_tail")
    asm.cbz(3, "_mul_df_done")
    asm.ldr_d(0, 10, 0)
    asm.ldr_d(1, 11, 0)
    asm.ldr_d(2, 12, 0)
    asm.fmul_d(0, 0, 2)
    asm.fmul_d(1, 1, 2)
    asm.str_d(0, 13, 0)
    asm.str_d(1, 14, 0)
    asm.label("_mul_df_done")

    # max_identity_err = max_j |vB[j] - 1.0| -> d10
    asm.ldr(10, SP, ST_VB_PTR)
    asm.ldr_d_lit(6, "_const_one")
    asm.eor_v16b(10, 10, 10)  # d10 = max_id_err = 0.0
    asm.movz(15, 0)
    asm.label("_id_err_loop")
    asm.cmp(15, 21)
    asm.b_cond("hs", "_id_err_done")
    asm.ldr_d_reg_lsl3(0, 10, 15)
    asm.fsub_d(0, 0, 6)
    asm.fabs_d(0, 0)
    asm.fcmp_d(0, 10)
    asm.b_cond("le", "_id_err_next")
    asm.fmov_d(10, 0)
    asm.label("_id_err_next")
    asm.add_imm(15, 15, 1)
    asm.b("_id_err_loop")
    asm.label("_id_err_done")

    # Country totals c_E, c_DVA, c_FVA, c_DVX
    asm.ldr(10, SP, ST_E_PTR)
    asm.ldr(11, SP, ST_DVA_PTR)
    asm.ldr(12, SP, ST_FVA_PTR)
    asm.ldr(13, SP, ST_DVX_PTR)
    asm.movz(19, 0)  # ci = 0
    asm.label("_ctry_loop")
    asm.cmp(19, 22)
    asm.b_cond("hs", "_ctry_done")
    asm.mul(24, 19, 23)  # lo = ci * S
    asm.eor_v16b(0, 0, 0)
    asm.eor_v16b(1, 1, 1)
    asm.eor_v16b(2, 2, 2)
    asm.eor_v16b(3, 3, 3)
    asm.movz(15, 0)
    asm.label("_ctry_j_loop")
    asm.cmp(15, 23)
    asm.b_cond("hs", "_ctry_j_done")
    asm.add(4, 24, 15)
    asm.ldr_d_reg_lsl3(4, 10, 4)
    asm.fadd_d(0, 0, 4)
    asm.add(4, 24, 15)
    asm.ldr_d_reg_lsl3(4, 11, 4)
    asm.fadd_d(1, 1, 4)
    asm.add(4, 24, 15)
    asm.ldr_d_reg_lsl3(4, 12, 4)
    asm.fadd_d(2, 2, 4)
    asm.add(4, 24, 15)
    asm.ldr_d_reg_lsl3(4, 13, 4)
    asm.fadd_d(3, 3, 4)
    asm.add_imm(15, 15, 1)
    asm.b("_ctry_j_loop")
    asm.label("_ctry_j_done")
    asm.ldr(5, SP, ST_CE_PTR)
    asm.str_d_reg_lsl3(0, 5, 19)
    asm.ldr(5, SP, ST_CDVA_PTR)
    asm.str_d_reg_lsl3(1, 5, 19)
    asm.ldr(5, SP, ST_CFVA_PTR)
    asm.str_d_reg_lsl3(2, 5, 19)
    asm.ldr(5, SP, ST_CDVX_PTR)
    asm.str_d_reg_lsl3(3, 5, 19)
    asm.add_imm(19, 19, 1)
    asm.b("_ctry_loop")
    asm.label("_ctry_done")

    # =========================================================================
    # STAGE 5: Multi-Scenario Counterfactual Final-Demand Shock Batching
    # =========================================================================
    asm.ldr(24, SP, ST_K)  # x24 = K
    asm.cbz(24, "_shocks_done")
    asm.movz(19, 0)        # k = 0

    asm.label("_shock_k_loop")
    asm.cmp(19, 24)
    asm.b_cond("hs", "_shocks_done")

    # dy_k = dY + k * row_stride -> x25
    # dx_k = dX + k * row_stride -> x26
    asm.ldr(4, SP, ST_DY_PTR)
    asm.madd(25, 19, 20, 4)
    asm.ldr(4, SP, ST_DX_PTR)
    asm.madd(26, 19, 20, 4)

    # dX[k, i] = dot(B[i, :], dy_k)
    asm.movz(27, 0)        # i = 0
    asm.ldr(28, SP, ST_B_PTR)
    asm.label("_shock_dx_i")
    asm.cmp(27, 21)
    asm.b_cond("hs", "_shock_dx_done")
    asm.mov(0, 28)
    asm.mov(1, 25)
    asm.mov(2, 21)
    asm.bl("_dot_neon")
    asm.str_d_reg_lsl3(0, 26, 27)
    asm.add(28, 28, 20)
    asm.add_imm(27, 27, 1)
    asm.b("_shock_dx_i")
    asm.label("_shock_dx_done")

    # dVA[k, ci] = dot(v[ci*S : (ci+1)*S], dx_k[ci*S : (ci+1)*S])
    asm.movz(27, 0)        # ci = 0
    asm.ldr(4, SP, ST_DVA_SHK_PTR)
    asm.mul(5, 19, 22)     # k * C
    asm.lsl_imm(5, 5, 3)
    asm.add(28, 4, 5)      # x28 = &dVA[k, 0]
    asm.label("_shock_dva_ci")
    asm.cmp(27, 22)
    asm.b_cond("hs", "_shock_k_next")
    asm.mul(6, 27, 23)     # ci * S
    asm.lsl_imm(6, 6, 3)
    asm.ldr(0, SP, ST_V_PTR)
    asm.add(0, 0, 6)
    asm.add(1, 26, 6)
    asm.mov(2, 23)
    asm.bl("_dot_neon")
    asm.str_d_reg_lsl3(0, 28, 27)
    asm.add_imm(27, 27, 1)
    asm.b("_shock_dva_ci")

    asm.label("_shock_k_next")
    asm.add_imm(19, 19, 1)
    asm.b("_shock_k_loop")
    asm.label("_shocks_done")

    # =========================================================================
    # STOP COMPUTE-ONLY TIMER & WRITE OUTPUT HEADER + FILE
    # =========================================================================
    _emit_isb(asm)
    _emit_mrs_cntvct(asm, 9)
    asm.ldr(10, SP, ST_T0_TICKS)
    asm.sub(9, 9, 10)  # ticks = t1 - t0

    asm.ldr(11, SP, ST_OUT_BASE)
    asm.mov_imm64(4, OUTPUT_MAGIC)
    asm.str(4, 11, 0)
    asm.str(21, 11, 8)   # N
    asm.str(22, 11, 16)  # C
    asm.str(23, 11, 24)  # S
    asm.str(24, 11, 32)  # K
    asm.str_d(10, 11, 40)  # max_identity_err (FP64)
    asm.str(9, 11, 48)   # compute_ticks
    asm.ldr(12, SP, ST_CNTFRQ)
    asm.str(12, 11, 56)  # cntfrq_hz

    # Write output file via partial-write-safe raw XNU SYS_write subroutine
    asm.ldr(0, SP, ST_OUT_PATH)
    asm.mov(1, 11)
    asm.ldr(2, SP, ST_OUT_BYTES)
    asm.bl("_write_file")

    asm.add_imm(SP, SP, FRAME_SIZE)
    emit_exit(asm, 0)

    # =========================================================================
    # SUBROUTINES (NEON kernels + XNU syscall I/O helpers)
    # =========================================================================
    _emit_row_axpy_subroutine(asm, "_row_axpy_neg", subtract=True)
    _emit_row_axpy_neg_4_subroutine(asm, "_row_axpy_neg_4")
    _emit_row_axpy_subroutine(asm, "_row_axpy_pos", subtract=False)
    _emit_row_scale_subroutine(asm, "_row_scale")
    _emit_row_swap_subroutine(asm, "_row_swap")
    _emit_dot_neon_subroutine(asm, "_dot_neon")
    emit_open_lseek_mmap_ro_subroutine(asm, "_open_mmap_ro")
    emit_write_file_subroutine(asm, "_write_file")

    machine_bytes, code_len = asm.assemble()
    info = emit_macho_arm64(machine_bytes, code_len, out_path, identifier="icio_arm64")
    return info


if __name__ == "__main__":
    meta = build_icio_binary()
    print(
        f"Built {meta['binary']} | total={meta['total_bytes']} B | "
        f"code={meta['code_bytes']} B ({meta['instruction_count']} insns) | "
        f"rodata={meta['rodata_bytes']} B | sha256={meta['sha256'][:16]}..."
    )
