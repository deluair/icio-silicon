#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="$(command -v python3)"
fi

echo "=== [Gate 1/6] Build raw ARM64 NEON binary (stdlib-only) & Fair NEON-C (-O3 -mcpu=native) baseline ==="
python3 silicon/build_icio.py
mkdir -p build
clang -O3 -mcpu=native -Wall -Wextra baselines/c/icio_c.c -o build/icio_c -lm
NEON_C_FMLS="$(otool -tvj build/icio_c | grep -c 'fmls\.2d' || true)"
if [[ "${NEON_C_FMLS:-0}" -lt 8 ]]; then
  echo "FAIL: Fair NEON-C baseline build/icio_c emitted only ${NEON_C_FMLS:-0} fmls.2d opcodes (expected >=8)"
  exit 1
fi
echo "Verified Fair NEON-C baseline build/icio_c (${NEON_C_FMLS} fmls.2d NEON opcodes, strict IEEE-754)."

echo "=== [Gate 2/6] Binary hygiene, codesign, zero external symbols, NEON opcodes, zero private leaks ==="
"$PY" -m pytest -q tests/test_binary_hygiene.py

echo "=== [Gate 3/6] Class-A FP64 Leontief inverse, LU pivoting, v^T B = 1, TiVA & shock parity ==="
"$PY" -m pytest -q tests/test_parity.py

echo "=== [Gate 4/6] Data manifest & SHA-256 receipt integrity ==="
"$PY" -c '
import hashlib, json, pathlib
m = json.loads(pathlib.Path("data/manifest.json").read_text())
for k, v in m["datasets"].items():
    p = pathlib.Path("data") / v["file"]
    assert hashlib.sha256(p.read_bytes()).hexdigest() == v["sha256"], k
n_ds = len(m["datasets"])
print(f"Verified {n_ds} OECD ICIO 2025 (2022) binary datasets against SHA-256 receipts.")
'

echo "=== [Gate 5/6] Lint check (ruff) ==="
if [[ -x "$ROOT/.venv/bin/ruff" ]]; then
  "$ROOT/.venv/bin/ruff" check silicon baselines scripts tests
elif command -v ruff >/dev/null 2>&1; then
  ruff check silicon baselines scripts tests
elif command -v uvx >/dev/null 2>&1; then
  uvx ruff check silicon baselines scripts tests
else
  echo "FAIL: ruff is required for Gate 5 (install ruff or uvx)"
  exit 1
fi

echo "=== [Gate 6/6] Local CI & zero hosted-workflow guard ==="
if [[ -d "$ROOT/.github/workflows" ]]; then
  echo "FAIL: .github/workflows must not exist (local CI policy)"
  exit 1
fi
if command -v gh-actions-cost-guard >/dev/null 2>&1; then
  gh-actions-cost-guard "$ROOT"
else
  echo "BILLABLE: none (zero .github/workflows)"
fi

echo "=== ALL 6 GATES PASSED ==="
