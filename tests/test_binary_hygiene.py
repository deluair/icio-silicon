"""Binary hygiene, code-signing, NEON SIMD opcode, and zero-private-leak tests."""

from __future__ import annotations

import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
BIN_PATH = ROOT / "dist" / "icio_arm64"

# Assemble sensitive patterns dynamically so this test file itself can be scanned cleanly
_PRIV_PATTERNS = [
    "/" + "Users/[A-Za-z0-9_.-]+",
    "/" + "home/[A-Za-z0-9_.-]+",
    "/" + "Volumes/[A-Za-z0-9_.-]+",
    "@gmail" + r"\.com",
    "agent" + "box[0-9]*",
    "dulal" + "m[0-9]+",
    "mac" + "mini",
    "mddeluair" + "hossen",
    "dulal" + "1986",
    "dotfiles/" + "bin/",
]
PRIVATE_LEAK_RE = re.compile("|".join(_PRIV_PATTERNS), re.IGNORECASE)


def test_binary_exists_and_under_64kib() -> None:
    assert BIN_PATH.is_file(), f"Missing binary at {BIN_PATH}"
    size = BIN_PATH.stat().st_size
    assert 4096 < size <= 65536, f"Binary size {size} B exceeds 64 KiB budget"


def test_zero_external_symbols_nm_u() -> None:
    proc = subprocess.run(["nm", "-u", str(BIN_PATH)], capture_output=True, text=True)
    assert proc.returncode == 0, f"nm -u exited {proc.returncode}:\n{proc.stderr}"
    # macOS `nm -u` outputs empty stdout (and "no symbols" on stderr) for zero-symbol Mach-O
    assert proc.stdout.strip() == "", f"Unexpected external symbols:\n{proc.stdout}"


def test_valid_adhoc_codesign() -> None:
    proc = subprocess.run(["codesign", "-vvv", str(BIN_PATH)], capture_output=True, text=True)
    assert proc.returncode == 0, f"codesign failed:\n{proc.stdout}\n{proc.stderr}"
    combined = proc.stdout + proc.stderr
    assert "valid on disk" in combined


def test_neon_opcodes_present_and_no_mov_sp_in_prologue() -> None:
    dis = subprocess.check_output(["otool", "-tvj", str(BIN_PATH)], text=True)
    neon_lines = [
        line for line in dis.splitlines()
        if re.search(r"\b(fmls|fmla|fmul|fadd|faddp|dup)\b.*\.2d", line)
    ]
    assert len(neon_lines) >= 20, f"Expected >=20 NEON .2d opcodes, found {len(neon_lines)}"

    # Verify ZERO `mov x*, sp` anywhere in disassembly
    mov_sp = [line for line in dis.splitlines() if re.search(r"\bmov\s+x\d+,\s*sp\b", line)]
    assert mov_sp == [], f"Forbidden `mov x*, sp` found in disassembly:\n{mov_sp}"

    # Verify raw XNU syscall trap `svc #0x80` is present
    assert re.search(r"\bsvc\s+#0x80\b", dis) is not None


def test_no_mov_xzr_in_emitter() -> None:
    src = (ROOT / "silicon" / "build_icio.py").read_text(encoding="utf-8")
    assert re.search(r"asm\.mov\s*\([^,]+,\s*XZR\s*\)", src) is None


def test_zero_private_paths_and_zero_github_workflows() -> None:
    assert not (ROOT / ".github" / "workflows").exists(), "Must have ZERO .github/workflows"

    scan_dirs = [
        ROOT / "silicon",
        ROOT / "baselines",
        ROOT / "scripts",
        ROOT / "tests",
        ROOT / "data",
        ROOT / "benchmarks",
    ]
    scan_files = [ROOT / "README.md", ROOT / "pyproject.toml"]
    for d in scan_dirs:
        if d.exists():
            for p in d.rglob("*"):
                if p.is_file() and p.suffix in {".py", ".c", ".sh", ".json", ".md", ".toml"}:
                    scan_files.append(p)

    leaks = []
    for p in scan_files:
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        m = PRIVATE_LEAK_RE.search(text)
        if m:
            leaks.append(f"{p.relative_to(ROOT)}: {m.group(0)}")
    assert leaks == [], f"Private paths, hostnames, or identifiers leaked:\n{leaks}"
