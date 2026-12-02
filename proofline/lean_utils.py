"""Shared Lean 4 certificate helpers (identifier sanitization, toolchain discovery, and verification)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any


def find_lean_bin() -> str | None:
    """Locate the Lean 4 executable via `PROOFLINE_LEAN_BIN` or `PATH`."""
    return os.environ.get("PROOFLINE_LEAN_BIN") or shutil.which("lean")


def safe_lean_ident(text: str, prefix: str = "M_") -> str:
    """Convert an arbitrary string into a valid Lean 4 namespace/identifier."""
    clean = re.sub(r"[^A-Za-z0-9_]", "_", text)
    if not clean or clean[0].isdigit():
        clean = f"{prefix}{clean}"
    return clean


def write_and_verify_lean(
    lean_source: str,
    out_path: str | Path,
    *,
    verify: bool = False,
    timeout_s: int = 60,
) -> dict[str, Any]:
    """Write a Lean 4 certificate to disk and optionally check it with `lean -DwarningAsError=true`."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(lean_source)

    res: dict[str, Any] = {
        "lean_file": str(out_path),
        "verified": False,
        "exit_code": None,
        "stdout": "",
    }
    if not verify:
        return res

    lean_bin = find_lean_bin()
    if not lean_bin:
        res["stdout"] = "lean binary not found in PATH (set PROOFLINE_LEAN_BIN to verify locally)"
        return res

    proc = subprocess.run(
        [lean_bin, "-DwarningAsError=true", str(path)],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        check=False,
    )
    res["exit_code"] = proc.returncode
    res["stdout"] = (proc.stdout + "\n" + proc.stderr).strip()
    res["verified"] = proc.returncode == 0
    return res
