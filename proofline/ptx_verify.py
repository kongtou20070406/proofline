"""
ptx_verify -- Clean-room TensorLean-inspired (arXiv:2612.05654) static & symbolic PTX/Triton
audit, Z3 counterexample engine, inductive FP round-off bound analyzer, semiring loop-invariant
candidate extractor, and Lean 4 Spec.KernelSpec generator.

Implements four complementary analysis pillars derived from the published TensorLean paper:
  1. Symbolic Happens-Before Graph & DLF/DRF Audit (Section 4.1-4.2, Section 6.2):
     Parses PTX modules (`.entry` and `.func` with direct call inlining) into basic blocks,
     CFG with explicit virtual EXIT, dominators/post-dominators, natural & irreducible loops
     (Tarjan SCCs), per-instruction reaching definitions, predicate-split sync dataflow, and
     happens-before graphs (`mbarrier`, `bar.sync`, `bar.warp.sync`, `barrier.cluster`,
     `elect.sync`, `wgmma`, `tcgen05`, `cp.async`, TMA, `st.bulk`, `fence.proxy.async`),
     checking 11 concrete synchronization/race/deadlock bug classes including Bellman-Ford
     node-rank cycle detection (`rank_node(v) < rank_node(u)`, Fig. 10) and Fig. 15 exemptions.
  2. Z3 Symbolic Integer/Loop/TMA Witness Generation (Section 4.2, Section 5.1, Section 6.2):
     Uses Z3 `BitVec(32)` vs unbounded `Int` queries (with matching pure-Python fallback if
     `z3` is unavailable) to emit concrete counterexamples for signed `int32` offset wraparound,
     reachable 32-bit tile-loop non-termination, and unaligned 2D TMA / unmasked tile overwrites.
  3. Inductive Floating-Point Round-Off Bounds & NaN/FTZ Guards (Section 4.4, Eqs. 1-7, Tables 2-3):
     Propagates `(lo, hi, atol, rtol)` with explicit overflow and singular-domain tracking across
     IEEE ops, `.approx` SFU ops (`ex2.approx` 2 ulp, `rcp.approx` 1 ulp, `rsqrt.approx` 2 ulp),
     input/output FTZ error, precision casts, and cancellation-safe permutation-invariant atomic
     reductions; checks `equal`/`allclose`/`scaled` tolerances and flags `-inf - (-inf)` NaN
     and `.ftz` subnormal hazards.
  4. Candidate Semiring Tile-Loop Invariants & Lean 4 Spec Skeleton Emitter (Section 3, 5.1-5.2):
     Extracts syntactic candidate recurrences over `(+, *)`, `(max, +)`, online-softmax rescaling,
     and address-indexed `(overwrite, _)` ring buffers, and generates TensorLean `Spec.KernelSpec`
     Lean 4 skeletons plus a hygiene-gated bridge for local Lean repositories.

Scope Note: `verify_ptx_kernel` and `verify_triton_kernel` are static/symbolic audits inspired
by TensorLean (arXiv:2612.05654); they are NOT a full machine-checked Lean 4 PTX proof engine.
A `pass` result indicates only that the executed static/symbolic rules reported no violations.
"""

from __future__ import annotations

import ast
from decimal import Decimal, ROUND_CEILING, localcontext
import inspect
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import textwrap
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

from .devices import GPU, GPU_PRESETS, parse_device_spec
from .lean_utils import find_lean_bin

SCOPE_NOTE = (
    "Static and symbolic PTX/Triton audit inspired by TensorLean (arXiv:2612.05654). "
    "Checks listed synchronization happens-before rules, Z3 int32/loop/TMA witnesses, inductive FP "
    "round-off bounds, and candidate semiring tile-loop invariants; it is NOT a full machine-checked "
    "Lean 4 PTX proof. A 'pass' status means the executed rules reported no findings."
)

# ---------------------------------------------------------------------------
# Strict Input Validation, Allowed Architectures & Unified PTX Input Reader
# ---------------------------------------------------------------------------

_ALLOWED_ARCH_MAP: dict[str, str] = {
    "sm70": "sm_70", "sm_70": "sm_70",
    "sm72": "sm_72", "sm_72": "sm_72",
    "sm75": "sm_75", "sm_75": "sm_75",
    "sm80": "sm_80", "sm_80": "sm_80",
    "sm86": "sm_86", "sm_86": "sm_86",
    "sm87": "sm_87", "sm_87": "sm_87",
    "sm89": "sm_89", "sm_89": "sm_89",
    "sm90": "sm_90", "sm_90": "sm_90",
    "sm90a": "sm_90a", "sm_90a": "sm_90a",
    "sm100": "sm_100", "sm_100": "sm_100",
    "sm100a": "sm_100a", "sm_100a": "sm_100a",
    "sm101": "sm_101", "sm_101": "sm_101",
    "sm101a": "sm_101a", "sm_101a": "sm_101a",
    "sm103": "sm_103", "sm_103": "sm_103",
    "sm103a": "sm_103a", "sm_103a": "sm_103a",
    "sm120": "sm_120", "sm_120": "sm_120",
    "sm120a": "sm_120a", "sm_120a": "sm_120a",
}

_FP_FORMAT_PARAMS: dict[str, dict[str, Any]] = {
    "fp64": {
        "u": 2.0**-53, "min_normal": 2.0**-1022, "sub_floor": 2.0**-1074,
        "sub_step_exp": -1074,
        "max_val": 1.7976931348623157e308, "sig_bits": 53, "min_normal_exp": -1022,
    },
    "fp32": {
        "u": 2.0**-24, "min_normal": 2.0**-126, "sub_floor": 2.0**-150,
        "sub_step_exp": -149,
        "max_val": 3.4028234663852886e38, "sig_bits": 24, "min_normal_exp": -126,
    },
    "tf32": {
        "u": 2.0**-11, "min_normal": 2.0**-126, "sub_floor": 2.0**-137,
        "sub_step_exp": -136,
        "max_val": 3.4028234663852886e38, "sig_bits": 11, "min_normal_exp": -126,
    },
    "fp16": {
        "u": 2.0**-11, "min_normal": 2.0**-14, "sub_floor": 2.0**-25,
        "sub_step_exp": -24,
        "max_val": 65504.0, "sig_bits": 11, "min_normal_exp": -14,
    },
    "bf16": {
        "u": 2.0**-8, "min_normal": 2.0**-126, "sub_floor": 2.0**-134,
        "sub_step_exp": -133,
        "max_val": 3.3895313892515355e38, "sig_bits": 8, "min_normal_exp": -126,
    },
    "fp8_e4m3": {
        "u": 2.0**-4, "min_normal": 2.0**-6, "sub_floor": 2.0**-10,
        "sub_step_exp": -9,
        "max_val": 448.0, "sig_bits": 4, "min_normal_exp": -6,
    },
    "fp8_e5m2": {
        "u": 2.0**-3, "min_normal": 2.0**-14, "sub_floor": 2.0**-17,
        "sub_step_exp": -16,
        "max_val": 57344.0, "sig_bits": 3, "min_normal_exp": -14,
    },
    "fp4": {
        "u": 2.0**-2, "min_normal": 1.0, "sub_floor": 0.25,
        "sub_step_exp": -1,
        "max_val": 6.0, "sig_bits": 2, "min_normal_exp": 0,
    },
}

_CANON_DTYPE: dict[str, str] = {
    "f64": "fp64", "fp64": "fp64", "float64": "fp64",
    "f32": "fp32", "fp32": "fp32", "float32": "fp32",
    "tf32": "tf32",
    "f16": "fp16", "fp16": "fp16", "float16": "fp16", "half": "fp16",
    "bf16": "bf16", "bfloat16": "bf16",
    "fp8": "fp8_e4m3", "fp8_e4m3": "fp8_e4m3", "e4m3": "fp8_e4m3", "e4m3fn": "fp8_e4m3",
    "fp8_e5m2": "fp8_e5m2", "e5m2": "fp8_e5m2",
    "fp4": "fp4", "e2m1": "fp4",
}

_MAX_INPUT_BOUND = 1e150
_MAX_REDUCTION_LEN = 10**12
_INT32_MAX = (1 << 31) - 1
_INT32_MIN = -(1 << 31)


def _ensure_json_finite(obj: Any) -> Any:
    """Recursively verify that no float in `obj` is NaN or Inf (strict allow_nan=False)."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite numeric value in ptx_verify output: {obj!r}")
        return obj
    if isinstance(obj, dict):
        return {k: _ensure_json_finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_ensure_json_finite(v) for v in obj]
    if isinstance(obj, tuple):
        return [_ensure_json_finite(v) for v in obj]
    return obj


def _normalize_arch(arch: str | None) -> str | None:
    if arch is None:
        return None
    if not isinstance(arch, str) or not arch.strip():
        raise ValueError(f"arch must be a non-empty string or None, got {arch!r}")
    key = arch.strip().lower()
    if key in _ALLOWED_ARCH_MAP:
        return _ALLOWED_ARCH_MAP[key]
    raise ValueError(
        f"Unsupported or unknown GPU arch {arch!r}; expected one of "
        f"{', '.join(sorted(set(_ALLOWED_ARCH_MAP.values())))}"
    )


def _normalize_fp_dtype(dtype: str, param_name: str = "dtype") -> str:
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError(f"{param_name} must be a non-empty string, got {dtype!r}")
    key = dtype.strip().lower()
    if key not in _CANON_DTYPE:
        raise ValueError(
            f"Unknown {param_name} {dtype!r}; supported: fp64, fp32, tf32, fp16, bf16, fp8, fp8_e4m3, fp8_e5m2, fp4"
        )
    return _CANON_DTYPE[key]


def _validate_positive_int(val: Any, name: str, *, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} exceeds supported upper bound {max_val}, got {val!r}")
    return int(val)


def _validate_input_bound(val: Any, name: str = "input_bound", *, allow_zero: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or (fv < 0.0 if allow_zero else fv <= 0.0):
        cmp_txt = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be finite and {cmp_txt}, got {val!r}")
    if fv > _MAX_INPUT_BOUND:
        raise ValueError(f"{name} exceeds maximum supported magnitude ({_MAX_INPUT_BOUND:g}), got {val!r}")
    return fv


def _validate_spec_tol(spec_tol: dict[str, Any] | None) -> dict[str, Any] | None:
    if spec_tol is None:
        return None
    if not isinstance(spec_tol, dict):
        raise ValueError(f"spec_tol must be a dict or None, got {type(spec_tol).__name__}")

    mode_keys = [k for k in ("mode", "format", "kind") if k in spec_tol]
    if len(mode_keys) > 1:
        raise ValueError(f"conflicting tolerance mode alias keys in spec_tol: {mode_keys}")
    raw_mode = spec_tol[mode_keys[0]] if mode_keys else "allclose"
    if not isinstance(raw_mode, str) or raw_mode.strip().lower() not in ("equal", "allclose", "scaled"):
        raise ValueError(f"spec_tol.mode must be 'equal', 'allclose', or 'scaled', got {raw_mode!r}")
    mode = raw_mode.strip().lower()

    if "scale" in spec_tol and "s" in spec_tol:
        raise ValueError("conflicting tolerance scale alias keys in spec_tol: ['scale', 's']")

    if mode == "equal":
        allowed = set(mode_keys)
    elif mode == "allclose":
        allowed = set(mode_keys) | {"atol", "rtol"}
    else:  # scaled
        allowed = set(mode_keys) | {"tol", "floor", "scale", "s"}

    extra = set(spec_tol.keys()) - allowed
    if extra:
        raise ValueError(f"unsupported or mode-irrelevant spec_tol field(s) for mode={mode!r}: {sorted(extra)}")

    def _num(key: str, default: float) -> float:
        v = spec_tol.get(key, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0:
            raise ValueError(f"spec_tol.{key} must be a finite number >= 0, got {v!r}")
        return float(v)

    if mode == "equal":
        return {"mode": "equal"}
    if mode == "allclose":
        return {"mode": "allclose", "atol": _num("atol", 1e-2), "rtol": _num("rtol", 1e-2)}

    scale_val: float | None = None
    scale_key = "scale" if "scale" in spec_tol else ("s" if "s" in spec_tol else None)
    if scale_key is not None and spec_tol[scale_key] is not None:
        sv = spec_tol[scale_key]
        if isinstance(sv, bool) or not isinstance(sv, (int, float)) or not math.isfinite(float(sv)) or float(sv) < 0.0:
            raise ValueError(f"spec_tol.{scale_key} must be a finite number >= 0, got {sv!r}")
        scale_val = float(sv)
    return {
        "mode": "scaled",
        "tol": _num("tol", 1e-2),
        "floor": _num("floor", 1e-5),
        "scale": scale_val,
    }


def _check_path_chars(path_str: str) -> None:
    if "\x00" in path_str:
        raise ValueError(f"invalid PTX file path (contains NUL): {path_str!r}")
    # Check Windows-illegal path characters; allow drive colon only at index 1 after ASCII letter.
    for idx, ch in enumerate(path_str):
        if ch in '<>"|?*':
            raise ValueError(f"invalid PTX file path (illegal character {ch!r}): {path_str!r}")
        if ch == ":" and not (idx == 1 and path_str[0].isascii() and path_str[0].isalpha()):
            raise ValueError(f"invalid PTX file path (illegal colon): {path_str!r}")


def is_ptx_file_path(ptx_source: str | Path) -> bool:
    """Return True iff `ptx_source` denotes a `.ptx` filesystem path rather than raw PTX source text."""
    if isinstance(ptx_source, Path):
        return True
    if not isinstance(ptx_source, str):
        return False
    stripped = ptx_source.strip()
    if not stripped or "\n" in stripped or "\r" in stripped or "\x00" in stripped:
        return False
    if not stripped.casefold().endswith(".ptx"):
        return False
    # Check existing filesystem path BEFORE syntax heuristics so legal filenames like `safe;copy.ptx` work! (#72 #9)
    try:
        if os.path.isfile(stripped):
            return True
    except OSError:
        pass
    # Raw PTX code on a single line (e.g. `.visible .entry k() { ret; } // from foo.ptx`) is NEVER a file path!
    if any(tok in stripped for tok in ("{", "}", ";", "//", "/*")):
        return False
    if stripped.startswith((".version", ".target", ".entry", ".visible", ".func", ".address_size")):
        return False
    return True


def _read_ptx_source(ptx_source: str | Path) -> tuple[str, str | None]:
    """Unified strict PTX reader. Returns `(ptx_text, source_path_or_none)`."""
    if isinstance(ptx_source, Path):
        p_str = str(ptx_source)
        _check_path_chars(p_str)
        if not ptx_source.is_file():
            raise ValueError(f"PTX file not found: {p_str!r}")
        try:
            text = ptx_source.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"cannot read PTX file {p_str!r}: {exc}") from exc
        if "\x00" in text:
            raise ValueError(f"PTX file {p_str!r} contains NUL bytes")
        return text, p_str

    if not isinstance(ptx_source, str):
        raise ValueError(f"ptx_source must be a str or Path, got {type(ptx_source).__name__}")
    if "\x00" in ptx_source:
        raise ValueError("ptx_source must not contain NUL bytes")

    if is_ptx_file_path(ptx_source):
        stripped = ptx_source.strip()
        _check_path_chars(stripped)
        p = Path(stripped)
        if not p.is_file():
            raise ValueError(f"PTX file not found: {stripped!r}")
        try:
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"cannot read PTX file {stripped!r}: {exc}") from exc
        if "\x00" in text:
            raise ValueError(f"PTX file {stripped!r} contains NUL bytes")
        return text, stripped

    return ptx_source, None


# ---------------------------------------------------------------------------
# PTX Lexer, String-Aware Comment Stripper, Module Scanner & CFG/SCC Builder
# ---------------------------------------------------------------------------

_PTX_DIRECTIVE_RE = re.compile(r"^\s*\.(version|target|address_size)\s+([^\r\n;]+)", re.MULTILINE)
_PTX_IDENT_RE = re.compile(r"^[%$A-Za-z_][%$A-Za-z0-9_]*$")
_PTX_LABEL_RE = re.compile(r"([%$A-Za-z_][%$A-Za-z0-9_]*)\s*:\s*")
_PTX_PRED_RE = re.compile(r"^@(!?)([%$A-Za-z_][%$A-Za-z0-9_]*)\s+")
_PTX_QUAL_TOKENS = frozenset({
    ".param", ".ptr", ".align", ".global", ".shared", ".local", ".const", ".generic",
    ".extern", ".visible", ".weak", ".reg", ".sreg", ".tex", ".surf", ".sampler",
    ".v2", ".v4", ".v8", ".b8", ".b16", ".b32", ".b64", ".b128",
    ".u8", ".u16", ".u32", ".u64", ".s8", ".s16", ".s32", ".s64",
    ".f16", ".f16x2", ".f32", ".f64", ".bf16", ".bf16x2", ".pred",
})
_PTX_TYPE_BYTES: dict[str, int] = {
    "b8": 1, "u8": 1, "s8": 1, "pred": 1,
    "b16": 2, "u16": 2, "s16": 2, "f16": 2, "bf16": 2,
    "b32": 4, "u32": 4, "s32": 4, "f32": 4, "f16x2": 4, "bf16x2": 4,
    "b64": 8, "u64": 8, "s64": 8, "f64": 8,
    "b128": 16,
}
_LINE_DIRECTIVES = frozenset({".loc", ".file", ".section", ".dwarf", ".pragma"})


def _strip_ptx_comments_keep_lines(src: str) -> tuple[str, list[dict[str, Any]]]:
    """String-aware PTX comment stripper preserving line numbers and token separation."""
    out: list[str] = []
    errors: list[dict[str, Any]] = []
    n = len(src)
    i = 0
    line = 1
    while i < n:
        ch = src[i]
        if ch == '"':
            start_ln = line
            out.append(ch)
            i += 1
            closed = False
            while i < n:
                c2 = src[i]
                out.append(c2)
                if c2 == "\n":
                    line += 1
                if c2 == "\\" and i + 1 < n:
                    i += 1
                    out.append(src[i])
                    if src[i] == "\n":
                        line += 1
                    i += 1
                    continue
                i += 1
                if c2 == '"':
                    closed = True
                    break
            if not closed:
                errors.append({
                    "code": "PTX-PARSE-UNTERMINATED-STRING",
                    "kernel": "<module>",
                    "line": start_ln,
                    "message": "Unterminated string literal in PTX source.",
                })
            continue

        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            out.append(" ")
            continue

        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            start_ln = line
            i += 2
            closed = False
            saw_nl = False
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    i += 2
                    closed = True
                    break
                if src[i] == "\n":
                    out.append("\n")
                    line += 1
                    saw_nl = True
                i += 1
            if not saw_nl:
                out.append(" ")
            if not closed:
                errors.append({
                    "code": "PTX-PARSE-UNTERMINATED-COMMENT",
                    "kernel": "<module>",
                    "line": start_ln,
                    "message": "Unterminated block comment '/*' in PTX source.",
                })
            continue

        out.append(ch)
        if ch == "\n":
            line += 1
        i += 1
    return "".join(out), errors


def _decode_ptx_float_literal(tok: str) -> float | None:
    """Decode PTX float literal (`0fXXXXXXXX`, `0dXXXXXXXXXXXXXXXX`, or decimal float)."""
    s = tok.strip()
    if not s:
        return None
    if re.fullmatch(r"0[fF][0-9a-fA-F]{8}", s):
        raw = bytes.fromhex(s[2:])
        return float(struct.unpack(">f", raw)[0])
    if re.fullmatch(r"0[dD][0-9a-fA-F]{16}", s):
        raw = bytes.fromhex(s[2:])
        return float(struct.unpack(">d", raw)[0])
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?\d+[eE][+-]?\d+", s):
        try:
            return float(s)
        except ValueError:
            return None
    return None


def _decode_ptx_int_literal(tok: str) -> int | None:
    s = tok.strip()
    if not s:
        return None
    if re.fullmatch(r"[+-]?0[xX][0-9a-fA-F]+[uU]?", s):
        try:
            return int(s.rstrip("uU"), 16)
        except ValueError:
            return None
    if re.fullmatch(r"[+-]?\d+[uU]?", s):
        try:
            return int(s.rstrip("uU"), 10)
        except ValueError:
            return None
    return None


def _split_top_level_commas_strict(text: str) -> tuple[list[str], bool, bool]:
    """Split operand list on top-level commas; returns `(parts, delimiters_balanced, has_empty_operand)`."""
    parts: list[str] = []
    buf: list[str] = []
    stack: list[str] = []
    match_close = {"(": ")", "[": "]", "{": "}"}
    in_str = False
    balanced = True
    has_empty = False
    saw_comma = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                i += 1
                buf.append(text[i])
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            buf.append(ch)
        elif ch in "([{":
            stack.append(match_close[ch])
            buf.append(ch)
        elif ch in ")]}":
            if stack and stack[-1] == ch:
                stack.pop()
            else:
                balanced = False
            buf.append(ch)
        elif ch == "," and not stack:
            saw_comma = True
            item = "".join(buf).strip()
            if not item:
                has_empty = True
            else:
                parts.append(item)
            buf = []
        else:
            buf.append(ch)
        i += 1
    if stack or in_str:
        balanced = False
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    elif saw_comma:
        has_empty = True
    return parts, balanced, has_empty


def _split_top_level_commas(text: str) -> tuple[list[str], bool]:
    parts, balanced, _ = _split_top_level_commas_strict(text)
    return parts, balanced


def _parse_param_list(param_str: str) -> list[dict[str, Any]]:
    """Parse PTX `.entry`/`.func` parameter list without confusing `.ptr`/space qualifiers for names."""
    params: list[dict[str, Any]] = []
    parts, _ = _split_top_level_commas(param_str)
    for raw in parts:
        toks = raw.split()
        if not toks:
            continue
        ptype = "u64"
        ptr_space: str | None = None
        align: int | None = None
        name: str | None = None
        idx = 0
        while idx < len(toks):
            t = toks[idx]
            tl = t.lower()
            if tl == ".align" and idx + 1 < len(toks):
                align = _decode_ptx_int_literal(toks[idx + 1])
                idx += 2
                continue
            if tl in (".global", ".shared", ".local", ".const", ".generic"):
                ptr_space = tl.lstrip(".")
                idx += 1
                continue
            if tl in _PTX_QUAL_TOKENS:
                base = tl.lstrip(".")
                if base in _PTX_TYPE_BYTES:
                    ptype = base
                idx += 1
                continue
            if tl.startswith("."):
                # Unknown dot-qualifier (e.g. .param::entry)
                idx += 1
                continue
            # Identifier (possibly array declarator like `arr[4]`)
            cand = t.split("[", 1)[0].strip()
            if cand:
                name = cand
            idx += 1
        if name:
            params.append({
                "name": name,
                "type": ptype,
                "ptr_space": ptr_space,
                "align": align,
            })
    return params


def _parse_shared_decl(stmt: str, line: int, *, scope_id: int = 0) -> list[dict[str, Any]]:
    """Parse `.shared` / `.extern .shared` / `.visible .shared` declaration(s) into structured records."""
    s = stmt.strip().rstrip(";").strip()
    if not s:
        return []
    toks = s.split()
    has_shared = any(t.lower() == ".shared" or t.lower().startswith(".shared::") for t in toks)
    if not has_shared:
        return []
    is_extern = any(t.lower() == ".extern" for t in toks)
    align = 1
    elem_type = "b8"
    vec_mult = 1
    decl_start_idx = 0
    idx = 0
    while idx < len(toks):
        t = toks[idx]
        tl = t.lower()
        if tl == ".align" and idx + 1 < len(toks):
            av = _decode_ptx_int_literal(toks[idx + 1])
            if av is not None and av > 0:
                align = av
            idx += 2
            decl_start_idx = idx
            continue
        if tl in (".v2", ".v4", ".v8"):
            vec_mult = int(tl[2:])
            idx += 1
            decl_start_idx = idx
            continue
        if tl.startswith("."):
            base = tl.lstrip(".")
            if base in _PTX_TYPE_BYTES:
                elem_type = base
            idx += 1
            decl_start_idx = idx
            continue
        break

    rest = " ".join(toks[decl_start_idx:]).strip()
    if not rest:
        return []
    elem_sz = _PTX_TYPE_BYTES.get(elem_type, 1) * vec_mult
    items, _ = _split_top_level_commas(rest)
    decls: list[dict[str, Any]] = []
    for item in items:
        # Strip optional `= { ... }` initializer
        lhs = item.split("=", 1)[0].strip()
        m = re.match(r"^([%$A-Za-z_][%$A-Za-z0-9_]*)\s*(?:\[\s*([^\]]*)\s*\])?", lhs)
        if not m:
            continue
        name = m.group(1)
        arr_txt = m.group(2)
        if arr_txt is None:
            count: int | None = 1
            size_bytes: int | None = elem_sz
        elif arr_txt.strip() == "":
            # Dynamic / unsized extern shared array: preserve unknown extent!
            count = None
            size_bytes = None
        else:
            cv = _decode_ptx_int_literal(arr_txt.strip())
            count = cv if (cv is not None and cv >= 0) else None
            size_bytes = (count * elem_sz) if count is not None else None
        decls.append({
            "name": name,
            "type": elem_type,
            "align": align,
            "count": count,
            "elem_bytes": elem_sz,
            "size_bytes": size_bytes,
            "is_extern": is_extern,
            "scope_id": scope_id,
            "line": line,
        })
    return decls


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    return pos


def _line_at(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _find_balanced_delim(text: str, start: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching `close_ch` for `text[start] == open_ch`, or -1 if unterminated."""
    n = len(text)
    depth = 0
    in_str = False
    i = start
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _parse_launch_dims_from_directives(
    dir_text: str,
) -> tuple[int | None, tuple[int, int, int] | None, int | None, tuple[int, int, int] | None]:
    """Return `(maxntid_total, launch_dims, reqntid_total, req_dims)` distinguishing exact `.reqntid` from `.maxntid`."""
    m_req = re.search(r"\.reqntid\s+(\d+)(?:\s*,\s*(\d+)(?:\s*,\s*(\d+))?)?", dir_text)
    m_max = re.search(r"\.maxntid\s+(\d+)(?:\s*,\s*(\d+)(?:\s*,\s*(\d+))?)?", dir_text)
    req_total: int | None = None
    req_dims: tuple[int, int, int] | None = None
    if m_req:
        rx = max(1, int(m_req.group(1)))
        ry = max(1, int(m_req.group(2))) if m_req.group(2) else 1
        rz = max(1, int(m_req.group(3))) if m_req.group(3) else 1
        req_total = rx * ry * rz
        req_dims = (rx, ry, rz)
    max_total: int | None = None
    max_dims: tuple[int, int, int] | None = None
    if m_max:
        mx = max(1, int(m_max.group(1)))
        my = max(1, int(m_max.group(2))) if m_max.group(2) else 1
        mz = max(1, int(m_max.group(3))) if m_max.group(3) else 1
        max_total = mx * my * mz
        max_dims = (mx, my, mz)
    eff_total = req_total if req_total is not None else max_total
    eff_dims = req_dims if req_dims is not None else max_dims
    return eff_total, eff_dims, req_total, req_dims


def _parse_maxntid_from_directives(dir_text: str) -> int | None:
    total, _, _, _ = _parse_launch_dims_from_directives(dir_text)
    return total


def _scan_module_toplevel(cleaned: str) -> dict[str, Any]:
    """Brace-balanced top-level PTX module scanner extracting `.entry`, `.func`, and module `.shared`."""
    n = len(cleaned)
    i = 0
    version: str | None = None
    target: str | None = None
    address_size: int | None = None
    shared_globals: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    functions: list[dict[str, Any]] = []
    parse_errors: list[dict[str, Any]] = []

    def _read_word(pos: int) -> tuple[str, int]:
        j = pos
        while j < n and (cleaned[j].isalnum() or cleaned[j] in "._%$"):
            j += 1
        return cleaned[pos:j], j

    while i < n:
        i = _skip_ws(cleaned, i)
        if i >= n:
            break
        stmt_start = i
        stmt_line = _line_at(cleaned, stmt_start)

        # Skip stray semicolons
        if cleaned[i] == ";":
            i += 1
            continue

        # Unexpected stray closing brace at top-level
        if cleaned[i] == "}":
            parse_errors.append({
                "code": "PTX-PARSE-UNMATCHED-BRACE",
                "kernel": "<module>",
                "line": stmt_line,
                "message": "Unexpected '}' at top level.",
            })
            i += 1
            continue

        # Scan leading linkage qualifiers (.visible, .weak, .extern)
        linkages: list[str] = []
        scan_pos = i
        while True:
            scan_pos = _skip_ws(cleaned, scan_pos)
            w, next_pos = _read_word(scan_pos)
            if w.lower() in (".visible", ".weak", ".extern"):
                linkages.append(w.lower())
                scan_pos = next_pos
                continue
            break

        kw, kw_end = _read_word(scan_pos)
        kw_low = kw.lower()

        if kw_low in (".entry", ".func"):
            is_entry = kw_low == ".entry"
            cur = _skip_ws(cleaned, kw_end)
            ret_params_str = ""
            # Optional return parameter tuple for `.func (.param .b32 r) name (...)`
            if not is_entry and cur < n and cleaned[cur] == "(":
                rp_end = _find_balanced_delim(cleaned, cur, "(", ")")
                if rp_end < 0:
                    parse_errors.append({
                        "code": "PTX-PARSE-UNTERMINATED-HEADER",
                        "kernel": "<anonymous_func>",
                        "line": stmt_line,
                        "message": "Unterminated return parameter list in .func declaration.",
                    })
                    break
                ret_params_str = cleaned[cur + 1 : rp_end]
                cur = _skip_ws(cleaned, rp_end + 1)

            name, cur = _read_word(cur)
            if not name or name.startswith("."):
                parse_errors.append({
                    "code": "PTX-PARSE-BAD-HEADER",
                    "kernel": "<unknown>",
                    "line": stmt_line,
                    "message": f"Expected identifier after {kw} at line {stmt_line}.",
                })
                # Advance to next semicolon or brace to recover
                while cur < n and cleaned[cur] not in ";{":
                    cur += 1
                i = cur + 1
                continue

            cur = _skip_ws(cleaned, cur)
            param_str = ""
            if cur < n and cleaned[cur] == "(":
                p_end = _find_balanced_delim(cleaned, cur, "(", ")")
                if p_end < 0:
                    parse_errors.append({
                        "code": "PTX-PARSE-UNTERMINATED-HEADER",
                        "kernel": name,
                        "line": stmt_line,
                        "message": f"Unterminated parameter list for {kw} '{name}'.",
                    })
                    break
                param_str = cleaned[cur + 1 : p_end]
                cur = p_end + 1

            # Collect optional multi-line performance directives (.maxntid, .reqntid, .maxnreg, etc.) until `{` or `;`
            # Reject a new `.entry` / `.func` encountered before `{` so incomplete headers never swallow the next kernel! (#61 #7)
            dir_start = cur
            in_str = False
            found_term = ""
            aborted_at_next_def: int | None = None
            while cur < n:
                ch = cleaned[cur]
                if in_str:
                    if ch == "\\" and cur + 1 < n:
                        cur += 2
                        continue
                    if ch == '"':
                        in_str = False
                    cur += 1
                    continue
                if ch == '"':
                    in_str = True
                    cur += 1
                    continue
                if ch == ".":
                    w_ahead, _ = _read_word(cur)
                    if w_ahead.lower() in (".entry", ".func", ".visible", ".weak", ".extern"):
                        aborted_at_next_def = cur
                        break
                if ch == "{":
                    found_term = "{"
                    break
                if ch == ";":
                    found_term = ";"
                    break
                cur += 1

            dir_text = cleaned[dir_start:cur].strip()
            if aborted_at_next_def is not None:
                parse_errors.append({
                    "code": "PTX-PARSE-UNTERMINATED",
                    "kernel": name,
                    "line": stmt_line,
                    "message": f"Incomplete {kw} '{name}' header before next top-level definition (missing '{{' or ';').",
                })
                i = aborted_at_next_def
                continue

            if found_term == ";":
                # Forward declaration without body (e.g. `.extern .func foo(...);`)
                if not is_entry:
                    functions.append({
                        "name": name,
                        "line": stmt_line,
                        "params": _parse_param_list(param_str),
                        "ret_params": _parse_param_list(ret_params_str),
                        "body": None,
                        "body_start_line": stmt_line,
                        "is_declaration": True,
                        "linkages": linkages,
                    })
                i = cur + 1
                continue

            if found_term != "{":
                parse_errors.append({
                    "code": "PTX-PARSE-UNTERMINATED",
                    "kernel": name,
                    "line": stmt_line,
                    "message": f"Unterminated {kw} '{name}' header (missing '{{').",
                })
                break

            body_end = _find_balanced_delim(cleaned, cur, "{", "}")
            if body_end < 0:
                parse_errors.append({
                    "code": "PTX-PARSE-UNTERMINATED",
                    "kernel": name,
                    "line": stmt_line,
                    "message": f"Unterminated {kw} '{name}' body (missing closing '}}').",
                })
                break

            body_text = cleaned[cur + 1 : body_end]
            body_start_line = _line_at(cleaned, cur + 1)
            maxntid_val, launch_dims_val, reqntid_val, req_dims_val = _parse_launch_dims_from_directives(dir_text)
            rec = {
                "name": name,
                "line": stmt_line,
                "params": _parse_param_list(param_str),
                "ret_params": _parse_param_list(ret_params_str) if not is_entry else [],
                "maxntid": maxntid_val,
                "launch_dims": launch_dims_val,
                "reqntid": reqntid_val,
                "req_dims": req_dims_val,
                "directives": dir_text,
                "body": body_text,
                "body_start_line": body_start_line,
                "is_declaration": False,
                "linkages": linkages,
            }
            if is_entry:
                entries.append(rec)
            else:
                functions.append(rec)
            i = body_end + 1
            continue

        # Token-bounded module header directives (`.version X.Y`, `.target sm_XX[, opt]`, `.address_size N`):
        # NEVER swallow subsequent single-line `.entry` definitions! (#64 #12)
        if kw_low in (".version", ".target", ".address_size"):
            cur = _skip_ws(cleaned, kw_end)
            tok, cur = _read_word(cur)
            if kw_low == ".version" and tok:
                version = tok
            elif kw_low == ".target" and tok:
                target = tok
                # Consume optional comma-separated target options (e.g. `, texmode_independent`)
                while True:
                    c2 = _skip_ws(cleaned, cur)
                    if c2 < n and cleaned[c2] == ",":
                        c2 = _skip_ws(cleaned, c2 + 1)
                        _, cur = _read_word(c2)
                    else:
                        break
            elif kw_low == ".address_size" and tok:
                av = _decode_ptx_int_literal(tok)
                if av is not None:
                    address_size = av
            c_semi = _skip_ws(cleaned, cur)
            if c_semi < n and cleaned[c_semi] == ";":
                cur = c_semi + 1
            i = cur
            continue

        # Token-bounded `.file <idx> "<filename>" [, <ts>, <sz>] [;]` directive:
        # NEVER consume to `\n` so `.file 1 "a;b.cu" .entry bad()` parses `bad` cleanly! (#73 #8)
        if kw_low == ".file":
            cur = _skip_ws(cleaned, kw_end)
            _, cur = _read_word(cur)  # file index
            cur = _skip_ws(cleaned, cur)
            if cur < n and cleaned[cur] == '"':
                cur += 1
                while cur < n:
                    if cleaned[cur] == "\\" and cur + 1 < n:
                        cur += 2
                        continue
                    if cleaned[cur] == '"':
                        cur += 1
                        break
                    cur += 1
            while True:
                c2 = _skip_ws(cleaned, cur)
                if c2 < n and cleaned[c2] == ",":
                    c2 = _skip_ws(cleaned, c2 + 1)
                    if c2 < n and cleaned[c2] == '"':
                        c2 += 1
                        while c2 < n:
                            if cleaned[c2] == "\\" and c2 + 1 < n:
                                c2 += 2
                                continue
                            if cleaned[c2] == '"':
                                c2 += 1
                                break
                            c2 += 1
                        cur = c2
                    else:
                        _, cur = _read_word(c2)
                else:
                    break
            c_semi = _skip_ws(cleaned, cur)
            if c_semi < n and cleaned[c_semi] == ";":
                cur = c_semi + 1
            i = cur
            continue

        # Quote-aware directives (`.loc`, `.section`, `.pragma`): stop before any top-level `.entry`/`.func`!
        if kw_low in (".loc", ".section", ".pragma"):
            cur = kw_end
            in_str = False
            while cur < n:
                ch = cleaned[cur]
                if in_str:
                    if ch == "\\" and cur + 1 < n:
                        cur += 2
                        continue
                    if ch == '"':
                        in_str = False
                    cur += 1
                    continue
                if ch == '"':
                    in_str = True
                    cur += 1
                    continue
                if kw_low == ".section" and ch == "{":
                    sec_end = _find_balanced_delim(cleaned, cur, "{", "}")
                    if sec_end < 0:
                        parse_errors.append({
                            "code": "PTX-PARSE-UNTERMINATED",
                            "kernel": "<module>",
                            "line": stmt_line,
                            "message": "Unterminated .section block (missing '}').",
                        })
                        cur = n
                    else:
                        cur = sec_end + 1
                    break
                if ch == ".":
                    w_ahead, _ = _read_word(cur)
                    if w_ahead.lower() in (".entry", ".func", ".visible", ".weak", ".extern"):
                        break
                if ch == "\n":
                    cur += 1
                    break
                if ch == ";":
                    cur += 1
                    break
                cur += 1
            i = cur
            continue

        # Orphan top-level `{...}` block without an owning `.entry`/`.func`/`.section` must fail closed! (#73 #8)
        if cleaned[stmt_start] == "{":
            b_end = _find_balanced_delim(cleaned, stmt_start, "{", "}")
            parse_errors.append({
                "code": "PTX-PARSE-ORPHAN-BODY",
                "kernel": "<module>",
                "line": stmt_line,
                "message": "Unclaimed top-level '{...}' body without owning .entry/.func header.",
            })
            if b_end < 0:
                break
            i = b_end + 1
            continue

        # General module-level statement (terminated by `;` or initializer `{...}`, e.g. `.shared`, `.global`, `.const`)
        cur = stmt_start
        in_str = False
        brace_depth = 0
        orphan_handled = False
        while cur < n:
            ch = cleaned[cur]
            if in_str:
                if ch == "\\" and cur + 1 < n:
                    cur += 2
                    continue
                if ch == '"':
                    in_str = False
                cur += 1
                continue
            if ch == '"':
                in_str = True
            elif ch == "." and brace_depth == 0 and cur > stmt_start:
                w_ahead, _ = _read_word(cur)
                if w_ahead.lower() in (".entry", ".func", ".visible", ".weak", ".extern"):
                    break
            elif ch == "{":
                if brace_depth == 0 and "=" not in cleaned[stmt_start:cur]:
                    b_end = _find_balanced_delim(cleaned, cur, "{", "}")
                    parse_errors.append({
                        "code": "PTX-PARSE-ORPHAN-BODY",
                        "kernel": "<module>",
                        "line": _line_at(cleaned, cur),
                        "message": "Unclaimed top-level '{...}' body not preceded by variable initializer '='.",
                    })
                    cur = (b_end + 1) if b_end >= 0 else n
                    orphan_handled = True
                    break
                brace_depth += 1
            elif ch == "}":
                brace_depth = max(0, brace_depth - 1)
            elif ch == ";" and brace_depth == 0:
                cur += 1
                break
            cur += 1
        if not orphan_handled:
            raw_stmt = cleaned[stmt_start:cur].strip()
            if ".shared" in raw_stmt.lower():
                shared_globals.extend(_parse_shared_decl(raw_stmt, stmt_line, scope_id=0))
        i = cur

    return {
        "version": version,
        "target": target,
        "address_size": address_size,
        "shared_globals": shared_globals,
        "entries": entries,
        "functions": functions,
        "parse_errors": parse_errors,
    }


def _classify_ptx_instruction(opcode: str) -> str:
    op = opcode.lower()
    if op == "ret" or op.startswith("ret."):
        return "ret"
    if op == "exit" or op.startswith("exit."):
        return "exit"
    if op == "bra" or op.startswith("bra."):
        return "branch"
    if op.startswith("brx."):
        return "branch_indirect"
    if op == "call" or op.startswith("call."):
        return "call"
    if op.startswith("elect.sync"):
        return "elect"
    if op.startswith("vote."):
        return "vote"
    if op.startswith("mbarrier.init"):
        return "mbar_init"
    if op.startswith("mbarrier.inval"):
        return "mbar_inval"
    if op.startswith("mbarrier.arrive.expect_tx") or op.startswith("mbarrier.expect_tx"):
        return "mbar_expect_tx"
    if op.startswith("mbarrier.arrive"):
        return "mbar_arrive"
    if op.startswith("mbarrier.try_wait"):
        return "mbar_try_wait"
    if op.startswith("mbarrier.test_wait"):
        return "mbar_test_wait"
    if op.startswith("barrier.cluster.arrive"):
        return "cluster_arrive"
    if op.startswith("barrier.cluster.wait"):
        return "cluster_wait"
    if op.startswith("bar.warp.sync"):
        return "bar_warp_sync"
    if op.startswith("bar.sync") or op.startswith("barrier.sync"):
        return "bar_sync"
    if op.startswith("bar.arrive") or op.startswith("barrier.arrive"):
        return "bar_arrive"
    if op.startswith("fence.proxy.async"):
        return "fence_proxy_async"
    if op.startswith("fence.mbarrier_init"):
        return "fence_mbar_init"
    if op.startswith("fence.") or op.startswith("membar."):
        return "membar"
    if op.startswith("tcgen05.wait::ld"):
        return "tcgen_wait_ld"
    if op.startswith("tcgen05.wait::st"):
        return "tcgen_wait_st"
    if op.startswith("tcgen05.ld"):
        return "tcgen_ld"
    if op.startswith("tcgen05.st"):
        return "tcgen_st"
    if op.startswith("tcgen05.mma"):
        return "tcgen_mma"
    if op.startswith("tcgen05.commit"):
        return "tcgen_commit"
    if op.startswith("wgmma.mma_async"):
        return "wgmma_mma"
    if op.startswith("wgmma.commit_group"):
        return "wgmma_commit"
    if op.startswith("wgmma.wait_group"):
        return "wgmma_wait"
    if op.startswith("wgmma.fence"):
        return "wgmma_fence"
    if op.startswith("st.bulk"):
        return "st_bulk"
    if op.startswith("cp.async.bulk"):
        if ".global.shared" in op or ".global.cluster" in op:
            return "tma_store"
        return "tma_load"
    if op.startswith("cp.async.commit_group"):
        return "cp_async_commit"
    if op.startswith("cp.async.wait_group") or op.startswith("cp.async.wait_all"):
        return "cp_async_wait"
    if op.startswith("cp.async.mbarrier.arrive"):
        return "cp_async_mbar_arrive"
    if op.startswith("cp.async"):
        return "cp_async"
    if op.startswith("atom.") or op.startswith("red."):
        return "atomic"
    # Match `.shared` anywhere in ld/st modifiers (e.g. `st.volatile.shared.u32`, `ld.acquire.cta.shared::cta.b32`)
    if op.startswith("ld."):
        if ".shared" in op:
            return "ld_shared"
        if ".global" in op:
            return "ld_global"
        if ".param" in op:
            return "ld_param"
        return "ld_generic"
    if op.startswith("st."):
        if ".shared" in op:
            return "st_shared"
        if ".global" in op:
            return "st_global"
        return "st_generic"
    if op.startswith("testp."):
        return "fp_testp"
    if op.startswith("selp."):
        return "selp"
    if op.startswith("setp."):
        return "setp"
    if op.startswith("cvt."):
        return "cvt"
    if op.startswith("cvta."):
        return "cvta"
    if op.startswith("mov."):
        return "mov"
    if op.startswith(("ex2.approx", "rcp.approx", "rsqrt.approx", "sqrt.approx", "lg2.approx", "sin.approx", "cos.approx", "tanh.approx")):
        return "fp_approx"
    if op.startswith("fma.") or op.startswith("mad.f") or op.startswith("mad.rn.f"):
        return "fp_fma"
    if op.startswith("max.") and (".f16" in op or ".f32" in op or ".f64" in op or ".bf16" in op):
        return "fp_max"
    if op.startswith("min.") and (".f16" in op or ".f32" in op or ".f64" in op or ".bf16" in op):
        return "fp_min"
    if op.startswith("sub.") and (".f16" in op or ".f32" in op or ".f64" in op or ".bf16" in op):
        return "fp_sub"
    if op.startswith("add.") and (".f16" in op or ".f32" in op or ".f64" in op or ".bf16" in op):
        return "fp_add"
    if op.startswith("mul.") and (".f16" in op or ".f32" in op or ".f64" in op or ".bf16" in op):
        return "fp_mul"
    if op.startswith("div.") and (".f16" in op or ".f32" in op or ".f64" in op or ".bf16" in op):
        return "fp_div"
    if op.startswith("rcp.") and (".f32" in op or ".f64" in op):
        return "fp_rcp"
    if op.startswith("sqrt.") and (".f32" in op or ".f64" in op):
        return "fp_sqrt"
    if op.startswith(("mul.lo.s32", "mul.lo.u32", "mad.lo.s32", "mad.lo.u32", "mul.wide.s32")):
        return "int32_mul"
    if op.startswith(("add.s32", "add.u32", "sub.s32", "sub.u32")):
        return "int32_add"
    if op.startswith(("shl.", "shr.", "and.", "or.", "xor.")):
        return "bitop"
    if op.startswith(("add.s64", "add.u64", "sub.s64", "sub.u64", "mad.lo.s64", "mad.lo.u64", "mul.lo.s64", "mul.lo.u64")):
        return "int64_arith"
    return "other"


def _tokenize_entry_body(
    body: str,
    start_line: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, list[str]], list[dict[str, Any]]]:
    """Tokenize a `.entry`/`.func` body preserving exact per-opcode line numbers, scopes, labels & branchtargets."""
    insns: list[dict[str, Any]] = []
    local_shared: list[dict[str, Any]] = []
    regs: list[dict[str, Any]] = []
    branchtargets: dict[str, list[str]] = {}
    lex_errors: list[dict[str, Any]] = []

    n = len(body)
    i = 0
    line = start_line
    scope_counter = 1
    scope_stack: list[int] = [1]
    # Per-lexical-scope alpha-renaming maps so shadowed `.reg`/`.shared` in `{ ... }` NEVER alias outer names! (PTX-20, #61 #7)
    scope_reg_maps: list[dict[str, str]] = [{}]
    scope_sh_maps: list[dict[str, str]] = [{}]
    pending_labels: list[tuple[str, int]] = []

    def _active_remap() -> dict[str, str]:
        merged: dict[str, str] = {}
        for d in scope_sh_maps:
            merged.update(d)
        for d in scope_reg_maps:
            merged.update(d)
        return merged

    def _apply_ident_remap(expr: str, remap: dict[str, str]) -> str:
        if not remap:
            return expr
        def _rep(m: re.Match[str]) -> str:
            tok = m.group(0)
            return remap.get(tok, tok)
        return re.sub(r"(?<![A-Za-z0-9_%$])[%$A-Za-z_][%$A-Za-z0-9_]*(?![A-Za-z0-9_%$])", _rep, expr)

    def _adv_to(pos: int) -> None:
        nonlocal i, line
        line += body.count("\n", i, pos)
        i = pos

    while i < n:
        # Skip whitespace
        while i < n and body[i].isspace():
            if body[i] == "\n":
                line += 1
            i += 1
        if i >= n:
            break

        ch = body[i]
        if ch == "{":
            scope_counter += 1
            scope_stack.append(scope_counter)
            scope_reg_maps.append({})
            scope_sh_maps.append({})
            i += 1
            continue
        if ch == "}":
            if len(scope_stack) > 1:
                scope_stack.pop()
                scope_reg_maps.pop()
                scope_sh_maps.pop()
            else:
                lex_errors.append({
                    "code": "PTX-PARSE-UNMATCHED-BRACE",
                    "line": line,
                    "message": "Unmatched '}' inside kernel body.",
                })
            i += 1
            continue
        if ch == ";":
            i += 1
            continue

        # Check for label `NAME:` (must not start with `.` or `@`)
        if ch not in ".@":
            m_lbl = _PTX_LABEL_RE.match(body, i)
            if m_lbl:
                pending_labels.append((m_lbl.group(1), line))
                _adv_to(m_lbl.end())
                continue

        # Line-oriented directives (.loc, .file, .section, .dwarf, .pragma) terminate at `\n` or `;`
        tok_start = i
        tok_line = line
        if ch == ".":
            m_dir = re.match(r"\.[A-Za-z_][A-Za-z0-9_]*", body[i:])
            if m_dir and m_dir.group(0).lower() in _LINE_DIRECTIVES:
                # Advance to `\n` or `;` (whichever comes first)
                j = i + len(m_dir.group(0))
                in_str = False
                while j < n:
                    cj = body[j]
                    if in_str:
                        if cj == "\\" and j + 1 < n:
                            j += 2
                            continue
                        if cj == '"':
                            in_str = False
                        j += 1
                        continue
                    if cj == '"':
                        in_str = True
                    elif cj == "\n":
                        break
                    elif cj == ";":
                        j += 1
                        break
                    j += 1
                _adv_to(j)
                continue

        # Read regular statement up to `;` (respecting strings and `{...}` register tuples!)
        j = i
        in_str = False
        delim_depth = 0
        found_semi = False
        while j < n:
            cj = body[j]
            if in_str:
                if cj == "\\" and j + 1 < n:
                    j += 2
                    continue
                if cj == '"':
                    in_str = False
                j += 1
                continue
            if cj == '"':
                in_str = True
            elif cj in "([{":
                delim_depth += 1
            elif cj in ")]}":
                if delim_depth > 0:
                    delim_depth -= 1
                elif cj == "}":
                    # Block closing brace before statement ended
                    break
            elif cj == ";" and delim_depth == 0:
                found_semi = True
                break
            j += 1

        raw_stmt = " ".join(body[tok_start:j].split()).strip()
        _adv_to(j + (1 if found_semi else 0))

        if not raw_stmt:
            continue
        if not found_semi:
            lex_errors.append({
                "code": "PTX-PARSE-MISSING-SEMI",
                "line": tok_line,
                "message": f"Unterminated statement (missing ';'): {raw_stmt[:60]!r}",
            })

        cur_scope = scope_stack[-1]

        # Directives inside body
        if raw_stmt.startswith("."):
            low_stmt = raw_stmt.lower()
            if low_stmt.startswith(".branchtargets"):
                rest_bt = raw_stmt[len(".branchtargets"):].strip()
                targets = [t.strip() for t in rest_bt.split(",") if t.strip()]
                if pending_labels:
                    bt_name = pending_labels[-1][0]
                    branchtargets[bt_name] = targets
                    pending_labels = pending_labels[:-1]
                continue
            if ".shared" in low_stmt:
                sh_decls = _parse_shared_decl(raw_stmt, tok_line, scope_id=cur_scope)
                for sd in sh_decls:
                    if cur_scope > 1:
                        orig_n = sd["name"]
                        scoped_n = f"__sc{cur_scope}_{orig_n}"
                        scope_sh_maps[-1][orig_n] = scoped_n
                        sd["name"] = scoped_n
                    local_shared.append(sd)
                continue
            if low_stmt.startswith(".reg"):
                m_reg = re.match(r"^\.reg\s+(?:\.v\d+\s+)?\.([A-Za-z0-9_]+)\s+(.+)$", raw_stmt, re.IGNORECASE)
                if m_reg:
                    decl_str = m_reg.group(2).strip()
                    regs.append({
                        "type": m_reg.group(1),
                        "decl": decl_str,
                        "scope_id": cur_scope,
                        "line": tok_line,
                    })
                    if cur_scope > 1:
                        # Alpha-rename inner-block `.reg` names (`%l`, `%r<4>`, etc.) so they never shadow/corrupt outer regs!
                        for d_item in decl_str.split(","):
                            d_tok = d_item.strip()
                            m_vec = re.match(r"^([%$A-Za-z_][%$A-Za-z0-9_]*)<(\d+)>$", d_tok)
                            if m_vec:
                                base_r, cnt_r = m_vec.group(1), int(m_vec.group(2))
                                for ri in range(min(cnt_r, 64)):
                                    rn = f"{base_r}{ri}"
                                    scope_reg_maps[-1][rn] = f"%__sc{cur_scope}_{rn.lstrip('%')}"
                            elif _PTX_IDENT_RE.match(d_tok):
                                scope_reg_maps[-1][d_tok] = f"%__sc{cur_scope}_{d_tok.lstrip('%')}"
                continue
            # Other body directives (.param, .local, .const, .align, etc.)
            continue

        # Executable instruction: parse optional `@p` / `@!p` / `@%p0` / `@!%p0` predicate
        pred_reg: str | None = None
        pred_neg = False
        work = raw_stmt
        m_pred = _PTX_PRED_RE.match(work)
        if m_pred:
            pred_neg = m_pred.group(1) == "!"
            pred_reg = m_pred.group(2)
            work = work[m_pred.end():].strip()
        elif re.fullmatch(r"@!?[%$A-Za-z_][%$A-Za-z0-9_]*", work):
            # Standalone predicate `@%p;` with missing opcode -> explicit lexical error! (#61 P1)
            lex_errors.append({
                "code": "PTX-PARSE-MISSING-OPCODE",
                "line": tok_line,
                "message": f"Predicate without opcode: {raw_stmt!r}",
            })
            continue

        parts_ws = work.split(None, 1)
        if not parts_ws:
            if pred_reg is not None:
                lex_errors.append({
                    "code": "PTX-PARSE-MISSING-OPCODE",
                    "line": tok_line,
                    "message": f"Predicate without opcode: {raw_stmt!r}",
                })
            continue
        opcode = parts_ws[0]
        rest = parts_ws[1].strip() if len(parts_ws) > 1 else ""
        operands, balanced, has_empty = _split_top_level_commas_strict(rest) if rest else ([], True, False)
        if not balanced:
            lex_errors.append({
                "code": "PTX-PARSE-UNBALANCED-DELIM",
                "line": tok_line,
                "message": f"Unbalanced delimiter in instruction: {raw_stmt[:80]!r}",
            })
        if has_empty:
            lex_errors.append({
                "code": "PTX-PARSE-EMPTY-OPERAND",
                "line": tok_line,
                "message": f"Missing/empty operand in instruction: {raw_stmt[:80]!r}",
            })

        remap = _active_remap()
        if remap:
            if pred_reg is not None:
                pred_reg = remap.get(pred_reg, pred_reg)
            operands = [_apply_ident_remap(o, remap) for o in operands]

        insns.append({
            "idx": len(insns),
            "line": tok_line,
            "scope_id": cur_scope,
            "labels": [lbl for lbl, _ in pending_labels],
            "label_lines": {lbl: ln for lbl, ln in pending_labels},
            "pred": pred_reg,
            "pred_neg": pred_neg,
            "opcode": opcode,
            "family": _classify_ptx_instruction(opcode),
            "operands": operands,
            "raw": raw_stmt,
            "inlined_from": None,
        })
        pending_labels = []

    if pending_labels:
        # Trailing label before `}` -> attach a synthetic nop/exit anchor so branches targeting it resolve!
        insns.append({
            "idx": len(insns),
            "line": pending_labels[-1][1],
            "scope_id": scope_stack[-1],
            "labels": [lbl for lbl, _ in pending_labels],
            "label_lines": {lbl: ln for lbl, ln in pending_labels},
            "pred": None,
            "pred_neg": False,
            "opcode": "ret",
            "family": "ret",
            "operands": [],
            "raw": "; // implicit trailing label anchor",
            "inlined_from": None,
            "synthetic": True,
        })

    return insns, local_shared, regs, branchtargets, lex_errors


def _extract_call_callee(operands: list[str]) -> str | None:
    """Extract callee function identifier from PTX `call` operands: `[(ret),] callee [, (args)]`."""
    for op in operands:
        s = op.strip()
        if not s or s.startswith("(") or s.startswith("["):
            continue
        # First non-tuple operand is the callee symbol or function-pointer register
        return s.split()[0]
    return None


def _inline_func_calls(
    insns: list[dict[str, Any]],
    local_shared: list[dict[str, Any]],
    branchtargets: dict[str, list[str]],
    func_map: dict[str, dict[str, Any]],
    *,
    max_depth: int = 4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[str]], list[dict[str, Any]]]:
    """Inline direct intra-module `.func` calls into an `.entry` body with isolated labels & shared names."""
    opaque_calls: list[dict[str, Any]] = []
    call_counter = 0

    # Reserve ALL existing identifiers across caller & every callee so alpha-renaming NEVER collides! (#73 #9)
    used_idents: set[str] = set()

    def _collect_idents_from_insns(in_list: list[dict[str, Any]], sh_list: list[dict[str, Any]], bt_dict: dict[str, list[str]], reg_list: list[dict[str, Any]] | None = None) -> None:
        for sh_i in sh_list:
            if sh_i.get("name"):
                used_idents.add(str(sh_i["name"]))
        for k_b, v_b in bt_dict.items():
            used_idents.add(str(k_b))
            for t_b in v_b:
                used_idents.add(str(t_b))
        for rd in (reg_list or []):
            for m_id in re.finditer(r"[%$A-Za-z_][%$A-Za-z0-9_]*", str(rd.get("decl", ""))):
                used_idents.add(m_id.group(0))
        for ii in in_list:
            for lb in ii.get("labels", []):
                used_idents.add(str(lb))
            if ii.get("pred"):
                used_idents.add(str(ii["pred"]))
            for o_s in ii.get("operands", []):
                for m_id in re.finditer(r"[%$A-Za-z_][%$A-Za-z0-9_]*", o_s):
                    used_idents.add(m_id.group(0))

    _collect_idents_from_insns(insns, local_shared, branchtargets)
    for f_obj in func_map.values():
        if f_obj.get("insns") is not None:
            _collect_idents_from_insns(f_obj["insns"], f_obj.get("local_shared", []), f_obj.get("branchtargets", {}), f_obj.get("regs", []))

    def _alloc_fresh(prefix: str, stem: str) -> str:
        cand = f"{prefix}{stem}"
        if cand not in used_idents:
            used_idents.add(cand)
            return cand
        u = 1
        while True:
            cand = f"{prefix}u{u}_{stem}"
            if cand not in used_idents:
                used_idents.add(cand)
                return cand
            u += 1

    def _expand(
        cur_insns: list[dict[str, Any]],
        cur_shared: list[dict[str, Any]],
        cur_bt: dict[str, list[str]],
        depth: int,
        call_stack: tuple[str, ...],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[str]]]:
        nonlocal call_counter
        out_insns: list[dict[str, Any]] = []
        out_shared = list(cur_shared)
        out_bt = dict(cur_bt)

        for ins in cur_insns:
            if ins["family"] != "call":
                out_insns.append(ins)
                continue

            callee = _extract_call_callee(ins["operands"])
            frec = func_map.get(callee) if callee else None
            if (
                frec is None
                or frec.get("is_declaration")
                or frec.get("insns") is None
                or depth >= max_depth
                or (callee in call_stack)
            ):
                opaque_calls.append({
                    "callee": callee or "<indirect>",
                    "line": ins["line"],
                    "site_obj": ins,
                    "reason": (
                        "recursion_or_depth_limit"
                        if (callee in call_stack or depth >= max_depth)
                        else "unresolved_or_external_callee"
                    ),
                })
                out_insns.append(ins)
                continue

            call_counter += 1
            cid = call_counter
            exit_lbl = _alloc_fresh(f"__call{cid}_", "exit")
            callee_labels = {lb for fi in frec["insns"] for lb in fi.get("labels", [])} | set(frec["branchtargets"].keys())
            lbl_prefix = f"__call{cid}_"
            lu = 1
            while any(f"{lbl_prefix}{lb}" in used_idents for lb in callee_labels):
                lbl_prefix = f"__call{cid}_u{lu}_"
                lu += 1
            for lb in callee_labels:
                used_idents.add(f"{lbl_prefix}{lb}")
            callee_shared_names = {s["name"] for s in frec["local_shared"]}
            shared_remap = {sn: _alloc_fresh(f"__func_{callee}_{cid}__", sn) for sn in sorted(callee_shared_names)}
            # Collision-free alpha-rename of ALL callee local registers against `used_idents`! (#61 #7, #73 #9)
            _special_sregs = frozenset({
                "%tid.x", "%tid.y", "%tid.z", "%ntid.x", "%ntid.y", "%ntid.z",
                "%ctaid.x", "%ctaid.y", "%ctaid.z", "%nctaid.x", "%nctaid.y", "%nctaid.z",
                "%warpid", "%nwarpid", "%laneid", "%gridid", "%clock", "%clock64",
            })
            callee_param_names = {p_rec["name"] for p_rec in frec.get("params", [])}
            callee_reg_remap: dict[str, str] = {}
            for r_decl in frec.get("regs", []):
                for d_item in str(r_decl.get("decl", "")).split(","):
                    d_tok = d_item.strip()
                    m_vec = re.match(r"^([%$A-Za-z_][%$A-Za-z0-9_]*)<(\d+)>$", d_tok)
                    if m_vec:
                        base_r, cnt_r = m_vec.group(1), int(m_vec.group(2))
                        for ri in range(min(cnt_r, 64)):
                            rn = f"{base_r}{ri}"
                            if rn not in callee_reg_remap:
                                callee_reg_remap[rn] = _alloc_fresh(f"%__c{cid}_", rn.lstrip("%"))
                    elif _PTX_IDENT_RE.match(d_tok):
                        if d_tok not in callee_reg_remap:
                            callee_reg_remap[d_tok] = _alloc_fresh(f"%__c{cid}_", d_tok.lstrip("%"))
            for fins in frec["insns"]:
                if fins["pred"] and fins["pred"] not in _special_sregs and fins["pred"] not in callee_reg_remap:
                    callee_reg_remap[fins["pred"]] = _alloc_fresh(f"%__c{cid}_", fins["pred"].lstrip("%"))
                for o in fins["operands"]:
                    for m_tok in re.finditer(r"(?<![A-Za-z0-9_.])(%[A-Za-z_][A-Za-z0-9_]*)", o):
                        rt = m_tok.group(1)
                        # Skip dotted special registers like `%tid.x`
                        end_i = m_tok.end()
                        if end_i < len(o) and o[end_i] == ".":
                            continue
                        if rt not in _special_sregs and rt not in callee_param_names and rt not in callee_shared_names and rt not in callee_reg_remap:
                            callee_reg_remap[rt] = _alloc_fresh(f"%__c{cid}_", rt.lstrip("%"))

            combined_remap = dict(shared_remap)
            combined_remap.update(callee_reg_remap)

            def _remap_toks(s_in: str) -> str:
                if not combined_remap:
                    return s_in
                return re.sub(
                    r"(?<![A-Za-z0-9_%$])[%$A-Za-z_][%$A-Za-z0-9_]*(?![A-Za-z0-9_%$.])",
                    lambda m: combined_remap.get(m.group(0), m.group(0)),
                    s_in,
                )

            for sh in frec["local_shared"]:
                sh_copy = dict(sh)
                sh_copy["name"] = shared_remap[sh["name"]]
                out_shared.append(sh_copy)

            # Build callee instruction copies with prefixed labels, isolated shared names, and alpha-renamed local regs
            f_insns: list[dict[str, Any]] = []
            for fins in frec["insns"]:
                fc = dict(fins)
                fc["labels"] = [f"{lbl_prefix}{l}" for l in fins["labels"]]
                fc["label_lines"] = {f"{lbl_prefix}{k}": v for k, v in fins["label_lines"].items()}
                fc["inlined_from"] = callee
                if fins["pred"] is not None:
                    fc["pred"] = callee_reg_remap.get(fins["pred"], fins["pred"])
                new_ops: list[str] = []
                for o in fins["operands"]:
                    o2 = o
                    if fins["family"] == "branch" and _PTX_IDENT_RE.match(o2.strip()):
                        o2 = f"{lbl_prefix}{o2.strip()}"
                    elif fins["family"] == "branch_indirect" and o2.strip() in frec["branchtargets"]:
                        o2 = f"{lbl_prefix}{o2.strip()}"
                    else:
                        o2 = _remap_toks(o2)
                    new_ops.append(o2)
                fc["operands"] = new_ops
                if fins["family"] == "ret":
                    fc["opcode"] = "bra"
                    fc["family"] = "branch"
                    fc["operands"] = [exit_lbl]
                f_insns.append(fc)

            f_bt = {
                f"{lbl_prefix}{k}": [f"{lbl_prefix}{t}" for t in v]
                for k, v in frec["branchtargets"].items()
            }

            # Recursively inline nested calls inside callee
            f_insns, f_shared_add, f_bt = _expand(f_insns, [], f_bt, depth + 1, call_stack + (callee,))
            out_shared.extend(f_shared_add)
            out_bt.update(f_bt)

            # If call itself is predicated (`@%p call h`), guard inlined region with inverted branch to exit_lbl
            if ins["pred"]:
                out_insns.append({
                    "idx": 0,
                    "line": ins["line"],
                    "scope_id": ins["scope_id"],
                    "labels": list(ins["labels"]),
                    "label_lines": dict(ins["label_lines"]),
                    "pred": ins["pred"],
                    "pred_neg": not ins["pred_neg"],
                    "opcode": "bra",
                    "family": "branch",
                    "operands": [exit_lbl],
                    "raw": f"@{'!' if not ins['pred_neg'] else ''}{ins['pred']} bra {exit_lbl}",
                    "inlined_from": callee,
                    "synthetic": True,
                })
            elif ins["labels"]:
                if f_insns:
                    f_insns[0]["labels"] = list(ins["labels"]) + list(f_insns[0]["labels"])
                    f_insns[0]["label_lines"].update(ins["label_lines"])

            out_insns.extend(f_insns)
            out_insns.append({
                "idx": 0,
                "line": ins["line"],
                "scope_id": ins["scope_id"],
                "labels": [exit_lbl],
                "label_lines": {exit_lbl: ins["line"]},
                "pred": None,
                "pred_neg": False,
                "opcode": "nop",
                "family": "other",
                "operands": [],
                "raw": f"{exit_lbl}: ; // call return",
                "inlined_from": callee,
                "synthetic": True,
            })

        return out_insns, out_shared, out_bt

    final_insns, final_shared, final_bt = _expand(insns, local_shared, branchtargets, 0, ())
    for idx, ins in enumerate(final_insns):
        ins["idx"] = idx
    for oc in opaque_calls:
        so = oc.pop("site_obj", None)
        oc["idx"] = so["idx"] if isinstance(so, dict) else -1
    return final_insns, final_shared, final_bt, opaque_calls


def _tarjan_sccs(nodes: list[int], succs: dict[int, list[int]]) -> list[list[int]]:
    """Iterative-safe Tarjan SCCs returning all strongly connected components."""
    index_counter = 0
    indices: dict[int, int] = {}
    lowlink: dict[int, int] = {}
    on_stack: set[int] = set()
    stack: list[int] = []
    sccs: list[list[int]] = []
    node_set = set(nodes)

    for start in nodes:
        if start in indices:
            continue
        call_stack: list[tuple[int, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, nb_idx = call_stack[-1]
            nbs = [w for w in succs.get(v, []) if w in node_set]
            if nb_idx < len(nbs):
                call_stack[-1] = (v, nb_idx + 1)
                w = nbs[nb_idx]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: list[int] = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(sorted(comp))
    return sccs


def _build_cfg_and_loops(
    insns: list[dict[str, Any]],
    branchtargets: dict[str, list[str]],
) -> dict[str, Any]:
    """Build basic blocks, CFG with explicit EXIT, dominators, can_exit post-dominators, and reducible/irreducible loops."""
    if not insns:
        return {
            "blocks": [],
            "exit_id": 0,
            "succs": {0: []},
            "preds": {0: []},
            "edge_conds": {},
            "reachable": set(),
            "can_exit": {0},
            "dom": {},
            "pdom": {0: {0}},
            "loops": [],
            "unresolved_branches": [],
        }

    label_to_ins_idx: dict[str, int] = {}
    for ins in insns:
        for lbl in ins["labels"]:
            label_to_ins_idx[lbl] = ins["idx"]

    leaders: set[int] = {0}
    for idx, ins in enumerate(insns):
        if ins["labels"]:
            leaders.add(idx)
        if ins["family"] in ("branch", "branch_indirect", "ret", "exit"):
            if idx + 1 < len(insns):
                leaders.add(idx + 1)
            if ins["family"] == "branch" and ins["operands"]:
                tgt = ins["operands"][0].strip()
                if tgt in label_to_ins_idx:
                    leaders.add(label_to_ins_idx[tgt])
            elif ins["family"] == "branch_indirect" and len(ins["operands"]) >= 2:
                bt_key = ins["operands"][1].strip()
                for tgt in branchtargets.get(bt_key, []):
                    if tgt in label_to_ins_idx:
                        leaders.add(label_to_ins_idx[tgt])

    sorted_leaders = sorted(leaders)
    blocks: list[dict[str, Any]] = []
    ins_to_bb: dict[int, int] = {}
    label_to_bb: dict[str, int] = {}
    for b_id, start in enumerate(sorted_leaders):
        end = sorted_leaders[b_id + 1] if b_id + 1 < len(sorted_leaders) else len(insns)
        b_ins = insns[start:end]
        for ii in b_ins:
            ins_to_bb[ii["idx"]] = b_id
            for lbl in ii["labels"]:
                label_to_bb[lbl] = b_id
        blocks.append({
            "id": b_id,
            "start_idx": start,
            "end_idx": end,
            "insns": b_ins,
            "labels": list(b_ins[0]["labels"]),
        })

    n_b = len(blocks)
    exit_id = n_b
    succs: dict[int, list[int]] = {i: [] for i in range(n_b + 1)}
    preds: dict[int, list[int]] = {i: [] for i in range(n_b + 1)}
    # edge_conds[(u, v)] = (pred_reg, taken_truth, term_ins_idx)
    edge_conds: dict[tuple[int, int], tuple[str, bool, int]] = {}
    unresolved_branches: list[dict[str, Any]] = []

    def _add_edge(u: int, v: int, cond: tuple[str, bool, int] | None = None) -> None:
        if v not in succs[u]:
            succs[u].append(v)
            preds[v].append(u)
            if cond is not None:
                edge_conds[(u, v)] = cond
        elif cond is not None and (u, v) in edge_conds and edge_conds[(u, v)] != cond:
            # Both taken and fallthrough go to same target -> edge is unconditional
            del edge_conds[(u, v)]

    for b in blocks:
        u = b["id"]
        last = b["insns"][-1]
        fam = last["family"]
        p_reg = last["pred"]
        p_neg = bool(last["pred_neg"])
        idx_last = last["idx"]

        if fam in ("ret", "exit"):
            if p_reg:
                # Predicated ret/exit: taken -> EXIT, not-taken -> fallthrough! (Fixes PTX-17)
                _add_edge(u, exit_id, (p_reg, not p_neg, idx_last))
                nxt = u + 1 if u + 1 < n_b else exit_id
                _add_edge(u, nxt, (p_reg, p_neg, idx_last))
            else:
                _add_edge(u, exit_id)
        elif fam == "branch":
            tgt_name = last["operands"][0].strip() if last["operands"] else ""
            tgt_bb = label_to_bb.get(tgt_name)
            if tgt_bb is None:
                unresolved_branches.append({
                    "code": "PTX-UNRESOLVED-CFG",
                    "line": last["line"],
                    "message": f"Branch target {tgt_name!r} could not be resolved.",
                })
                if p_reg and u + 1 < n_b:
                    _add_edge(u, u + 1, (p_reg, p_neg, idx_last))
                else:
                    _add_edge(u, exit_id)
            else:
                if p_reg:
                    _add_edge(u, tgt_bb, (p_reg, not p_neg, idx_last))
                    nxt = u + 1 if u + 1 < n_b else exit_id
                    _add_edge(u, nxt, (p_reg, p_neg, idx_last))
                else:
                    _add_edge(u, tgt_bb)
        elif fam == "branch_indirect":
            bt_key = last["operands"][1].strip() if len(last["operands"]) >= 2 else ""
            t_list = branchtargets.get(bt_key, [])
            if not t_list:
                unresolved_branches.append({
                    "code": "PTX-UNRESOLVED-CFG",
                    "line": last["line"],
                    "instr_idx": idx_last,
                    "message": f"Indirect branch 'brx.idx' target list {bt_key!r} is unresolved.",
                })
                _add_edge(u, exit_id)
            else:
                resolved_any = False
                for tn in t_list:
                    t_bb = label_to_bb.get(tn)
                    if t_bb is not None:
                        _add_edge(u, t_bb)
                        resolved_any = True
                    else:
                        # Record EVERY missing target in `.branchtargets` individually! (PTX-17)
                        unresolved_branches.append({
                            "code": "PTX-UNRESOLVED-CFG",
                            "line": last["line"],
                            "instr_idx": idx_last,
                            "message": f"Indirect branch 'brx.idx' target {tn!r} in {bt_key!r} could not be resolved.",
                        })
                if not resolved_any:
                    _add_edge(u, exit_id)
            if p_reg:
                nxt = u + 1 if u + 1 < n_b else exit_id
                _add_edge(u, nxt, (p_reg, p_neg, idx_last))
        else:
            nxt = u + 1 if u + 1 < n_b else exit_id
            _add_edge(u, nxt)

    # Reachable blocks from entry (block 0)
    reachable: set[int] = set()
    q = deque([0])
    while q:
        cur = q.popleft()
        if cur in reachable:
            continue
        reachable.add(cur)
        for nxt in succs[cur]:
            if nxt not in reachable:
                q.append(nxt)

    # Dominators on reachable real blocks (and EXIT if reachable)
    reach_list = sorted(reachable)
    dom: dict[int, set[int]] = {0: {0}}
    for b_id in reach_list:
        if b_id != 0:
            dom[b_id] = set(reachable)
    changed = True
    while changed:
        changed = False
        for b_id in reach_list:
            if b_id == 0:
                continue
            r_preds = [p for p in preds[b_id] if p in reachable]
            if not r_preds:
                new_d = {b_id}
            else:
                inter = set(dom[r_preds[0]])
                for p in r_preds[1:]:
                    inter &= dom[p]
                new_d = inter | {b_id}
            if new_d != dom[b_id]:
                dom[b_id] = new_d
                changed = True

    # Backward BFS from EXIT to compute `can_exit` (fixes PTX-17 non-exiting loops!)
    can_exit: set[int] = set()
    if exit_id in reachable:
        bq = deque([exit_id])
        while bq:
            cur = bq.popleft()
            if cur in can_exit:
                continue
            can_exit.add(cur)
            for p in preds[cur]:
                if p in reachable and p not in can_exit:
                    bq.append(p)
    else:
        can_exit = {exit_id}

    # Post-dominators restricted strictly to `can_exit` blocks
    pdom: dict[int, set[int]] = {exit_id: {exit_id}}
    for b_id in reach_list:
        if b_id == exit_id:
            continue
        if b_id in can_exit:
            pdom[b_id] = set(can_exit)
        else:
            pdom[b_id] = {b_id}
    changed = True
    can_exit_list = sorted(b for b in can_exit if b != exit_id)
    while changed:
        changed = False
        for b_id in can_exit_list:
            e_succs = [s for s in succs[b_id] if s in can_exit]
            if not e_succs:
                new_p = {b_id}
            else:
                inter = set(pdom[e_succs[0]])
                for s in e_succs[1:]:
                    inter &= pdom[s]
                new_p = inter | {b_id}
            if new_p != pdom[b_id]:
                pdom[b_id] = new_p
                changed = True

    # Natural loops (dominator back-edges) + Tarjan SCCs for irreducible loops (fixes PTX-17!)
    real_reach = [b for b in reach_list if b != exit_id]
    sccs = _tarjan_sccs(real_reach, succs)
    cyclic_sccs: list[list[int]] = []
    for comp in sccs:
        if len(comp) > 1 or (len(comp) == 1 and comp[0] in succs[comp[0]]):
            cyclic_sccs.append(comp)

    loops: list[dict[str, Any]] = []
    natural_headers: dict[int, set[int]] = {}
    natural_latches: dict[int, list[int]] = {}
    for u in real_reach:
        for h in succs[u]:
            if h != exit_id and h in dom.get(u, set()):
                body_set = {h, u}
                work = [u] if u != h else []
                while work:
                    curr = work.pop()
                    for p in preds[curr]:
                        if p in reachable and p not in body_set:
                            body_set.add(p)
                            work.append(p)
                natural_headers.setdefault(h, set()).update(body_set)
                natural_latches.setdefault(h, []).append(u)

    covered_scc_nodes: set[int] = set()
    for h in sorted(natural_headers):
        b_set = sorted(natural_headers[h])
        covered_scc_nodes.update(b_set)
        latches = sorted(set(natural_latches[h]))
        loops.append({
            "header": h,
            "headers": [h],
            "latches": latches,
            "blocks": b_set,
            "is_irreducible": False,
        })

    for comp in cyclic_sccs:
        comp_set = set(comp)
        # An irreducible SCC has >=2 distinct entry nodes from outside the SCC (or is not covered by a single header)
        entries_in_scc = sorted(
            b for b in comp if b == 0 or any(p in reachable and p not in comp_set for p in preds[b])
        )
        if len(entries_in_scc) > 1 or not comp_set.issubset(covered_scc_nodes):
            latches = sorted(
                u for u in comp if any(v in entries_in_scc for v in succs[u])
            )
            loops.append({
                "header": entries_in_scc[0] if entries_in_scc else comp[0],
                "headers": entries_in_scc or [comp[0]],
                "latches": latches,
                "blocks": comp,
                "is_irreducible": True,
            })

    # Classify wait-spin loops strictly: supports BOTH `mbarrier.try_wait` and `mbarrier.test_wait` polling back-edges,
    # INCLUDING predicate copies/inversions (`mov.pred %p2, %p1` / `not.pred %p2, %p1`)! (PTX-16, #73 #16)
    for lp in loops:
        lp_insns = [ii for bid in lp["blocks"] for ii in blocks[bid]["insns"]]
        fams = {ii["family"] for ii in lp_insns}
        poll_pol: dict[str, bool] = {}  # pred_reg -> True iff ready when predicate is True
        for ii in lp_insns:
            if ii["family"] in ("mbar_try_wait", "mbar_test_wait") and ii["operands"]:
                poll_pol[ii["operands"][0].strip()] = True
        # Fixpoint propagate readiness predicates across `mov.pred` and `not.pred`
        changed_pol = True
        while changed_pol:
            changed_pol = False
            for ii in lp_insns:
                op_l = ii["opcode"].lower()
                ops_i = ii["operands"]
                if len(ops_i) < 2:
                    continue
                if (ii["family"] == "mov" and op_l.startswith("mov.pred")) or op_l.startswith("not.pred"):
                    dst_p = ops_i[0].strip()
                    src_raw = ops_i[1].strip()
                    inv = op_l.startswith("not.pred")
                    if src_raw.startswith("!"):
                        inv = not inv
                        src_raw = src_raw[1:].strip()
                    if src_raw in poll_pol:
                        new_pol = (not poll_pol[src_raw]) if inv else poll_pol[src_raw]
                        if poll_pol.get(dst_p) != new_pol:
                            poll_pol[dst_p] = new_pol
                            changed_pol = True
        back_edge_polls_ready = False
        lp_bset = set(lp["blocks"])
        for latch in lp["latches"]:
            last = blocks[latch]["insns"][-1]
            if last["family"] == "branch" and last["pred"] in poll_pol:
                ready_when_true = poll_pol[last["pred"]]
                if bool(last["pred_neg"]) == ready_when_true:
                    back_edge_polls_ready = True
        if not back_edge_polls_ready:
            # Also recognize inverted-polarity spin loops: `@%ready bra EXIT; ... bra HEADER;`
            for bid in lp["blocks"]:
                if not blocks[bid]["insns"]:
                    continue
                last = blocks[bid]["insns"][-1]
                if last["family"] == "branch" and last["pred"] in poll_pol and last["operands"]:
                    ready_when_true = poll_pol[last["pred"]]
                    if bool(last["pred_neg"]) != ready_when_true:
                        tgt_b = label_to_bb.get(last["operands"][0].strip())
                        if tgt_b is not None and tgt_b not in lp_bset and any(nb in lp_bset for nb in succs.get(bid, [])):
                            back_edge_polls_ready = True
                            break
        mov_ok = all(ii["opcode"].lower().startswith("mov.pred") for ii in lp_insns if ii["family"] == "mov")
        lp["is_wait_spin"] = bool(
            back_edge_polls_ready
            and mov_ok
            and fams.issubset({"mbar_try_wait", "mbar_test_wait", "branch", "mov", "other"})
        )

    return {
        "blocks": blocks,
        "exit_id": exit_id,
        "ins_to_bb": ins_to_bb,
        "label_to_bb": label_to_bb,
        "succs": succs,
        "preds": preds,
        "edge_conds": edge_conds,
        "reachable": reachable,
        "can_exit": can_exit,
        "dom": dom,
        "pdom": pdom,
        "loops": loops,
        "unresolved_branches": unresolved_branches,
    }


def parse_ptx_kernels(ptx_source: str | Path) -> dict[str, Any]:
    """Parse PTX source (raw text or `.ptx` file path) into kernels, functions, CFG, and loops."""
    raw_text, source_path = _read_ptx_source(ptx_source)
    cleaned, lex_errors = _strip_ptx_comments_keep_lines(raw_text)
    mod = _scan_module_toplevel(cleaned)
    all_parse_errors = list(lex_errors) + list(mod["parse_errors"])

    # Pre-tokenize `.func` definitions so direct calls can be inlined cleanly
    func_map: dict[str, dict[str, Any]] = {}
    parsed_funcs: list[dict[str, Any]] = []
    for frec in mod["functions"]:
        if frec["body"] is None:
            f_entry = {
                "name": frec["name"],
                "line": frec["line"],
                "params": frec["params"],
                "is_declaration": True,
                "insns": None,
                "local_shared": [],
                "branchtargets": {},
            }
        else:
            f_insns, f_sh, f_regs, f_bt, f_lex = _tokenize_entry_body(frec["body"], frec["body_start_line"])
            for fe in f_lex:
                all_parse_errors.append({**fe, "kernel": frec["name"]})
            f_entry = {
                "name": frec["name"],
                "line": frec["line"],
                "params": frec["params"],
                "is_declaration": False,
                "insns": f_insns,
                "local_shared": f_sh,
                "regs": f_regs,
                "branchtargets": f_bt,
            }
        func_map[frec["name"]] = f_entry
        parsed_funcs.append({
            "name": frec["name"],
            "line": frec["line"],
            "params": frec["params"],
            "is_declaration": frec["is_declaration"],
            "n_instructions": len(f_entry["insns"]) if f_entry["insns"] is not None else 0,
        })

    kernels: list[dict[str, Any]] = []
    for erec in mod["entries"]:
        insns, local_sh, regs, bt, k_lex = _tokenize_entry_body(erec["body"], erec["body_start_line"])
        for ke in k_lex:
            all_parse_errors.append({**ke, "kernel": erec["name"]})

        # Inline intra-module `.func` calls
        insns, local_sh, bt, opaque_calls = _inline_func_calls(insns, local_sh, bt, func_map)
        cfg = _build_cfg_and_loops(insns, bt)

        kernels.append({
            "name": erec["name"],
            "line": erec["line"],
            "params": erec["params"],
            "maxntid": erec["maxntid"],
            "launch_dims": erec.get("launch_dims"),
            "reqntid": erec.get("reqntid"),
            "req_dims": erec.get("req_dims"),
            "local_shared": local_sh,
            "regs": regs,
            "branchtargets": bt,
            "instructions": insns,
            "opaque_calls": opaque_calls,
            "n_instructions": len(insns),
            "n_blocks": len(cfg["blocks"]),
            "n_loops": len(cfg["loops"]),
            "cfg": cfg,
        })

    return {
        "source_path": source_path,
        "version": mod["version"],
        "target": mod["target"],
        "address_size": mod["address_size"],
        "shared_globals": mod["shared_globals"],
        "functions": parsed_funcs,
        "n_kernels": len(kernels),
        "kernels": kernels,
        "parse_errors": all_parse_errors,
    }


# ---------------------------------------------------------------------------
# Pillar 3: Sound Inductive Floating-Point Round-Off Bound Engine (Section 4.4)
# ---------------------------------------------------------------------------


@dataclass
class _FPState:
    """Abstract inductive floating-point value enclosure + affine error coefficients."""

    lo: float | None
    hi: float | None
    atol: float | None
    rtol: float | None
    dtype: str
    may_overflow: bool = False
    domain_valid: bool = True
    domain_issue: str | None = None
    exact_point: bool = False
    exact_frac: Fraction | None = None
    proved_inexact: bool = False
    proved_invalid: bool = False


def _outward_float_bounds(val: Fraction) -> tuple[float, float]:
    """Convert an exact `Fraction` to outward-rounded IEEE-754 float64 bounds `[lo, hi]` enclosing `val`."""
    try:
        fv = float(val)
    except OverflowError:
        return (-math.inf, -math.inf) if val < 0 else (math.inf, math.inf)
    if not math.isfinite(fv):
        return fv, fv
    qfv = Fraction(fv)
    if qfv == val:
        return fv, fv
    if qfv < val:
        return fv, math.nextafter(fv, math.inf)
    return math.nextafter(fv, -math.inf), fv


def _fp_invalid(
    dtype: str,
    issue: str,
    *,
    may_overflow: bool = False,
    lo: float | None = None,
    hi: float | None = None,
    proved_invalid: bool = False,
) -> _FPState:
    safe_lo = float(lo) if (lo is not None and math.isfinite(lo)) else None
    safe_hi = float(hi) if (hi is not None and math.isfinite(hi)) else None
    return _FPState(
        lo=safe_lo,
        hi=safe_hi,
        atol=None,
        rtol=None,
        dtype=dtype,
        may_overflow=may_overflow,
        domain_valid=False,
        domain_issue=issue,
        exact_point=False,
        exact_frac=None,
        proved_inexact=False,
        proved_invalid=proved_invalid,
    )


def _fraction_is_exact_in_dtype(val: Fraction, dt: str, *, ftz_out: bool = False) -> bool:
    """Exact rational check whether `val` is representable without rounding (or FTZ flush) in `dt`."""
    if val == 0:
        return True
    p = _FP_FORMAT_PARAMS[dt]
    aval = abs(val)
    if aval > Fraction(p["max_val"]):
        return False
    if ftz_out and aval < Fraction(p["min_normal"]):
        # Output FTZ flushes every nonzero subnormal to zero -> strictly inexact!
        return False
    den = aval.denominator
    # Binary floating-point numbers MUST have power-of-2 denominator!
    if den & (den - 1) != 0:
        return False
    num = aval.numerator
    # Strip trailing binary zeros from numerator so `num` is odd
    tz = (num & -num).bit_length() - 1
    num_odd = num >> tz
    # Effective binary exponent of LSB is `tz - (den.bit_length() - 1)`; MSB is `lsb + num_odd.bit_length() - 1`
    den_pow = den.bit_length() - 1
    lsb_exp = tz - den_pow
    msb_exp = lsb_exp + num_odd.bit_length() - 1
    sig_bits = int(p["sig_bits"])
    min_exp = int(p["min_normal_exp"])
    min_sub_lsb = min_exp - (sig_bits - 1)
    if lsb_exp < min_sub_lsb:
        return False
    return num_odd.bit_length() <= sig_bits


def _is_exact_in_dtype(val: float, dt: str, *, ftz_out: bool = False) -> bool:
    """Return True iff `val` is exactly representable as a finite number in IEEE/custom format `dt`."""
    if not math.isfinite(val):
        return False
    return _fraction_is_exact_in_dtype(Fraction(val), dt, ftz_out=ftz_out)


def _accum_factor(n: int, u: float) -> tuple[float | None, bool]:
    """Universal, strictly monotonic upward-enclosed accumulation factor >= (1 + u)^n - 1 (exact Decimal ceiling)."""
    if n <= 0:
        return 0.0, False
    log_est = float(n) * math.log1p(u)
    if not math.isfinite(log_est) or log_est > 709.0:
        return None, True
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = ROUND_CEILING
        du = Decimal.from_float(u)
        d_val = (Decimal(1) + du) ** int(n) - Decimal(1)
        try:
            fv = float(d_val)
        except OverflowError:
            return None, True
        if not math.isfinite(fv):
            return None, True
        # Guarantee binary64 representation is >= exact ceiling `d_val`
        if Decimal.from_float(fv) < d_val:
            fv = math.nextafter(fv, math.inf)
        if not math.isfinite(fv):
            return None, True
    return fv, False


def _fp_input_err_envelope(st: _FPState) -> float | None:
    if not st.domain_valid or st.may_overflow or st.lo is None or st.hi is None or st.atol is None or st.rtol is None:
        return None
    mag = max(abs(st.lo), abs(st.hi))
    try:
        err = st.atol + st.rtol * mag
    except OverflowError:
        return None
    return err if math.isfinite(err) else None


def _round_mode_ulp_mult(round_mode: str) -> float:
    rm = (round_mode or "rn").strip().lower()
    if rm in ("rn", "rne", "rni", ""):
        return 1.0
    # Directed rounding modes (.ru, .rd, .rz, .rm, .rp, .rzi, .rmi, .rpi) have max rounding error 2*u = 1 ulp!
    return 2.0


def _fp_apply_rounding(
    lo: float,
    hi: float,
    atol: float,
    rtol: float,
    out_dtype: str,
    *,
    ulp_mult: float = 1.0,
    round_mode: str = "rn",
    ftz_in_err: float = 0.0,
    ftz_out: bool = False,
    exact_point_candidate: bool = False,
    exact_frac: Fraction | None = None,
) -> _FPState:
    """Apply rounding error in `out_dtype`, explicitly checking overflow, output FTZ & exact rational representability."""
    if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(atol) and math.isfinite(rtol) and math.isfinite(ftz_in_err)):
        return _fp_invalid(out_dtype, f"non-finite intermediate value or error in {out_dtype}", may_overflow=True)

    spec = _FP_FORMAT_PARAMS[out_dtype]
    max_val = float(spec["max_val"])
    rm_mult = _round_mode_ulp_mult(round_mode)
    u_eff = float(spec["u"]) * float(ulp_mult) * rm_mult
    # Exact subnormal absolute floor: full subnormal spacing for directed rounding (`.ru/.rd/.rp/.rm/.rz`),
    # half-spacing for `.rn`, rounded UPWARD to a positive representable float64 (>= 2^-1074)! (#72 #4, #73 #3)
    sub_exp = int(spec["sub_step_exp"])
    if ftz_out:
        sub_floor_frac = Fraction(spec["min_normal"])
    elif rm_mult > 1.0:
        sub_floor_frac = Fraction(1, 1 << (-sub_exp)) if sub_exp < 0 else Fraction(1 << sub_exp, 1)
    else:
        e_half = sub_exp - 1
        sub_floor_frac = Fraction(1, 1 << (-e_half)) if e_half < 0 else Fraction(1 << e_half, 1)
    sub_floor = _outward_float_bounds(sub_floor_frac)[1]
    if sub_floor <= 0.0:
        sub_floor = math.nextafter(0.0, math.inf)

    # Outward-round ideal interval `[lo, hi]` whenever an exact rational singleton is known (`Q(1/3)` in `[lo, hi]`! #73 P1)
    if exact_frac is not None and exact_point_candidate:
        lo, hi = _outward_float_bounds(exact_frac)
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return _fp_invalid(
                out_dtype,
                f"overflow: exact magnitude exceeds IEEE float64 / {out_dtype} max_val ({max_val:g})",
                may_overflow=True,
                proved_invalid=True,
            )

    max_ideal = max(abs(lo), abs(hi))
    # Exact IEEE-754 overflow & clamping semantics by rounding mode & sign (#83 P1, #84 #12, #91 #3):
    # - RN (`rn`): overflows iff |x| >= max_val + 0.5 * ulp(max_val); otherwise finite +/-max_val with residual |x| - max_val.
    # - RZ (`rz`): NEVER overflows for finite x; every |x| > max_val rounds to finite +/-max_val with residual |x| - max_val.
    # - RP (`rp`): x > max_val overflows to +inf; x < -max_val rounds to finite -max_val with residual |x| - max_val.
    # - RM (`rm`): x < -max_val overflows to -inf; x > max_val rounds to finite +max_val with residual |x| - max_val.
    rm_low = str(round_mode).strip().lower()
    max_q = Fraction(max_val)
    ulp_max_exp = int(math.floor(math.log2(max_val))) - (int(spec["sig_bits"]) - 1)
    ulp_max_q = Fraction(1 << ulp_max_exp, 1) if ulp_max_exp >= 0 else Fraction(1, 1 << (-ulp_max_exp))
    rn_cutoff_q = max_q + ulp_max_q / 2
    try:
        rn_cutoff_f = float(rn_cutoff_q)
    except OverflowError:
        rn_cutoff_f = math.inf

    if exact_frac is not None and abs(exact_frac) > max_q:
        exact_ovf = (
            (rm_low == "rn" and abs(exact_frac) >= rn_cutoff_q)
            or (rm_low == "rp" and exact_frac > max_q)
            or (rm_low == "rm" and exact_frac < -max_q)
        )
        if exact_ovf:
            cut_lbl = (
                (f"{rn_cutoff_f:g}" if math.isfinite(rn_cutoff_f) else f">{max_val:g}")
                if rm_low == "rn"
                else f"{max_val:g} ({rm_low})"
            )
            return _fp_invalid(
                out_dtype,
                f"overflow: exact magnitude exceeds {out_dtype} overflow threshold ({cut_lbl})",
                may_overflow=True,
                lo=lo,
                hi=hi,
                proved_invalid=True,
            )
        if exact_point_candidate and atol == 0.0 and rtol == 0.0 and ftz_in_err == 0.0 and ulp_mult <= 1.0 and rm_low in ("rn", "rz", "rp", "rm"):
            # Exact finite rounding to `+/- max_val` (e.g. `+/-65505 -> +/-65504` in fp16 RN/RTZ with exact residual `1.0`)!
            res_q = abs(exact_frac) - max_q
            res_hi = _outward_float_bounds(res_q)[1]
            if not math.isfinite(res_hi):
                return _fp_invalid(
                    out_dtype,
                    f"overflow: residual after {rm_low} clamping exceeds host float64 range",
                    may_overflow=True,
                    lo=lo,
                    hi=hi,
                    proved_invalid=False,
                )
            return _FPState(lo, hi, res_hi, 0.0, out_dtype, exact_point=False, exact_frac=None, proved_inexact=True)

    try:
        pert_max = max_ideal * (1.0 + rtol) + atol + ftz_in_err
    except OverflowError:
        return _fp_invalid(
            out_dtype, f"overflow in {out_dtype} (exceeds max_val={max_val:g})",
            may_overflow=True, lo=lo, hi=hi, proved_invalid=(lo == hi and atol == 0.0 and rtol == 0.0 and rm_low != "rz"),
        )
    if not math.isfinite(pert_max) or max_ideal > max_val or pert_max > max_val:
        min_ideal = 0.0 if (lo <= 0.0 <= hi) else min(abs(lo), abs(hi))
        if rm_low == "rz":
            definitely_ovf = False
        elif rm_low == "rp":
            definitely_ovf = bool((math.isfinite(lo) and Fraction(lo) > max_q) or (exact_frac is not None and exact_frac > max_q))
        elif rm_low == "rm":
            definitely_ovf = bool((math.isfinite(hi) and Fraction(hi) < -max_q) or (exact_frac is not None and exact_frac < -max_q))
        else:
            definitely_ovf = bool(
                (math.isfinite(min_ideal) and Fraction(min_ideal) >= rn_cutoff_q)
                or (exact_frac is not None and abs(exact_frac) >= rn_cutoff_q)
            )
        return _fp_invalid(
            out_dtype,
            f"overflow: perturbed magnitude {pert_max:.6g} exceeds {out_dtype} max_val ({max_val:g})",
            may_overflow=True,
            lo=lo,
            hi=hi,
            proved_invalid=definitely_ovf,
        )

    # Exact rational representability check (NEVER relies on pre-rounded host FP64! Fixes #61 #3, #64 #3, #72 #4, #73 #3)
    if (
        exact_point_candidate
        and exact_frac is not None
        and atol == 0.0
        and rtol == 0.0
        and ftz_in_err == 0.0
        and ulp_mult <= 1.0
    ):
        if _fraction_is_exact_in_dtype(exact_frac, out_dtype, ftz_out=ftz_out):
            fv = float(exact_frac)
            return _FPState(fv, fv, 0.0, 0.0, out_dtype, exact_point=True, exact_frac=exact_frac, proved_inexact=False)
        # We PROVED this exact rational value cannot be represented without rounding/FTZ in `out_dtype`!
        # Charge at least the upward-rounded subnormal/FTZ floor (full subnormal step for directed modes!)
        atol_out = max(sub_floor, float(abs(exact_frac)) if (ftz_out and abs(exact_frac) < Fraction(spec["min_normal"])) else 0.0)
        return _FPState(lo, hi, atol_out, u_eff, out_dtype, exact_point=False, exact_frac=None, proved_inexact=True)

    atol_out = (1.0 + u_eff) * (atol + ftz_in_err) + sub_floor
    rtol_out = rtol + u_eff + rtol * u_eff
    if not (math.isfinite(atol_out) and math.isfinite(rtol_out)):
        return _fp_invalid(out_dtype, f"error bound overflow in {out_dtype}", may_overflow=True, lo=lo, hi=hi)
    return _FPState(lo, hi, atol_out, rtol_out, out_dtype, exact_point=False, exact_frac=None, proved_inexact=False)


def _ftz_subnormal_delta(st: _FPState, ftz: bool) -> float:
    """Maximum input perturbation if FTZ flushes a subnormal operand in `st` to zero (MATH-16)."""
    if not ftz or st.lo is None or st.hi is None:
        return 0.0
    mn = float(_FP_FORMAT_PARAMS[st.dtype]["min_normal"])
    if st.lo < mn and st.hi > -mn:
        return mn
    return 0.0


def _fp_step_op(
    op_name: str,
    inputs: list[_FPState],
    out_dtype: str,
    *,
    ftz: bool = False,
    round_mode: str = "rn",
) -> _FPState:
    """Inductive FP error transfer for a single op (Section 4.4 Eqs. 1-7 + exact rational/domain/overflow/FTZ checks)."""
    op = op_name.strip().lower()

    for inp in inputs:
        if not inp.domain_valid or inp.may_overflow or inp.lo is None or inp.hi is None or inp.atol is None or inp.rtol is None:
            return _fp_invalid(
                out_dtype,
                inp.domain_issue or f"propagated invalid/overflow state into {op}",
                may_overflow=inp.may_overflow,
                proved_invalid=inp.proved_invalid,
            )

    if op in ("add", "sub"):
        if len(inputs) != 2:
            raise ValueError(f"FP op '{op}' requires 2 inputs, got {len(inputs)}")
        a, b = inputs
        # Exact rational outward-bounded interval endpoints prevent catastrophic FP64 host cancellation! (#84 #8)
        lo_q = (Fraction(a.lo) + Fraction(b.lo)) if op == "add" else (Fraction(a.lo) - Fraction(b.hi))
        hi_q = (Fraction(a.hi) + Fraction(b.hi)) if op == "add" else (Fraction(a.hi) - Fraction(b.lo))
        lo = _outward_float_bounds(lo_q)[0]
        hi = _outward_float_bounds(hi_q)[1]
        ea = _fp_input_err_envelope(a)
        eb = _fp_input_err_envelope(b)
        if ea is None or eb is None:
            return _fp_invalid(out_dtype, f"input error envelope overflow in {op}", may_overflow=True)
        ftz_err = _ftz_subnormal_delta(a, ftz) + _ftz_subnormal_delta(b, ftz)
        ex_f = (a.exact_frac + b.exact_frac if op == "add" else a.exact_frac - b.exact_frac) if (a.exact_frac is not None and b.exact_frac is not None and ftz_err == 0.0) else None
        exact_pt = bool(a.exact_point and b.exact_point and ex_f is not None)
        return _fp_apply_rounding(
            lo, hi, ea + eb, 0.0, out_dtype,
            round_mode=round_mode, ftz_in_err=ftz_err, ftz_out=ftz,
            exact_point_candidate=exact_pt, exact_frac=ex_f,
        )

    if op == "mul":
        if len(inputs) != 2:
            raise ValueError(f"FP op 'mul' requires 2 inputs, got {len(inputs)}")
        a, b = inputs
        qa_lo, qa_hi = Fraction(a.lo), Fraction(a.hi)
        qb_lo, qb_hi = Fraction(b.lo), Fraction(b.hi)
        q_corners = [qa_lo * qb_lo, qa_lo * qb_hi, qa_hi * qb_lo, qa_hi * qb_hi]
        lo = _outward_float_bounds(min(q_corners))[0]
        hi = _outward_float_bounds(max(q_corners))[1]
        ma, mb = max(abs(a.lo), abs(a.hi)), max(abs(b.lo), abs(b.hi))
        fa = _ftz_subnormal_delta(a, ftz)
        fb = _ftz_subnormal_delta(b, ftz)
        da = a.atol + fa
        db = b.atol + fb
        try:
            atol_in = da * mb + db * ma + da * db + da * b.rtol * mb + db * a.rtol * ma
            rtol_in = a.rtol + b.rtol + a.rtol * b.rtol
        except OverflowError:
            return _fp_invalid(out_dtype, "error overflow in mul", may_overflow=True)
        ex_f = (a.exact_frac * b.exact_frac) if (a.exact_frac is not None and b.exact_frac is not None and fa == 0.0 and fb == 0.0) else None
        exact_pt = bool(a.exact_point and b.exact_point and ex_f is not None)
        return _fp_apply_rounding(
            lo, hi, atol_in, rtol_in, out_dtype,
            round_mode=round_mode, ftz_out=ftz,
            exact_point_candidate=exact_pt, exact_frac=ex_f,
        )

    if op == "fma":
        if len(inputs) != 3:
            raise ValueError(f"FP op 'fma' requires 3 inputs, got {len(inputs)}")
        a, b, c = inputs
        # Exact rational fused product + addend outward endpoints so `fma(1+2^-27, 1-2^-27, -1)` never collapses to `[0, 0]`! (#84 #8)
        qa_lo, qa_hi = Fraction(a.lo), Fraction(a.hi)
        qb_lo, qb_hi = Fraction(b.lo), Fraction(b.hi)
        qc_lo, qc_hi = Fraction(c.lo), Fraction(c.hi)
        q_corners = [qa_lo * qb_lo, qa_lo * qb_hi, qa_hi * qb_lo, qa_hi * qb_hi]
        lo = _outward_float_bounds(min(q_corners) + qc_lo)[0]
        hi = _outward_float_bounds(max(q_corners) + qc_hi)[1]
        ma, mb, mc = max(abs(a.lo), abs(a.hi)), max(abs(b.lo), abs(b.hi)), max(abs(c.lo), abs(c.hi))
        fa = _ftz_subnormal_delta(a, ftz)
        fb = _ftz_subnormal_delta(b, ftz)
        fc = _ftz_subnormal_delta(c, ftz)
        da = a.atol + fa
        db = b.atol + fb
        dc = c.atol + fc
        try:
            prod_err = da * mb + db * ma + da * db + (a.rtol + b.rtol + a.rtol * b.rtol) * (ma * mb) + da * b.rtol * mb + db * a.rtol * ma
            c_err = dc + c.rtol * mc
        except OverflowError:
            return _fp_invalid(out_dtype, "error overflow in fma", may_overflow=True)
        ex_f = (
            a.exact_frac * b.exact_frac + c.exact_frac
            if (a.exact_frac is not None and b.exact_frac is not None and c.exact_frac is not None and fa == 0.0 and fb == 0.0 and fc == 0.0)
            else None
        )
        exact_pt = bool(a.exact_point and b.exact_point and c.exact_point and ex_f is not None)
        return _fp_apply_rounding(
            lo, hi, prod_err + c_err, 0.0, out_dtype,
            round_mode=round_mode, ftz_out=ftz,
            exact_point_candidate=exact_pt, exact_frac=ex_f,
        )

    if op == "cvt":
        if len(inputs) != 1:
            raise ValueError(f"FP op 'cvt' requires 1 input, got {len(inputs)}")
        x = inputs[0]
        src_p = _FP_FORMAT_PARAMS[x.dtype]
        dst_p = _FP_FORMAT_PARAMS[out_dtype]
        fx = _ftz_subnormal_delta(x, ftz)
        # Never take lossless shortcut if exact rational literal is NOT representable in out_dtype (e.g. cvt([2**53+1], "fp64")! #73 #4)
        frac_exact_dst = (x.exact_frac is None) or _fraction_is_exact_in_dtype(x.exact_frac, out_dtype, ftz_out=ftz)
        if (
            fx == 0.0
            and not ftz
            and frac_exact_dst
            and dst_p["sig_bits"] >= src_p["sig_bits"]
            and dst_p["max_val"] >= src_p["max_val"]
            and dst_p["min_normal_exp"] <= src_p["min_normal_exp"]
        ):
            return _FPState(x.lo, x.hi, x.atol, x.rtol, out_dtype, exact_point=x.exact_point, exact_frac=x.exact_frac, proved_inexact=x.proved_inexact)
        ex_f = x.exact_frac if (x.exact_frac is not None and fx == 0.0) else None
        exact_pt = bool(x.exact_point and ex_f is not None)
        return _fp_apply_rounding(
            x.lo, x.hi, x.atol, x.rtol, out_dtype,
            round_mode=round_mode, ftz_in_err=fx, ftz_out=ftz,
            exact_point_candidate=exact_pt, exact_frac=ex_f,
        )

    if op in ("exp", "ex2_approx"):
        if len(inputs) != 1:
            raise ValueError(f"FP op '{op}' requires 1 input, got {len(inputs)}")
        x = inputs[0]
        fx = _ftz_subnormal_delta(x, ftz)
        dx = x.atol + x.rtol * max(abs(x.lo), abs(x.hi)) + fx
        base_log = math.log(2.0) if op == "ex2_approx" else 1.0
        work_dt = "fp32" if op == "ex2_approx" else out_dtype
        max_val_work = float(_FP_FORMAT_PARAMS[work_dt]["max_val"])
        max_arg = math.log(max_val_work) / base_log
        if (x.hi + dx) > max_arg:
            return _fp_invalid(
                out_dtype,
                f"{op} upper argument {x.hi + dx:.6g} overflows {work_dt} (limit {max_arg:.4g})",
                may_overflow=True,
            )
        try:
            if op == "ex2_approx":
                # Evaluate exact powers of 2 via math.ldexp (fixes MATH-03: ex2_approx(100) has lo == 2**100 == hi!)
                if x.lo == math.floor(x.lo) and -1074 <= int(x.lo) <= 1023:
                    lo = math.ldexp(1.0, int(x.lo))
                else:
                    lo = math.nextafter(2.0 ** x.lo, -math.inf) if x.lo > -1074.0 else 0.0
                if x.hi == math.floor(x.hi) and -1074 <= int(x.hi) <= 1023:
                    hi = math.ldexp(1.0, int(x.hi))
                else:
                    hi = math.nextafter(2.0 ** x.hi, math.inf)
            else:
                lo = 1.0 if x.lo == 0.0 else (math.nextafter(math.exp(x.lo), -math.inf) if x.lo > -745.0 else 0.0)
                hi = 1.0 if x.hi == 0.0 else math.nextafter(math.exp(x.hi), math.inf)
            lo = max(0.0, lo)
            if base_log * dx > 700.0:
                return _fp_invalid(out_dtype, f"{op} error amplification overflows", may_overflow=True)
            rel_amp = math.expm1(base_log * dx)
            abs_err_in = hi * rel_amp
        except OverflowError:
            return _fp_invalid(out_dtype, f"{op} evaluation overflow", may_overflow=True)
        ulp_m = 2.0 if op == "ex2_approx" else 1.0
        st = _fp_apply_rounding(lo, hi, abs_err_in, 0.0, work_dt, ulp_mult=ulp_m, round_mode=round_mode, ftz_out=ftz)
        if op == "ex2_approx" and out_dtype != "fp32" and st.domain_valid:
            st = _fp_step_op("cvt", [st], out_dtype, ftz=ftz, round_mode=round_mode)
        return st

    if op in ("rcp", "rcp_approx"):
        if len(inputs) != 1:
            raise ValueError(f"FP op '{op}' requires 1 input, got {len(inputs)}")
        x = inputs[0]
        fx = _ftz_subnormal_delta(x, ftz)
        dx = x.atol + x.rtol * max(abs(x.lo), abs(x.hi)) + fx
        pert_lo = x.lo - dx
        pert_hi = x.hi + dx
        if pert_lo <= 0.0 <= pert_hi:
            return _fp_invalid(
                out_dtype,
                f"{op} denominator perturbed interval [{pert_lo:.6g}, {pert_hi:.6g}] contains zero",
                may_overflow=True,
                proved_invalid=(x.lo == 0.0 and x.hi == 0.0),
            )
        try:
            lo, hi = sorted((1.0 / x.lo, 1.0 / x.hi))
            if dx == 0.0:
                # Avoid underflow of `d_ideal_min * d_pert_min` on tiny finite denominators like 1e-200! (#64 #4)
                err_in = 0.0
            else:
                d_pert_min = min(abs(pert_lo), abs(pert_hi))
                d_ideal_min = min(abs(x.lo), abs(x.hi))
                err_in = (dx / d_ideal_min) / d_pert_min
        except (OverflowError, ZeroDivisionError):
            return _fp_invalid(out_dtype, f"{op} sensitivity overflow", may_overflow=True)
        work_dt = "fp32" if op == "rcp_approx" else out_dtype
        ex_f = (Fraction(1, 1) / x.exact_frac) if (op == "rcp" and x.exact_frac is not None and x.exact_frac != 0 and fx == 0.0) else None
        exact_pt = bool(op == "rcp" and x.exact_point and ex_f is not None)
        st = _fp_apply_rounding(
            lo, hi, err_in, 0.0, work_dt,
            ulp_mult=1.0, round_mode=round_mode, ftz_out=ftz,
            exact_point_candidate=exact_pt, exact_frac=ex_f,
        )
        if op == "rcp_approx" and out_dtype != "fp32" and st.domain_valid:
            st = _fp_step_op("cvt", [st], out_dtype, ftz=ftz, round_mode=round_mode)
        return st

    if op in ("rsqrt", "rsqrt_approx"):
        if len(inputs) != 1:
            raise ValueError(f"FP op '{op}' requires 1 input, got {len(inputs)}")
        x = inputs[0]
        fx = _ftz_subnormal_delta(x, ftz)
        dx = x.atol + x.rtol * max(abs(x.lo), abs(x.hi)) + fx
        pert_lo = x.lo - dx
        if pert_lo <= 0.0 or x.lo <= 0.0:
            return _fp_invalid(
                out_dtype,
                f"{op} perturbed lower bound {pert_lo:.6g} is not strictly positive",
                may_overflow=(pert_lo == 0.0),
                proved_invalid=(x.hi <= 0.0),
            )
        try:
            lo = 1.0 / math.sqrt(x.hi)
            hi = 1.0 / math.sqrt(x.lo)
            if dx == 0.0:
                err_in = 0.0
            else:
                err_in = (0.5 * (dx / pert_lo)) / math.sqrt(pert_lo)
        except (OverflowError, ZeroDivisionError):
            return _fp_invalid(out_dtype, f"{op} sensitivity overflow", may_overflow=True)
        work_dt = "fp32" if op == "rsqrt_approx" else out_dtype
        ulp_m = 2.0 if op == "rsqrt_approx" else 1.0
        st = _fp_apply_rounding(lo, hi, err_in, 0.0, work_dt, ulp_mult=ulp_m, round_mode=round_mode, ftz_out=ftz)
        if op == "rsqrt_approx" and out_dtype != "fp32" and st.domain_valid:
            st = _fp_step_op("cvt", [st], out_dtype, ftz=ftz, round_mode=round_mode)
        return st

    if op in ("sqrt", "sqrt_approx"):
        if len(inputs) != 1:
            raise ValueError(f"FP op '{op}' requires 1 input, got {len(inputs)}")
        x = inputs[0]
        fx = _ftz_subnormal_delta(x, ftz)
        dx = x.atol + x.rtol * max(abs(x.lo), abs(x.hi)) + fx
        if (x.lo - dx) < 0.0 or x.lo < 0.0:
            return _fp_invalid(
                out_dtype,
                f"{op} perturbed lower bound {x.lo - dx:.6g} is negative",
                proved_invalid=(x.hi < 0.0),
            )
        lo = math.sqrt(x.lo)
        hi = math.sqrt(x.hi)
        if dx == 0.0:
            err_in = 0.0
        elif (x.lo - dx) > 0.0:
            err_in = min(math.sqrt(dx), dx / (2.0 * math.sqrt(x.lo - dx)))
        else:
            err_in = math.sqrt(dx)
        work_dt = "fp32" if op == "sqrt_approx" else out_dtype
        ulp_m = 2.0 if op == "sqrt_approx" else 1.0
        # Exact rational check for perfect-square binary floats only: check `s^2 == exact_frac`
        ex_f: Fraction | None = None
        if op == "sqrt" and x.exact_frac is not None and fx == 0.0:
            cand_f = Fraction(lo)
            if cand_f * cand_f == x.exact_frac:
                ex_f = cand_f
        exact_pt = bool(op == "sqrt" and x.exact_point and ex_f is not None)
        st = _fp_apply_rounding(
            lo, hi, err_in, 0.0, work_dt,
            ulp_mult=ulp_m, round_mode=round_mode, ftz_out=ftz,
            exact_point_candidate=exact_pt, exact_frac=ex_f,
        )
        if op == "sqrt_approx" and out_dtype != "fp32" and st.domain_valid:
            st = _fp_step_op("cvt", [st], out_dtype, ftz=ftz, round_mode=round_mode)
        return st

    if op == "div":
        if len(inputs) != 2:
            raise ValueError(f"FP op 'div' requires 2 inputs, got {len(inputs)}")
        a, b = inputs
        fa = _ftz_subnormal_delta(a, ftz)
        fb = _ftz_subnormal_delta(b, ftz)
        da = a.atol + a.rtol * max(abs(a.lo), abs(a.hi)) + fa
        db = b.atol + b.rtol * max(abs(b.lo), abs(b.hi)) + fb
        pert_b_lo = b.lo - db
        pert_b_hi = b.hi + db
        if pert_b_lo <= 0.0 <= pert_b_hi:
            return _fp_invalid(
                out_dtype,
                f"div denominator perturbed interval [{pert_b_lo:.6g}, {pert_b_hi:.6g}] contains zero",
                may_overflow=True,
                proved_invalid=(b.lo == 0.0 and b.hi == 0.0),
            )
        try:
            corners = [a.lo / b.lo, a.lo / b.hi, a.hi / b.lo, a.hi / b.hi]
            lo, hi = min(corners), max(corners)
            ma = max(abs(a.lo), abs(a.hi))
            d_pert_min = min(abs(pert_b_lo), abs(pert_b_hi))
            d_ideal_min = min(abs(b.lo), abs(b.hi))
            term1 = 0.0 if da == 0.0 else (da / d_pert_min)
            term2 = 0.0 if (db == 0.0 or ma == 0.0) else ((ma / d_ideal_min) * (db / d_pert_min))
            err_in = term1 + term2
        except (OverflowError, ZeroDivisionError):
            return _fp_invalid(out_dtype, "div evaluation/sensitivity overflow", may_overflow=True)
        ex_f = (a.exact_frac / b.exact_frac) if (a.exact_frac is not None and b.exact_frac is not None and b.exact_frac != 0 and fa == 0.0 and fb == 0.0) else None
        exact_pt = bool(a.exact_point and b.exact_point and ex_f is not None)
        return _fp_apply_rounding(
            lo, hi, err_in, 0.0, out_dtype,
            round_mode=round_mode, ftz_out=ftz,
            exact_point_candidate=exact_pt, exact_frac=ex_f,
        )

    if op in ("max", "min"):
        if len(inputs) != 2:
            raise ValueError(f"FP op '{op}' requires 2 inputs, got {len(inputs)}")
        a, b = inputs
        lo = max(a.lo, b.lo) if op == "max" else min(a.lo, b.lo)
        hi = max(a.hi, b.hi) if op == "max" else min(a.hi, b.hi)
        fa = _ftz_subnormal_delta(a, ftz)
        fb = _ftz_subnormal_delta(b, ftz)
        err_a = a.atol + a.rtol * max(abs(a.lo), abs(a.hi)) + fa
        err_b = b.atol + b.rtol * max(abs(b.lo), abs(b.hi)) + fb
        err_in = max(err_a, err_b)
        dst_p = _FP_FORMAT_PARAMS[out_dtype]
        max_val = float(dst_p["max_val"])
        # Always check overflow against destination format max_val (catches max([100000, 0], "fp16")! MATH-01)
        if max(abs(lo), abs(hi)) + err_in > max_val:
            return _fp_invalid(
                out_dtype,
                f"overflow in {op}: magnitude exceeds {out_dtype} max_val ({max_val:g})",
                may_overflow=True,
                lo=lo,
                hi=hi,
            )
        ex_f = (max(a.exact_frac, b.exact_frac) if op == "max" else min(a.exact_frac, b.exact_frac)) if (a.exact_frac is not None and b.exact_frac is not None and fa == 0.0 and fb == 0.0) else None
        needs_round = (
            ftz
            or any(
                dst_p["sig_bits"] < _FP_FORMAT_PARAMS[x.dtype]["sig_bits"]
                or dst_p["max_val"] < _FP_FORMAT_PARAMS[x.dtype]["max_val"]
                or dst_p["min_normal_exp"] > _FP_FORMAT_PARAMS[x.dtype]["min_normal_exp"]
                for x in (a, b)
            )
            or (ex_f is not None and not _fraction_is_exact_in_dtype(ex_f, out_dtype, ftz_out=ftz))
        )
        if not needs_round:
            return _FPState(
                lo, hi, err_in, 0.0, out_dtype,
                exact_point=(a.exact_point and b.exact_point and err_in == 0.0 and ex_f is not None),
                exact_frac=ex_f if err_in == 0.0 else None,
            )
        exact_pt = bool(a.exact_point and b.exact_point and ex_f is not None and err_in == 0.0)
        return _fp_apply_rounding(
            lo, hi, err_in, 0.0, out_dtype,
            round_mode=round_mode, ftz_out=ftz,
            exact_point_candidate=exact_pt, exact_frac=ex_f,
        )

    if op in ("sin_approx", "cos_approx", "sin", "cos"):
        if len(inputs) != 1:
            raise ValueError(f"FP op '{op}' requires 1 input, got {len(inputs)}")
        x = inputs[0]
        fx = _ftz_subnormal_delta(x, ftz)
        dx = x.atol + x.rtol * max(abs(x.lo), abs(x.hi)) + fx
        if x.lo == x.hi:
            v = math.sin(x.lo) if op.startswith("sin") else math.cos(x.lo)
            lo, hi = v, v
        else:
            lo, hi = -1.0, 1.0
        work_dt = "fp32" if op.endswith("_approx") else out_dtype
        ulp_m = 4.0 if op.endswith("_approx") else 1.0
        st = _fp_apply_rounding(lo, hi, dx, 0.0, work_dt, ulp_mult=ulp_m, round_mode=round_mode, ftz_out=ftz)
        if op.endswith("_approx") and out_dtype != "fp32" and st.domain_valid:
            st = _fp_step_op("cvt", [st], out_dtype, ftz=ftz, round_mode=round_mode)
        return st

    if op in ("lg2", "lg2_approx", "log", "log2"):
        if len(inputs) != 1:
            raise ValueError(f"FP op '{op}' requires 1 input, got {len(inputs)}")
        x = inputs[0]
        fx = _ftz_subnormal_delta(x, ftz)
        dx = x.atol + x.rtol * max(abs(x.lo), abs(x.hi)) + fx
        pert_lo = x.lo - dx
        if pert_lo <= 0.0 or x.lo <= 0.0:
            return _fp_invalid(out_dtype, f"{op} perturbed lower bound {pert_lo:.6g} is not strictly positive")
        scale = 1.0 / math.log(2.0) if op in ("lg2", "lg2_approx", "log2") else 1.0
        lo = math.log(x.lo) * scale
        hi = math.log(x.hi) * scale
        err_in = 0.0 if dx == 0.0 else ((dx / pert_lo) * scale)
        work_dt = "fp32" if op.endswith("_approx") else out_dtype
        ulp_m = 2.0 if op.endswith("_approx") else 1.0
        st = _fp_apply_rounding(lo, hi, err_in, 0.0, work_dt, ulp_mult=ulp_m, round_mode=round_mode, ftz_out=ftz)
        if op.endswith("_approx") and out_dtype != "fp32" and st.domain_valid:
            st = _fp_step_op("cvt", [st], out_dtype, ftz=ftz, round_mode=round_mode)
        return st

    raise ValueError(
        f"Unsupported FP op {op_name!r}; supported: input, add, sub, mul, fma, cvt, "
        "exp, ex2_approx, rcp, rcp_approx, rsqrt, rsqrt_approx, sqrt, sqrt_approx, div, max, min, sin, cos, sin_approx, cos_approx, lg2, lg2_approx"
    )


def _apply_permutation_invariant_atomics(state: _FPState, atomic_writers: int, accum_dtype: str) -> _FPState:
    """Order-independent atomic summation error bound accounting for cancellation & admitted machine writer magnitude (MATH-05)."""
    if atomic_writers <= 1:
        return state
    if not state.domain_valid or state.may_overflow or state.lo is None or state.hi is None or state.atol is None or state.rtol is None:
        return _fp_invalid(accum_dtype, state.domain_issue or "invalid state in atomic reduction", may_overflow=state.may_overflow)

    spec = _FP_FORMAT_PARAMS[accum_dtype]
    u_acc = float(spec["u"])
    sub_floor = float(spec["sub_floor"])
    max_val = float(spec["max_val"])

    m = int(atomic_writers)
    theta_m, ovf = _accum_factor(m - 1, u_acc)
    if ovf or theta_m is None:
        return _fp_invalid(accum_dtype, f"atomic accumulation factor overflows for m={m} in {accum_dtype}", may_overflow=True)

    s_part = max(abs(state.lo), abs(state.hi))
    in_err_each = state.atol + state.rtol * s_part
    # Charge summation rounding against the MACHINE writer magnitude `s_mach = s_part + in_err_each`! (Fixes #61 #4, MATH-05!)
    s_mach = s_part + in_err_each
    lo = state.lo * float(m)
    hi = state.hi * float(m)
    s_abs_mach = float(m) * s_mach
    atol_out = float(m) * in_err_each + theta_m * s_abs_mach + float(m) * sub_floor * (1.0 + theta_m)
    pert_max = float(m) * s_part + atol_out
    if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(atol_out)) or pert_max > max_val:
        return _fp_invalid(
            accum_dtype,
            f"atomic reduction overflows {accum_dtype} max_val ({max_val:g})",
            may_overflow=True,
            lo=lo,
            hi=hi,
        )
    return _FPState(lo, hi, atol_out, 0.0, accum_dtype, exact_point=False)


def _evaluate_spec_tol_detail(
    state: _FPState,
    spec_tol: dict[str, Any] | None,
    input_bound: float,
) -> tuple[bool | None, float | None, str]:
    """Evaluate Table 3 spec_tol using exact `Fraction` boundary comparisons (MATH-06, MATH-22)."""
    if spec_tol is None:
        return None, None, "not_checked"
    if not state.domain_valid or state.may_overflow or state.lo is None or state.hi is None or state.atol is None or state.rtol is None:
        return False, None, ("refuted" if state.proved_invalid else "unproved")

    def _safe_margin_float(m_frac: Fraction) -> float | None:
        try:
            mf = float(m_frac)
        except OverflowError:
            return None
        return mf if math.isfinite(mf) else None

    mode = spec_tol["mode"]
    y_max = max(abs(state.lo), abs(state.hi))
    y_min = 0.0 if (state.lo <= 0.0 <= state.hi) else min(abs(state.lo), abs(state.hi))

    f_atol = Fraction(state.atol)
    f_rtol = Fraction(state.rtol)
    f_ymax = Fraction(y_max)
    f_ymin = Fraction(y_min)

    if mode == "equal":
        if f_atol == 0 and f_rtol == 0:
            return True, 0.0, "proved"
        max_err_f = f_atol + f_rtol * f_ymax
        # Reserve `refuted` ONLY for proved-inexact points, never transcendental upper bounds like exp(0) (MATH-22!)
        status = "refuted" if state.proved_inexact else "unproved"
        return False, _safe_margin_float(-max_err_f), status

    if mode == "allclose":
        req_a = Fraction(float(spec_tol["atol"]))
        req_r = Fraction(float(spec_tol["rtol"]))
        m_lo = (req_a + req_r * f_ymin) - (f_atol + f_rtol * f_ymin)
        m_hi = (req_a + req_r * f_ymax) - (f_atol + f_rtol * f_ymax)
        margin_f = m_lo if m_lo <= m_hi else m_hi
        if margin_f >= 0:
            return True, _safe_margin_float(margin_f), "proved"
        return False, _safe_margin_float(margin_f), "unproved"

    # mode == "scaled": exact rational comparison preserving explicit scale & avoiding 1-ULP false passes! (MATH-06)
    explicit_scale = spec_tol.get("scale")
    scale_f = Fraction(float(explicit_scale)) if explicit_scale is not None else Fraction(max(y_max, float(input_bound)))
    allowance_f = Fraction(float(spec_tol["floor"])) + Fraction(float(spec_tol["tol"])) * scale_f
    max_abs_err_f = f_atol + f_rtol * f_ymax
    margin_f = allowance_f - max_abs_err_f
    if margin_f >= 0:
        return True, _safe_margin_float(margin_f), "proved"
    return False, _safe_margin_float(margin_f), "unproved"


def _evaluate_spec_tol(
    state: _FPState,
    spec_tol: dict[str, Any] | None,
    input_bound: float,
) -> tuple[bool | None, float | None]:
    within_tol, margin, _ = _evaluate_spec_tol_detail(state, spec_tol, input_bound)
    return within_tol, margin


def _eval_named_fp_pattern(
    kind: str,
    dtype: str,
    accum_dtype: str,
    reduction_len: int,
    input_bound: float,
    approx_exp: bool,
    atomic_writers: int,
    *,
    head_dim: int | None = None,
    score_scale: float | None = None,
) -> tuple[_FPState, list[dict[str, Any]]]:
    """Evaluate inductive FP round-off bounds for standard ML kernel patterns (Section 4.4)."""
    k = kind.strip().lower()
    p_acc = _FP_FORMAT_PARAMS[accum_dtype]
    u_acc = float(p_acc["u"])
    sub_acc = float(p_acc["sub_floor"])
    b = float(input_bound)
    n_len = int(reduction_len)
    trace: list[dict[str, Any]] = []

    def _rec(step: str, st: _FPState) -> _FPState:
        trace.append({
            "step": step,
            "dtype": st.dtype,
            "lo": st.lo,
            "hi": st.hi,
            "atol": st.atol,
            "rtol": st.rtol,
            "domain_valid": st.domain_valid,
            "may_overflow": st.may_overflow,
        })
        return st

    def _finish_output(acc_st: _FPState) -> _FPState:
        st = acc_st
        if atomic_writers > 1 and st.domain_valid:
            st = _rec(f"atomic_add_x{atomic_writers}", _apply_permutation_invariant_atomics(st, atomic_writers, accum_dtype))
        if st.domain_valid and st.dtype != dtype:
            st = _rec(f"cvt_out_{dtype}", _fp_step_op("cvt", [st], dtype))
        return st

    if k == "rope":
        rk_l = _FPState(-b, b, 0.0, 0.0, accum_dtype)
        rk_r = _FPState(-b, b, 0.0, 0.0, accum_dtype)
        c_in = _FPState(-1.0, 1.0, 0.0, 0.0, accum_dtype)
        s_in = _FPState(-1.0, 1.0, 0.0, 0.0, accum_dtype)
        tx = _rec("mul_cos", _fp_step_op("mul", [rk_l, c_in], accum_dtype))
        ty = _rec("mul_sin", _fp_step_op("mul", [rk_r, s_in], accum_dtype))
        tz = _rec("sub_rot", _fp_step_op("sub", [tx, ty], accum_dtype))
        return _finish_output(tz), trace

    if k in ("gemm", "conv2d"):
        theta_k, ovf = _accum_factor(n_len, u_acc)
        if ovf or theta_k is None:
            out = _rec(f"{k}_dot_k{n_len}", _fp_invalid(accum_dtype, f"{k} accumulation factor overflows for K={n_len}", may_overflow=True))
            return out, trace
        bound_mag = b * b * float(n_len)
        acc = _rec(
            f"{k}_dot_k{n_len}",
            _fp_apply_rounding(-bound_mag, bound_mag, theta_k * bound_mag + float(n_len) * sub_acc, 0.0, accum_dtype, ulp_mult=0.0),
        )
        if k == "conv2d" and acc.domain_valid:
            bias = _FPState(-b, b, 0.0, 0.0, accum_dtype)
            acc = _rec("conv_bias_add", _fp_step_op("add", [acc, bias], accum_dtype))
        return _finish_output(acc), trace

    if k == "reduction":
        if n_len == 1:
            acc = _rec("identity", _FPState(-b, b, 0.0, 0.0, accum_dtype))
        else:
            theta_n, ovf = _accum_factor(n_len - 1, u_acc)
            if ovf or theta_n is None:
                out = _rec(f"sum_n{n_len}", _fp_invalid(accum_dtype, f"reduction overflows for n={n_len}", may_overflow=True))
                return out, trace
            mag = b * float(n_len)
            acc = _rec(
                f"sum_n{n_len}",
                _fp_apply_rounding(-mag, mag, theta_n * mag + float(n_len) * sub_acc, 0.0, accum_dtype, ulp_mult=0.0),
            )
        return _finish_output(acc), trace

    if k == "online_softmax":
        m_st = _rec("row_max", _FPState(-b, b, 0.0, 0.0, accum_dtype))
        shifted_raw = _rec("sub_max", _fp_step_op("sub", [_FPState(-b, b, 0.0, 0.0, accum_dtype), m_st], accum_dtype))
        if not shifted_raw.domain_valid:
            return shifted_raw, trace
        # x_i - max(x) <= 0 always holds mathematically
        shifted = _FPState(max(-2.0 * b, shifted_raw.lo), 0.0, shifted_raw.atol, shifted_raw.rtol, accum_dtype)
        if approx_exp:
            log2e = _FPState(math.log2(math.e), math.log2(math.e), 0.0, 0.0, accum_dtype)
            scaled_x = _rec("mul_log2e", _fp_step_op("mul", [shifted, log2e], accum_dtype))
            p_st = _rec("ex2_approx", _fp_step_op("ex2_approx", [scaled_x], accum_dtype))
        else:
            p_st = _rec("exp_exact", _fp_step_op("exp", [shifted], accum_dtype))
        if not p_st.domain_valid:
            return p_st, trace
        p_st = _FPState(max(0.0, min(p_st.lo, 1.0)), min(p_st.hi, 1.0), p_st.atol, p_st.rtol, accum_dtype)
        theta_n, ovf = _accum_factor(max(1, n_len - 1), u_acc)
        if ovf or theta_n is None:
            return _fp_invalid(accum_dtype, f"softmax denominator accumulation overflows for n={n_len}", may_overflow=True), trace
        sum_atol = float(n_len) * (p_st.atol + p_st.rtol) + theta_n * float(n_len) + float(n_len) * sub_acc
        denom = _rec(
            f"sum_exp_n{n_len}",
            _fp_apply_rounding(1.0, float(n_len), sum_atol, 0.0, accum_dtype, ulp_mult=0.0),
        )
        norm = _rec("div_norm", _fp_step_op("div", [p_st, denom], accum_dtype))
        if norm.domain_valid:
            norm = _FPState(max(0.0, norm.lo), min(1.0, norm.hi), norm.atol, norm.rtol, accum_dtype)
        return _finish_output(norm), trace

    if k == "lse_reduce":
        # FlashDecoding split-KV LSE merge: O = sum_{s=1}^S softmax(LSE_s) * O_part_s, O_part_s in [-b, b] (MATH-08)
        w_st, sub_tr = _eval_named_fp_pattern("online_softmax", accum_dtype, accum_dtype, n_len, b, approx_exp, 1)
        trace.extend(sub_tr)
        if not w_st.domain_valid or w_st.atol is None or w_st.rtol is None:
            return w_st, trace
        theta_s, ovf = _accum_factor(max(1, n_len - 1), u_acc)
        if ovf or theta_s is None:
            return _fp_invalid(accum_dtype, f"lse_reduce accumulation overflows for split_kv={n_len}", may_overflow=True), trace
        # Weights sum to 1 and each O_part_s in [-b, b], so ideal output lies in [-b, b]!
        w_err = w_st.atol + w_st.rtol
        # Each term w_s * O_part_s has error <= w_err * b + u_acc * b; sum over S splits with cancellation bound <= theta_s * b
        o_atol = float(n_len) * w_err * b + (theta_s + u_acc) * b + float(n_len) * sub_acc
        o_st = _rec(
            f"lse_weighted_sum_s{n_len}",
            _fp_apply_rounding(-b, b, o_atol, 0.0, accum_dtype, ulp_mult=0.0),
        )
        return _finish_output(o_st), trace

    if k == "flash_attention":
        # Separate QK^T head dimension `d_head` from KV sequence length `n_kv` and honor explicit `score_scale` (MATH-07, MATH-08)!
        d_head = int(head_dim) if head_dim is not None else n_len
        n_kv = n_len
        eff_scale = abs(float(score_scale)) if score_scale is not None else (1.0 / math.sqrt(float(max(1, d_head))))
        theta_d, ovf_d = _accum_factor(d_head, u_acc)
        if ovf_d or theta_d is None:
            return _fp_invalid(accum_dtype, f"QK^T dot product overflows for d_head={d_head}", may_overflow=True), trace
        # True unclipped score bound: |q . k * scale| <= d * b^2 * scale (MATH-07/08!)
        s_mag = b * b * float(d_head) * eff_scale
        score_st = _rec(
            f"qk_dot_d{d_head}",
            _fp_apply_rounding(-s_mag, s_mag, theta_d * s_mag + float(d_head) * sub_acc, u_acc, accum_dtype, ulp_mult=0.0),
        )
        if not score_st.domain_valid:
            return score_st, trace
        # Shifted score s - max(s) <= 0 => exp(shifted) in [0, 1] without clipping s_mag!
        shift_atol = (1.0 + u_acc) * 2.0 * (score_st.atol + score_st.rtol * s_mag) + sub_acc
        shifted = _FPState(-2.0 * s_mag, 0.0, shift_atol, u_acc, accum_dtype)
        if approx_exp:
            log2e = _FPState(math.log2(math.e), math.log2(math.e), 0.0, 0.0, accum_dtype)
            scaled_x = _rec("mul_log2e", _fp_step_op("mul", [shifted, log2e], accum_dtype))
            p_st = _rec("ex2_approx", _fp_step_op("ex2_approx", [scaled_x], accum_dtype))
        else:
            p_st = _rec("exp_exact", _fp_step_op("exp", [shifted], accum_dtype))
        if not p_st.domain_valid:
            return p_st, trace
        p_st = _FPState(max(0.0, min(p_st.lo, 1.0)), min(p_st.hi, 1.0), p_st.atol, p_st.rtol, accum_dtype)
        theta_kv, ovf_kv = _accum_factor(n_kv, u_acc)
        if ovf_kv or theta_kv is None:
            return _fp_invalid(accum_dtype, f"PV accumulation overflows for n_kv={n_kv}", may_overflow=True), trace
        # Online-softmax rescaled PV output O = sum_j P_j V_j lies in [-b, b] since sum_j P_j = 1 and V_j in [-b, b]
        pv_atol = (p_st.atol + p_st.rtol) * b * float(n_kv) + theta_kv * b + float(n_kv) * sub_acc
        pv_rtol = p_st.rtol + theta_kv + u_acc
        o_acc = _rec(
            f"pv_online_accum_n{n_kv}",
            _fp_apply_rounding(-b, b, pv_atol, pv_rtol, accum_dtype, ulp_mult=0.0),
        )
        return _finish_output(o_acc), trace

    if k == "layernorm":
        eps = 1e-5
        theta_n, ovf = _accum_factor(n_len, u_acc)
        if ovf or theta_n is None:
            return _fp_invalid(accum_dtype, f"layernorm reduction overflows for n={n_len}", may_overflow=True), trace
        mean_st = _rec(
            f"mean_n{n_len}",
            _fp_apply_rounding(-b, b, theta_n * b + float(n_len) * sub_acc, u_acc, accum_dtype, ulp_mult=0.0),
        )
        centered = _rec("sub_mean", _fp_step_op("sub", [_FPState(-b, b, 0.0, 0.0, accum_dtype), mean_st], accum_dtype))
        if not centered.domain_valid:
            return centered, trace
        sq = _rec("sq_centered", _fp_step_op("mul", [centered, centered], accum_dtype))
        if not sq.domain_valid:
            return sq, trace
        var_hi = (sq.hi if sq.hi is not None else 4.0 * b * b) + eps
        var_atol = (sq.atol or 0.0) + (sq.rtol or 0.0) * var_hi + theta_n * var_hi + float(n_len) * sub_acc
        var_st = _rec(
            "var_plus_eps",
            _fp_apply_rounding(eps, var_hi, var_atol, u_acc, accum_dtype, ulp_mult=0.0),
        )
        # Note: if var_atol >= eps, rsqrt cannot exclude <= 0 -> mark domain invalid unless eps dominates!
        inv_std = _rec("rsqrt_var", _fp_step_op("rsqrt_approx" if approx_exp else "rsqrt", [var_st], accum_dtype))
        if not inv_std.domain_valid:
            # Conservative fallback when variance error exceeds eps: report honestly!
            return inv_std, trace
        norm_raw = _rec("mul_inv_std", _fp_step_op("mul", [centered, inv_std], accum_dtype))
        if not norm_raw.domain_valid:
            return norm_raw, trace
        # Exact mathematical range of unit-variance standardized vector of length n is [-sqrt(n-1), sqrt(n-1)] (MATH-07!)
        y_max = math.sqrt(max(1.0, float(n_len) - 1.0)) if n_len > 1 else 0.0
        norm = _FPState(
            max(norm_raw.lo, -y_max),
            min(norm_raw.hi, y_max),
            norm_raw.atol,
            norm_raw.rtol,
            accum_dtype,
        )
        return _finish_output(norm), trace

    if k == "elementwise":
        a_st = _FPState(-b, b, 0.0, 0.0, accum_dtype)
        b_st = _FPState(-b, b, 0.0, 0.0, accum_dtype)
        c_st = _FPState(-b, b, 0.0, 0.0, accum_dtype)
        acc = _rec("fma_elem", _fp_step_op("fma", [a_st, b_st, c_st], accum_dtype))
        return _finish_output(acc), trace

    raise ValueError(
        f"Unknown kernel FP pattern {kind!r}; supported: gemm, flash_attention, online_softmax, "
        "lse_reduce, reduction, layernorm, rope, conv2d, elementwise"
    )


def infer_fp_error_bound(
    kind_or_ops: str | list[dict[str, Any]],
    *,
    dtype: str = "bf16",
    accum_dtype: str = "fp32",
    reduction_len: int = 128,
    input_bound: float = 6.0,
    approx_exp: bool = False,
    atomic_writers: int = 1,
    spec_tol: dict[str, Any] | None = None,
    head_dim: int | None = None,
    score_scale: float | None = None,
) -> dict[str, Any]:
    """Infer sound inductive floating-point round-off bounds (TensorLean Section 4.4, Eqs. 1-7 & Tables 2-3)."""
    dt = _normalize_fp_dtype(dtype, "dtype")
    acc_dt = _normalize_fp_dtype(accum_dtype, "accum_dtype")
    red_len = _validate_positive_int(reduction_len, "reduction_len", max_val=_MAX_REDUCTION_LEN)
    n_atom = _validate_positive_int(atomic_writers, "atomic_writers", max_val=_MAX_REDUCTION_LEN)
    in_bnd = _validate_input_bound(input_bound, "input_bound", allow_zero=True)
    if not isinstance(approx_exp, bool):
        raise ValueError(f"approx_exp must be a bool, got {approx_exp!r}")
    h_dim = _validate_positive_int(head_dim, "head_dim", max_val=_MAX_REDUCTION_LEN) if head_dim is not None else None
    sc_scale: float | None = None
    if score_scale is not None:
        if isinstance(score_scale, bool) or not isinstance(score_scale, (int, float)):
            raise ValueError(f"score_scale must be a finite number, got {score_scale!r}")
        fv_sc = float(score_scale)
        if not math.isfinite(fv_sc):
            raise ValueError(f"score_scale must be finite, got {score_scale!r}")
        sc_scale = fv_sc
    norm_tol = _validate_spec_tol(spec_tol)

    if isinstance(kind_or_ops, str):
        kind_label = kind_or_ops.strip().lower()
        final_st, trace = _eval_named_fp_pattern(
            kind_label, dt, acc_dt, red_len, in_bnd, approx_exp, n_atom, head_dim=h_dim, score_scale=sc_scale
        )
    elif isinstance(kind_or_ops, list):
        if not kind_or_ops:
            raise ValueError("kind_or_ops op list must be non-empty")
        kind_label = "op_dag"
        env: dict[str, _FPState] = {}
        trace = []
        last_st: _FPState | None = None
        for idx, item in enumerate(kind_or_ops):
            if not isinstance(item, dict) or "op" not in item:
                raise ValueError(f"ops[{idx}] must be a dict containing 'op'")
            op_name = str(item["op"]).strip().lower()
            name = str(item.get("name", f"v{idx}"))
            op_dt = _normalize_fp_dtype(str(item.get("dtype", item.get("dst_dtype", acc_dt))), f"ops[{idx}].dtype")
            op_ftz = bool(item.get("ftz", False))
            op_rm = str(item.get("round_mode", "rn"))
            if op_name == "input":
                raw_lo = item.get("lo", -in_bnd)
                raw_hi = item.get("hi", in_bnd)
                if isinstance(raw_lo, bool) or not isinstance(raw_lo, (int, float)):
                    raise ValueError(f"ops[{idx}]: invalid lo {raw_lo!r}")
                if isinstance(raw_hi, bool) or not isinstance(raw_hi, (int, float)):
                    raise ValueError(f"ops[{idx}]: invalid hi {raw_hi!r}")
                if isinstance(raw_lo, float) and not math.isfinite(raw_lo):
                    raise ValueError(f"ops[{idx}]: non-finite lo")
                if isinstance(raw_hi, float) and not math.isfinite(raw_hi):
                    raise ValueError(f"ops[{idx}]: non-finite hi")
                # Compare original exact endpoints BEFORE float conversion so `[2^53, 2^53+1]` never collapses to `[2^53, 2^53]`! (#83 #10)
                lo_q = Fraction(raw_lo)
                hi_q = Fraction(raw_hi)
                if lo_q > hi_q:
                    raise ValueError(f"ops[{idx}]: lo ({raw_lo}) > hi ({raw_hi})")
                lo_v = _outward_float_bounds(lo_q)[0]
                hi_v = _outward_float_bounds(hi_q)[1]
                if not (math.isfinite(lo_v) and math.isfinite(hi_v)):
                    raise ValueError(f"ops[{idx}]: non-finite outward lo/hi")
                a0 = float(item.get("atol", 0.0))
                r0 = float(item.get("rtol", 0.0))
                if not (math.isfinite(a0) and math.isfinite(r0)) or a0 < 0.0 or r0 < 0.0:
                    raise ValueError(f"ops[{idx}]: invalid input atol/rtol")
                # Check overflow & representability of declared input against `op_dt` (MATH-01, #73 #4, #83 #10)
                max_dt_q = Fraction(_FP_FORMAT_PARAMS[op_dt]["max_val"])
                if max(abs(lo_q), abs(hi_q)) > max_dt_q:
                    st = _fp_invalid(
                        op_dt, f"input range exceeds {op_dt} max_val",
                        may_overflow=True, lo=lo_v, hi=hi_v, proved_invalid=(lo_q == hi_q),
                    )
                elif lo_q == hi_q and a0 == 0.0 and r0 == 0.0:
                    if _fraction_is_exact_in_dtype(lo_q, op_dt):
                        fv_ex = float(lo_q)
                        st = _FPState(fv_ex, fv_ex, 0.0, 0.0, op_dt, exact_point=True, exact_frac=lo_q)
                    else:
                        # Non-representable mathematical singleton declared into `op_dt` (e.g. `1+2^-11` in fp16):
                        st = _fp_apply_rounding(lo_v, hi_v, 0.0, 0.0, op_dt, exact_point_candidate=True, exact_frac=lo_q)
                elif a0 == 0.0 and r0 == 0.0 and (not _fraction_is_exact_in_dtype(lo_q, op_dt) or not _fraction_is_exact_in_dtype(hi_q, op_dt)):
                    # Non-singleton declared mathematical interval containing non-representable endpoints (e.g. `[2^53, 2^53+1]` in fp64):
                    # charge initial destination quantization error instead of zero! (#83 #10)
                    st = _fp_apply_rounding(lo_v, hi_v, 0.0, 0.0, op_dt, exact_point_candidate=False, exact_frac=None)
                else:
                    st = _FPState(lo_v, hi_v, a0, r0, op_dt, exact_point=False, exact_frac=None)
            elif op_name == "sum_reduce":
                # Connected reduction node inside an op-DAG (used by Triton `tl.sum` so outer ops like `* 1e38` are NEVER dropped! #83 #5, #84 #3)
                raw_args = item.get("args", [])
                if not isinstance(raw_args, list) or len(raw_args) != 1 or not isinstance(raw_args[0], str) or raw_args[0] not in env:
                    raise ValueError(f"ops[{idx}]: sum_reduce requires 1 variable arg")
                k_red = _validate_positive_int(item.get("reduction_len", red_len), f"ops[{idx}].reduction_len", max_val=_MAX_REDUCTION_LEN)
                st = _apply_permutation_invariant_atomics(env[raw_args[0]], k_red, op_dt) if k_red > 1 else _fp_step_op("cvt", [env[raw_args[0]]], op_dt, ftz=op_ftz, round_mode=op_rm)
            else:
                raw_args = item.get("args", [])
                if not isinstance(raw_args, list):
                    raise ValueError(f"ops[{idx}].args must be a list")
                in_states: list[_FPState] = []
                for arg in raw_args:
                    if isinstance(arg, str):
                        if arg not in env:
                            raise ValueError(f"ops[{idx}] references unknown variable {arg!r}")
                        in_states.append(env[arg])
                    elif isinstance(arg, (int, float)) and not isinstance(arg, bool):
                        fv = float(arg)
                        if not math.isfinite(fv):
                            raise ValueError(f"ops[{idx}] contains non-finite literal {arg!r}")
                        lit_f = Fraction(arg) if isinstance(arg, int) else Fraction(fv)
                        lo_l, hi_l = _outward_float_bounds(lit_f)
                        in_states.append(_FPState(lo_l, hi_l, 0.0, 0.0, "fp64", exact_point=True, exact_frac=lit_f))
                    else:
                        raise ValueError(f"ops[{idx}] unsupported arg {arg!r}")
                if not in_states:
                    in_states = [_FPState(-in_bnd, in_bnd, 0.0, 0.0, dt)]
                st = _fp_step_op(op_name, in_states, op_dt, ftz=op_ftz, round_mode=op_rm)
            env[name] = st
            last_st = st
            trace.append({
                "step": f"{name}:{op_name}",
                "dtype": st.dtype,
                "lo": st.lo,
                "hi": st.hi,
                "atol": st.atol,
                "rtol": st.rtol,
                "domain_valid": st.domain_valid,
                "may_overflow": st.may_overflow,
            })
        assert last_st is not None
        final_st = _apply_permutation_invariant_atomics(last_st, n_atom, acc_dt) if n_atom > 1 else last_st
    else:
        raise ValueError(f"kind_or_ops must be a str or list[dict], got {type(kind_or_ops).__name__}")

    within_tol, tol_margin, tol_status = _evaluate_spec_tol_detail(final_st, norm_tol, in_bnd)
    if (
        final_st.domain_valid
        and not final_st.may_overflow
        and final_st.lo is not None
        and final_st.hi is not None
        and final_st.atol is not None
        and final_st.rtol is not None
    ):
        max_abs_y = max(abs(final_st.lo), abs(final_st.hi))
        max_total_err: float | None = final_st.atol + final_st.rtol * max_abs_y
        if not math.isfinite(max_total_err):
            max_total_err = None
            final_st = _fp_invalid(final_st.dtype, "total error magnitude overflows IEEE float64", may_overflow=True)
            within_tol, tol_margin, tol_status = _evaluate_spec_tol_detail(final_st, norm_tol, in_bnd)
    else:
        max_total_err = None

    return _ensure_json_finite({
        "kind": kind_label,
        "dtype": dt,
        "accum_dtype": acc_dt,
        "reduction_len": red_len,
        "head_dim": h_dim if kind_label == "flash_attention" else None,
        "score_scale": sc_scale if kind_label == "flash_attention" else None,
        "input_bound": in_bnd,
        "approx_exp": approx_exp,
        "atomic_writers": n_atom,
        "permutation_invariant": True,
        "domain_valid": bool(final_st.domain_valid),
        "may_overflow": bool(final_st.may_overflow),
        "domain_issue": final_st.domain_issue,
        "lo": final_st.lo,
        "hi": final_st.hi,
        "atol": final_st.atol,
        "rtol": final_st.rtol,
        "max_total_error": max_total_err,
        "spec_tol": norm_tol,
        "within_tol": within_tol,
        "tol_status": tol_status,
        "tol_margin": tol_margin,
        "trace": trace,
    })


# ---------------------------------------------------------------------------
# Pillar 2: Z3 Symbolic Witnesses (int32 offset, reachable loop wrap, TMA overlap)
# ---------------------------------------------------------------------------


def _try_import_z3() -> Any | None:
    try:
        import z3  # type: ignore
        return z3
    except Exception:
        return None


def _signed32(val: int) -> int:
    v = val & 0xFFFFFFFF
    return v - 0x100000000 if v >= 0x80000000 else v


def _z3_check_int32_offset(
    max_dim: int,
    *,
    const_idx: int | None = None,
    const_stride: int | None = None,
    const_add: int = 0,
    shift_bits: int = 0,
    use_z3: bool = True,
    max_idx: int | None = None,
    max_stride: int | None = None,
    min_idx: int | None = None,
    add_range: tuple[int, int] | None = None,
    enforce_dim_bounds: bool = True,
) -> tuple[dict[str, Any] | None, str]:
    """Query whether signed 32-bit `((idx * stride) + add) << shift_bits` disagrees with exact unbounded integer math.

    Fixes MATH-10, MATH-13 & #73 #6:
    - Exact reference uses unbounded Python/Z3 `Int` (never wraps at 64 bits!).
    - Preserves explicit signed literal `const_idx` / `const_stride` (e.g. `-65536 * 65536` or `p * (-1)`) without
      overwriting them with positive dimension assumptions!
    - Supports symbolic `add_range=(lo, hi)` and full `shift_bits`.
    - Evaluates BOTH signed extrema (positive & negative overflow) identically in Z3 and `static_fallback`.
    """
    idx_lo = 0 if min_idx is None else int(min_idx)
    idx_lim = int(max_idx) if max_idx is not None else int(max_dim)
    stride_lim = int(max_stride) if max_stride is not None else int(max_dim)
    if const_idx is None and idx_lim <= idx_lo:
        return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")
    if const_stride is None and stride_lim <= 0:
        return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")
    if const_stride == 0:
        # Multiplying by constant 0 cannot overflow unless const_add / add_range itself overflows
        if add_range is None and _INT32_MIN <= int(const_add) <= _INT32_MAX:
            exact_0 = int(const_add) * (1 << max(0, int(shift_bits)))
            if _INT32_MIN <= exact_0 <= _INT32_MAX:
                return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")
    sh = max(0, int(shift_bits))
    add_c = int(const_add)

    # Validate explicit `const_idx` against dimension bounds unless caller asserts hardcoded literal operands
    if enforce_dim_bounds and const_idx is not None:
        lo_chk = idx_lo if min_idx is not None else -idx_lim
        if not (lo_chk <= const_idx < idx_lim):
            return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")

    z3 = _try_import_z3() if use_z3 else None
    if z3 is not None:
        s = z3.Solver()
        s.set("timeout", 2000)
        idx_i = z3.Int("idx")
        stride_i = z3.Int("stride")
        add_i = z3.Int("add_val")
        if const_idx is not None:
            s.add(idx_i == int(const_idx))
        else:
            s.add(idx_i >= idx_lo, idx_i < idx_lim)
        if const_stride is not None:
            s.add(stride_i == int(const_stride))
        else:
            s.add(stride_i >= 1, stride_i <= stride_lim)
        if add_range is not None:
            s.add(add_i >= int(add_range[0]), add_i <= int(add_range[1]))
        else:
            s.add(add_i == add_c)

        pre_i = idx_i * stride_i + add_i
        exact_i = pre_i * (1 << sh)
        s.add(z3.Or(pre_i > _INT32_MAX, pre_i < _INT32_MIN, exact_i > _INT32_MAX, exact_i < _INT32_MIN))

        res = s.check()
        if res == z3.sat:
            m = s.model()
            iv = int(m[idx_i].as_long())
            sv = int(m[stride_i].as_long())
            av = int(m[add_i].as_long())
            exact_val = (iv * sv + av) * (1 << sh)
            pre_bv = _signed32(iv * sv + av)
            bv_val = 0 if sh >= 32 else _signed32(pre_bv << sh)
            return (
                {
                    "idx": iv,
                    "stride": sv,
                    "const_add": av,
                    "shift_bits": sh,
                    "wrapped_i32": bv_val,
                    "wrapped_offset_i32": bv_val,
                    "exact_offset_int": exact_val,
                    "exact_offset_i64": exact_val,
                    "solver": "z3",
                },
                "z3",
            )
        if res == z3.unknown:
            return None, "z3_unknown"
        return None, "z3"

    # Deterministic pure-Python fallback checking ALL signed extrema (positive & negative overflow parity with Z3!)
    cand_idxs = [int(const_idx)] if const_idx is not None else sorted(set([idx_lo, idx_lim - 1]))
    cand_strides = [int(const_stride)] if const_stride is not None else sorted(set([1, stride_lim]))
    cand_adds = [int(add_range[0]), int(add_range[1])] if add_range is not None else [add_c]
    for iv in reversed(cand_idxs):
        for sv in reversed(cand_strides):
            for av in reversed(cand_adds):
                pre_val = iv * sv + av
                exact_val = pre_val * (1 << sh)
                pre_bv = _signed32(pre_val)
                bv_val = 0 if sh >= 32 else _signed32(pre_bv << sh)
                if pre_val > _INT32_MAX or pre_val < _INT32_MIN or exact_val > _INT32_MAX or exact_val < _INT32_MIN:
                    return (
                        {
                            "idx": iv,
                            "stride": sv,
                            "const_add": av,
                            "shift_bits": sh,
                            "wrapped_i32": bv_val,
                            "wrapped_offset_i32": bv_val,
                            "exact_offset_int": exact_val,
                            "exact_offset_i64": exact_val,
                            "solver": "static_fallback",
                        },
                        "static_fallback",
                    )
    return None, "static_fallback"


def _z3_check_int32_affine_offset(
    pid_lin: dict[int, int],
    pid_const: int,
    axis_limits: dict[int, int],
    *,
    const_stride: int | None = None,
    max_stride: int = 131072,
    use_z3: bool = True,
) -> tuple[dict[str, Any] | None, str]:
    """Exact Z3 + pure-Python check for 32-bit overflow of `(sum_a c_a * pid_a + const) * stride` over real grid axes (#83 #8).

    Every published witness contains concrete reachable `pids = {axis: value}` replayed against the exact formula.
    """
    if not pid_lin:
        return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")
    if const_stride == 0:
        return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")
    for ax in pid_lin:
        if int(axis_limits.get(ax, 0)) <= 0:
            return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")
    if const_stride is None and int(max_stride) <= 0:
        return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")

    def _build_witness(pids: dict[int, int], sv: int, solver_tag: str) -> dict[str, Any] | None:
        if not all(0 <= pids[ax] < int(axis_limits[ax]) for ax in pid_lin):
            return None
        iv = sum(int(pid_lin[ax]) * int(pids[ax]) for ax in pid_lin) + int(pid_const)
        exact_val = iv * sv
        if not (iv > _INT32_MAX or iv < _INT32_MIN or exact_val > _INT32_MAX or exact_val < _INT32_MIN):
            return None
        bv_val = _signed32(_signed32(iv) * _signed32(sv))
        return {
            "idx": iv,
            "pids": {int(k): int(v) for k, v in sorted(pids.items())},
            "stride": sv,
            "const_add": 0,
            "shift_bits": 0,
            "wrapped_i32": bv_val,
            "wrapped_offset_i32": bv_val,
            "exact_offset_int": exact_val,
            "exact_offset_i64": exact_val,
            "solver": solver_tag,
        }

    z3 = _try_import_z3() if use_z3 else None
    if z3 is not None:
        s = z3.Solver()
        s.set("timeout", 2000)
        p_vars: dict[int, Any] = {}
        idx_i: Any = z3.IntVal(int(pid_const))
        for ax in sorted(pid_lin):
            pv = z3.Int(f"pid_{ax}")
            s.add(pv >= 0, pv < int(axis_limits[ax]))
            p_vars[ax] = pv
            idx_i = idx_i + int(pid_lin[ax]) * pv
        stride_i = z3.Int("stride")
        if const_stride is not None:
            s.add(stride_i == int(const_stride))
        else:
            s.add(stride_i >= 1, stride_i <= int(max_stride))
        prod_i = idx_i * stride_i
        s.add(z3.Or(idx_i > _INT32_MAX, idx_i < _INT32_MIN, prod_i > _INT32_MAX, prod_i < _INT32_MIN))
        res = s.check()
        if res == z3.sat:
            m = s.model()
            pids = {ax: int(m[pv].as_long()) for ax, pv in p_vars.items()}
            sv = int(m[stride_i].as_long())
            return _build_witness(pids, sv, "z3"), "z3"
        if res == z3.unknown:
            return None, "z3_unknown"
        return None, "z3"

    # Pure-Python exact extremum check: an affine function on a Cartesian PID box achieves global max/min at its two corners.
    hi_corner = {ax: (int(axis_limits[ax]) - 1 if int(c) > 0 else 0) for ax, c in pid_lin.items()}
    lo_corner = {ax: (0 if int(c) > 0 else int(axis_limits[ax]) - 1) for ax, c in pid_lin.items()}
    cand_strides = [int(const_stride)] if const_stride is not None else [int(max_stride), 1]
    for corner in (hi_corner, lo_corner):
        for sv in cand_strides:
            w = _build_witness(corner, sv, "static_fallback")
            if w is not None:
                return w, "static_fallback"
    return None, "static_fallback"


def _loop_orbit_never_exits_s32(init_v: int, step: int, bound: int, inclusive: bool) -> bool:
    """Exact number-theoretic non-termination check for signed 32-bit `for (i = init; i <(=) bound; i += step)`.

    The loop wraps indefinitely without EVER exiting iff:
    1. It enters (`init <= limit` where `limit = bound` if inclusive else `bound - 1`), and
    2. No integer `x` in the exit window `[limit + 1, INT32_MAX]` satisfies `x ≡ init (mod gcd(step, 2^32))`.
    """
    if step <= 0:
        return False
    limit = bound if inclusive else (bound - 1)
    if limit < init_v or limit > _INT32_MAX:
        return False
    exit_lo = limit + 1
    if exit_lo > _INT32_MAX:
        # Exit interval is empty (e.g. `i <= INT32_MAX`) -> can NEVER exit!
        return True
    g = math.gcd(step, 1 << 32)
    rem = (init_v - exit_lo) % g
    first_exit_hit = exit_lo + rem
    return first_exit_hit > _INT32_MAX


def _validate_loop_wrap_witness(
    i_val: int,
    step: int,
    bound: int,
    init_const: int,
    inclusive: bool,
) -> bool:
    """Shared reachability + signed-32-bit true non-termination validator for Z3 and fallback (MATH-11)."""
    if step <= 0:
        return False
    if i_val < init_const or (i_val - init_const) % step != 0:
        return False
    if inclusive:
        if not (i_val <= bound):
            return False
    else:
        if not (i_val < bound):
            return False
    if not (_INT32_MIN <= i_val <= _INT32_MAX and _INT32_MIN <= bound <= _INT32_MAX):
        return False
    nxt = _signed32(i_val + step)
    if nxt > i_val:
        return False
    return _loop_orbit_never_exits_s32(init_const, step, bound, inclusive)


def _z3_check_loop_nonterm_s32(
    step_const: int | None,
    bound_const: int | None,
    *,
    init_const: int = 0,
    inclusive: bool = False,
    use_z3: bool = True,
) -> tuple[dict[str, Any] | None, str]:
    """Query whether signed 32-bit `for (i = init; i <(=) N; i += step)` genuinely fails to terminate.

    Fixes MATH-11 & MATH-13:
    - Enforces reachability `i = init + k*step`, signed wrap, AND modular orbit non-exit (`gcd(step, 2^32)`):
      e.g. `step=2^30+1, N=2^30+2` wraps once and exits in 5 steps -> returns `None`;
      `step=128, N=2^31-1` wraps and NEVER hits `[2^31-1, 2^31-1]` -> returns witness!
    - Covers identical step domain `[2..4096]` in both Z3 and `static_fallback`.
    """
    init_v = int(init_const)
    if step_const is not None and step_const <= 0:
        return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")
    if step_const == 1 and not inclusive:
        return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")
    if bound_const is not None and bound_const < init_v:
        return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")

    # Fast exact check when BOTH step and bound are known constants:
    if step_const is not None and bound_const is not None:
        if not _loop_orbit_never_exits_s32(init_v, int(step_const), int(bound_const), inclusive):
            return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")

    z3 = _try_import_z3() if use_z3 else None
    if z3 is not None:
        s = z3.Solver()
        s.set("timeout", 2000)
        k_iter = z3.Int("k_iter")
        st_i = z3.Int("step")
        n_i = z3.Int("N")
        s.add(k_iter >= 0)
        if step_const is not None:
            s.add(st_i == int(step_const))
        else:
            # Restrict unknown step search to powers of 2 / divisors in [2..4096] so modular non-exit is exact in linear int!
            pow2_steps = [1 << e for e in range(0 if inclusive else 1, 13)]
            s.add(z3.Or(*[st_i == p2 for p2 in pow2_steps]))
        if bound_const is not None:
            s.add(n_i == int(bound_const))
        else:
            s.add(n_i >= max(init_v + 1, 1), n_i <= _INT32_MAX)

        i_exact = init_v + k_iter * st_i
        s.add(i_exact >= init_v, i_exact <= _INT32_MAX)
        if inclusive:
            s.add(i_exact <= n_i)
        else:
            s.add(i_exact < n_i)
        s.add(i_exact + st_i > _INT32_MAX)

        # Enforce true non-termination: for constant `step_const` with `g = gcd(step, 2^32)`,
        # require NO multiple `init + m*g` lies in `[limit+1, INT32_MAX]`.
        if step_const is not None:
            g = math.gcd(int(step_const), 1 << 32)
            # First hit >= exit_lo = (n_i + 1 if inclusive else n_i) must exceed INT32_MAX:
            # Equivalently, `((_INT32_MAX - init_v) // g) * g + init_v <= limit`!
            last_hit_before_max = init_v + ((_INT32_MAX - init_v) // g) * g
            if inclusive:
                s.add(last_hit_before_max <= n_i)
            else:
                s.add(last_hit_before_max < n_i)
        else:
            # For power-of-2 steps `st_i`, `gcd(st_i, 2^32) == st_i`: no `init + m*st_i` in `[limit+1, INT32_MAX]`
            # iff `i_exact` (the largest `init + k*st_i <= INT32_MAX`) already satisfies `i_exact + st_i > INT32_MAX` AND `i_exact <= limit`!
            # (Already enforced above since `i_exact + st_i > INT32_MAX` guarantees `i_exact` is the LAST residue hit <= INT32_MAX!)
            pass

        res = s.check()
        if res == z3.sat:
            m = s.model()
            sv = int(m[st_i].as_long())
            nv = int(m[n_i].as_long())
            kv = int(m[k_iter].as_long())
            iv = init_v + kv * sv
            nxt = _signed32(iv + sv)
            if _validate_loop_wrap_witness(iv, sv, nv, init_v, inclusive):
                return (
                    {
                        "init": init_v,
                        "i": iv,
                        "step": sv,
                        "N": nv,
                        "inclusive": bool(inclusive),
                        "next_i32": nxt,
                        "next_i_s32": nxt,
                        "solver": "z3",
                    },
                    "z3",
                )
        if res == z3.unknown:
            return None, "z3_unknown"
        return None, "z3"

    # Deterministic pure-Python fallback covering the EXACT same step domain `[4096, 2048, ..., 2, 1]` as Z3!
    nv = int(bound_const) if bound_const is not None else _INT32_MAX
    limit = nv if inclusive else (nv - 1)
    if limit < init_v or limit > _INT32_MAX:
        return None, "static_fallback"

    cand_steps = [int(step_const)] if step_const is not None else [1 << e for e in range(12, -1, -1)]
    for sv in cand_steps:
        if sv <= 0 or (sv == 1 and not inclusive):
            continue
        if not _loop_orbit_never_exits_s32(init_v, sv, nv, inclusive):
            continue
        k_last = (limit - init_v) // sv
        last_i = init_v + k_last * sv
        if _validate_loop_wrap_witness(last_i, sv, nv, init_v, inclusive):
            return (
                {
                    "init": init_v,
                    "i": last_i,
                    "step": sv,
                    "N": nv,
                    "inclusive": bool(inclusive),
                    "next_i32": _signed32(last_i + sv),
                    "next_i_s32": _signed32(last_i + sv),
                    "solver": "static_fallback",
                },
                "static_fallback",
            )
    return None, "static_fallback"


def _z3_check_unaligned_tile_overwrite(
    block_m: int,
    max_dim: int,
    *,
    use_z3: bool = True,
) -> tuple[dict[str, Any] | None, str]:
    """Query whether an unmasked full-width `block_m` row store overflows group boundary `M` when `M % block_m != 0`.

    Fixes MATH-12 & MATH-13:
    - Rejects non-positive `block_m` or `max_dim` with `ValueError`.
    - Preserves `block_m == 1` cleanly (returns `None` because every integer `M` is divisible by 1).
    """
    bm = _validate_positive_int(block_m, "block_m")
    md = _validate_positive_int(max_dim, "max_dim")
    if bm == 1:
        return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")

    z3 = _try_import_z3() if use_z3 else None
    if z3 is not None:
        s = z3.Solver()
        s.set("timeout", 2000)
        m_var = z3.Int("M")
        g_var = z3.Int("group_id")
        tile_var = z3.Int("tile_idx")
        s.add(m_var >= 1, m_var <= md)
        s.add(m_var % bm != 0)
        s.add(g_var == 0)
        s.add(tile_var == m_var / bm)
        # Last tile writes rows [tile_var * bm, (tile_var + 1) * bm); overflows into next group starting at row M
        s.add((tile_var + 1) * bm > m_var)
        res = s.check()
        if res == z3.sat:
            m = s.model()
            mv = int(m[m_var].as_long())
            tv = mv // bm
            return (
                {
                    "M": mv,
                    "BLOCK_M": bm,
                    "group0_last_tile_end_row": (tv + 1) * bm,
                    "group1_start_row": mv,
                    "overwritten_rows": (tv + 1) * bm - mv,
                    "n_overlap_rows": (tv + 1) * bm - mv,
                    "solver": "z3",
                    "assumes_packed_groups": True,
                },
                "z3",
            )
        if res == z3.unknown:
            return None, "z3_unknown"
        return None, "z3"

    # Deterministic pure-Python fallback: pick M = 1 (or bm + 1 <= md)
    mv = (bm + 1) if (bm + 1 <= md) else 1
    if mv % bm != 0:
        tv = mv // bm
        return (
            {
                "M": mv,
                "BLOCK_M": bm,
                "group0_last_tile_end_row": (tv + 1) * bm,
                "group1_start_row": mv,
                "overwritten_rows": (tv + 1) * bm - mv,
                "n_overlap_rows": (tv + 1) * bm - mv,
                "solver": "static_fallback",
                "assumes_packed_groups": True,
            },
            "static_fallback",
        )
    return None, "static_fallback"


# ---------------------------------------------------------------------------
# Pillar 1 & 4: Per-Instruction Reaching-Def, 11 PTX Sync/Race/Deadlock Checks,
# Backward-Sliced PTX FP DAG, and Candidate Semiring Loop Invariants
# ---------------------------------------------------------------------------

_FP_CLASS_ALL_FINITE = frozenset({"zero", "subnormal", "normal"})
_FP_CLASS_UNKNOWN = frozenset({"zero", "subnormal", "normal", "neg_inf", "pos_inf"})
_TID_ORDER = {"cta_uniform": 0, "warp_uniform": 1, "warp_lane_injective": 2, "lane_injective": 2, "tid_divergent": 3}
_COMMUTATIVE_ATOMIC_OPS = (".add", ".min", ".max", ".and", ".or", ".xor", ".inc", ".dec")


def _classify_float_val(val: float) -> frozenset[str]:
    if math.isnan(val):
        return frozenset({"nan"})
    if math.isinf(val):
        return frozenset({"neg_inf" if val < 0 else "pos_inf"})
    if val == 0.0:
        return frozenset({"zero"})
    if abs(val) < _FP_FORMAT_PARAMS["fp32"]["min_normal"]:
        return frozenset({"subnormal"})
    return frozenset({"normal"})


def _access_width_bytes(opcode: str) -> int:
    op = opcode.lower()
    vec = 1
    if ".v4" in op:
        vec = 4
    elif ".v2" in op:
        vec = 2
    elif ".v8" in op:
        vec = 8
    for tok in reversed(op.split(".")):
        if tok in _PTX_TYPE_BYTES:
            return _PTX_TYPE_BYTES[tok] * vec
    return 4 * vec


def _extract_reg_tokens(expr: str, known_shared: set[str]) -> list[str]:
    """Extract PTX register tokens from an operand (scalar, tuple `{...}`, or address `[...]`)."""
    regs: list[str] = []
    # Match `%name` or bare declared identifiers (skipping hex/decimal numbers and shared symbols)
    for m in re.finditer(r"(?<![A-Za-z0-9_.])([%$A-Za-z_][%$A-Za-z0-9_]*)", expr):
        tok = m.group(1)
        if tok in known_shared or tok == "_":
            continue
        if re.fullmatch(r"0[fFdDxX][0-9a-fA-F]+", tok):
            continue
        if tok.startswith("%") or tok.startswith("$") or re.fullmatch(r"[rfp]\d+|[a-zA-Z_][a-zA-Z0-9_]*", tok):
            if tok not in regs:
                regs.append(tok)
    return regs


def _extract_dst_regs(ins: dict[str, Any], known_shared: set[str]) -> list[str]:
    """Return destination register(s) written by `ins`."""
    fam = ins["family"]
    ops = ins["operands"]
    if not ops:
        return []
    if fam in (
        "ret", "exit", "branch", "branch_indirect", "call",
        "st_shared", "st_global", "st_generic", "st_bulk",
        "tma_load", "tma_store", "cp_async", "cp_async_commit", "cp_async_wait", "cp_async_mbar_arrive",
        "bar_sync", "bar_arrive", "bar_warp_sync", "cluster_arrive", "cluster_wait",
        "fence_proxy_async", "fence_mbar_init", "membar",
        "mbar_init", "mbar_inval",
        "tcgen_st", "tcgen_wait_ld", "tcgen_wait_st", "tcgen_commit", "tcgen_mma",
        "wgmma_commit", "wgmma_wait", "wgmma_fence",
    ):
        return []
    if fam == "elect":
        # `elect.sync %r1|%p0, mask` or `elect.sync _|%p0, mask`
        return [r.strip() for r in ops[0].split("|") if r.strip() and r.strip() != "_"]
    if fam in ("setp", "fp_testp"):
        # `setp.eq.u32 %p0|%p1, a, b`
        return [r.strip() for r in ops[0].split("|") if r.strip() and r.strip() != "_"]
    if fam in ("mbar_arrive", "mbar_expect_tx", "mbar_try_wait", "mbar_test_wait"):
        d = ops[0].strip()
        return [] if (not d or d == "_" or d.startswith("[")) else [d]
    if fam == "atomic" and ins["opcode"].lower().startswith("red."):
        return []
    # First operand is destination register or `{r0, r1, ...}` tuple
    d0 = ops[0].strip()
    if d0.startswith("["):
        return []
    return _extract_reg_tokens(d0, known_shared)


def _extract_src_regs(ins: dict[str, Any], known_shared: set[str]) -> list[str]:
    """Return source register(s) read by `ins` (excluding pure destinations)."""
    fam = ins["family"]
    ops = ins["operands"]
    regs: list[str] = []
    if ins["pred"]:
        regs.append(ins["pred"])
    if not ops:
        return regs
    if fam in (
        "st_shared", "st_global", "st_generic", "st_bulk",
        "tma_load", "tma_store", "cp_async", "cp_async_mbar_arrive",
        "mbar_init", "mbar_inval", "tcgen_st", "tcgen_mma", "tcgen_commit",
        "branch_indirect", "bar_warp_sync", "bar_sync", "bar_arrive",
    ):
        src_ops = ops
    elif fam == "atomic" and ins["opcode"].lower().startswith("red."):
        src_ops = ops
    elif fam == "wgmma_mma":
        # Accumulator dst (ops[0]) is read-modify-write, plus descriptor/regA ops[1:]
        src_ops = ops[1:]
    elif fam == "branch":
        src_ops = []
    else:
        src_ops = ops[1:]
    for op in src_ops:
        for r in _extract_reg_tokens(op, known_shared):
            if r not in regs:
                regs.append(r)
    return regs


def _parse_bracket_operand(
    op_str: str,
    env: dict[str, dict[str, Any]],
    known_shared: set[str],
    *,
    maxntid: int | None = None,
    launch_dims: tuple[int, int, int] | None = None,
) -> frozenset[tuple[str, int | None, bool, int | None]]:
    """Resolve a `[...]` memory operand into a set of `(base_sym, byte_offset, is_lane_private, lane_stride)` targets."""
    m = re.search(r"\[([^\]]+)\]", op_str)
    if not m:
        return frozenset()
    inner = m.group(1).strip()
    # TMA tensor descriptor form `[tma_desc, {c0, c1}]` -> base is first comma-part
    if "," in inner:
        inner = inner.split(",", 1)[0].strip()
    m_off = re.match(r"^([%$A-Za-z_][%$A-Za-z0-9_]*)\s*(?:([+-])\s*(0[xX][0-9a-fA-F]+|\d+))?$", inner)
    if m_off:
        base = m_off.group(1)
        off = 0
        if m_off.group(2) and m_off.group(3):
            mag = _decode_ptx_int_literal(m_off.group(3)) or 0
            off = -mag if m_off.group(2) == "-" else mag
        if base in known_shared:
            return frozenset({(base, off, False, None)})
        if base in env and env[base].get("ptr_targets"):
            shifted: set[tuple[str, int | None, bool, int | None]] = set()
            for sym, boff, priv, stride in env[base]["ptr_targets"]:
                shifted.add((sym, (boff + off) if boff is not None else None, priv, stride))
            return frozenset(shifted)
        return frozenset({("<unknown_shared>", None, False, None)})

    cta_is_1d = launch_dims is None or (launch_dims[1] <= 1 and launch_dims[2] <= 1)
    single_warp = maxntid is not None and maxntid <= 32

    def _tok_is_cta_lane_priv(t_name: str) -> tuple[bool, int | None, int | None]:
        tv = env.get(t_name, {})
        tk = tv.get("tid_kind")
        if tk == "lane_injective" and cta_is_1d:
            return True, tv.get("lane_const_off", 0), tv.get("lane_stride")
        if tk == "warp_lane_injective" and single_warp:
            return True, tv.get("lane_const_off", 0), tv.get("lane_stride")
        return False, None, None

    # Complex expression inside `[...]` (e.g. `[smem + %r1]` or `[smem + %r1 + 4]`)
    all_toks = re.findall(r"[%$A-Za-z_][%$A-Za-z0-9_]*", inner)
    extra_const = 0
    for sign_m, num_m in re.findall(r"([+-])\s*(0[xX][0-9a-fA-F]+|\d+)(?![A-Za-z0-9_])", inner):
        mag = _decode_ptx_int_literal(num_m) or 0
        extra_const += (-mag if sign_m == "-" else mag)
    for tok in all_toks:
        if tok in known_shared:
            is_priv = False
            priv_off: int | None = None
            priv_stride: int | None = None
            for other in all_toks:
                if other == tok:
                    continue
                ok_p, p_o, p_st = _tok_is_cta_lane_priv(other)
                if ok_p:
                    is_priv = True
                    priv_off = (p_o + extra_const) if p_o is not None else None
                    priv_stride = p_st
                    break
            return frozenset({(tok, priv_off if is_priv else None, is_priv, priv_stride if is_priv else None)})
        if tok in env and env[tok].get("ptr_targets"):
            return frozenset(
                (sym, (boff + extra_const) if (priv and boff is not None) else None, priv, stride)
                for sym, boff, priv, stride in env[tok]["ptr_targets"]
            )
    return frozenset({("<unknown_shared>", None, False, None)})


def _targets_overlap(
    t1: tuple[str, int | None, bool, int | None],
    w1: int,
    t2: tuple[str, int | None, bool, int | None],
    w2: int,
) -> bool:
    s1, o1, p1, _ = t1
    s2, o2, p2, _ = t2
    # Any symbolic/unknown/parameter target (`<unknown_shared>`, `<param:...>`) MAY alias any shared symbol! (#73 #10)
    if s1.startswith("<") or s2.startswith("<"):
        return True
    if s1 != s2:
        return False
    # For thread-indexed targets (`p1` or `p2`), `o1`/`o2` is a relative per-thread displacement,
    # NOT an absolute address, so distinct threads can touch overlapping slots in `s1`! (PTX-13)
    if p1 or p2:
        return True
    if o1 is None or o2 is None:
        return True
    return o1 < (o2 + max(1, w2)) and o2 < (o1 + max(1, w1))


def _target_sets_overlap(
    ts1: frozenset[tuple[str, int | None, bool, int | None]],
    w1: int,
    ts2: frozenset[tuple[str, int | None, bool, int | None]],
    w2: int,
) -> bool:
    for a in ts1:
        for b in ts2:
            if _targets_overlap(a, w1, b, w2):
                return True
    return False


def _mbar_keys_from_ins(
    ins: dict[str, Any],
    env: dict[str, dict[str, Any]],
    known_shared: set[str],
) -> frozenset[tuple[str, int | None]]:
    """Extract canonical mbarrier object key(s) `(sym, byte_offset)` from an mbarrier/TMA instruction."""
    fam = ins["family"]
    ops = ins["operands"]
    cand_op: str | None = None
    if fam in ("mbar_init", "mbar_inval") and ops:
        cand_op = ops[0]
    elif fam in ("mbar_arrive", "mbar_expect_tx", "mbar_try_wait", "mbar_test_wait"):
        for o in ops:
            if "[" in o:
                cand_op = o
                break
        if cand_op is None and len(ops) >= 2:
            cand_op = ops[1]
    elif fam in ("tma_load", "cp_async_mbar_arrive", "tcgen_commit"):
        # Mbarrier operand is the LAST `[...]` operand in TMA load (`[dst], [src], [mbar]`)
        for o in reversed(ops):
            if "[" in o:
                cand_op = o
                break
    if not cand_op:
        return frozenset()
    tgts = _parse_bracket_operand(cand_op, env, known_shared)
    return frozenset((sym, off) for sym, off, _, _ in tgts)


def _new_reg_val(
    *,
    def_id: int | None = None,
    tid_kind: str = "cta_uniform",
    const_int: int | None = None,
    const_bool: bool | None = None,
    const_float: float | None = None,
    raw_bits32: int | None = None,
    from_bit_mov: bool = False,
    fp_class: frozenset[str] = _FP_CLASS_UNKNOWN,
    from_max: bool = False,
    neginf_sub_risk: bool = False,
    neginf_srcs: frozenset[tuple[str, int | None]] = frozenset(),
    ptr_targets: frozenset[tuple[str, int | None, bool, int | None]] = frozenset(),
    pred_info: tuple[Any, ...] = ("unknown",),
    val_sig: tuple[Any, ...] | None = None,
    is_tid_x: bool = False,
    is_tid_y: bool = False,
    is_tid_z: bool = False,
    is_warp_id: bool = False,
    lane_const_off: int | None = None,
    lane_stride: int | None = None,
    ctaid_y_dep: bool = False,
    int32_mul_info: dict[str, Any] | None = None,
    i64_from_i32_mul: dict[str, Any] | None = None,
    from_ftz_ex2: bool = False,
) -> dict[str, Any]:
    return {
        "def_id": def_id,
        "tid_kind": tid_kind,
        "const_int": const_int,
        "const_bool": const_bool,
        "const_float": const_float,
        "raw_bits32": raw_bits32,
        "from_bit_mov": from_bit_mov,
        "fp_class": fp_class,
        "from_max": from_max,
        "neginf_sub_risk": neginf_sub_risk,
        "neginf_srcs": neginf_srcs,
        "ptr_targets": ptr_targets,
        "pred_info": pred_info,
        "val_sig": val_sig,
        "is_tid_x": is_tid_x,
        "is_tid_y": is_tid_y,
        "is_tid_z": is_tid_z,
        "is_warp_id": is_warp_id,
        "lane_const_off": lane_const_off,
        "lane_stride": lane_stride,
        "ctaid_y_dep": ctaid_y_dep,
        "int32_mul_info": int32_mul_info,
        "i64_from_i32_mul": i64_from_i32_mul,
        "from_ftz_ex2": from_ftz_ex2,
    }


def _join_reg_val(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    if a == b:
        return a
    if a["tid_kind"] != b["tid_kind"] and {a["tid_kind"], b["tid_kind"]} == {"lane_injective", "warp_lane_injective"}:
        tk = "tid_divergent"
    else:
        tk = a["tid_kind"] if _TID_ORDER.get(a["tid_kind"], 3) >= _TID_ORDER.get(b["tid_kind"], 3) else b["tid_kind"]
    return {
        "def_id": a["def_id"] if a["def_id"] == b["def_id"] else None,
        "tid_kind": tk,
        "const_int": a["const_int"] if a["const_int"] == b["const_int"] else None,
        "const_bool": a["const_bool"] if a["const_bool"] == b["const_bool"] else None,
        "const_float": a["const_float"] if a["const_float"] == b["const_float"] else None,
        "raw_bits32": a["raw_bits32"] if a["raw_bits32"] == b["raw_bits32"] else None,
        "from_bit_mov": bool(a["from_bit_mov"] and b["from_bit_mov"]),
        "fp_class": a["fp_class"] | b["fp_class"],
        "from_max": bool(a["from_max"] or b["from_max"]),
        "neginf_sub_risk": bool(a["neginf_sub_risk"] or b["neginf_sub_risk"]),
        "neginf_srcs": a["neginf_srcs"] | b["neginf_srcs"],
        "ptr_targets": a["ptr_targets"] | b["ptr_targets"],
        "pred_info": a["pred_info"] if a["pred_info"] == b["pred_info"] else ("unknown",),
        "val_sig": a["val_sig"] if a["val_sig"] == b["val_sig"] else None,
        "is_tid_x": bool(a["is_tid_x"] and b["is_tid_x"]),
        "is_tid_y": bool(a["is_tid_y"] and b["is_tid_y"]),
        "is_tid_z": bool(a["is_tid_z"] and b["is_tid_z"]),
        "is_warp_id": bool(a["is_warp_id"] and b["is_warp_id"]),
        "lane_const_off": a["lane_const_off"] if a["lane_const_off"] == b["lane_const_off"] else None,
        "lane_stride": a["lane_stride"] if a["lane_stride"] == b["lane_stride"] else None,
        "ctaid_y_dep": bool(a["ctaid_y_dep"] or b["ctaid_y_dep"]),
        "int32_mul_info": a["int32_mul_info"] or b["int32_mul_info"],
        "i64_from_i32_mul": a["i64_from_i32_mul"] or b["i64_from_i32_mul"],
        "from_ftz_ex2": bool(a["from_ftz_ex2"] or b["from_ftz_ex2"]),
    }


def _join_env(e1: dict[str, dict[str, Any]], e2: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out = dict(e1)
    for k, v2 in e2.items():
        if k in out:
            out[k] = _join_reg_val(out[k], v2)
        else:
            out[k] = v2
    return out


def _eval_operand_val(tok: str, env: dict[str, dict[str, Any]], known_shared: set[str]) -> dict[str, Any]:
    s = tok.strip()
    if s in ("%tid.x", "%tid.y", "%tid.z"):
        return _new_reg_val(
            tid_kind="lane_injective",
            is_tid_x=(s == "%tid.x"),
            is_tid_y=(s == "%tid.y"),
            is_tid_z=(s == "%tid.z"),
            lane_const_off=0,
            lane_stride=1,
        )
    if s == "%laneid":
        return _new_reg_val(tid_kind="warp_lane_injective", lane_const_off=0, lane_stride=1)
    if s in ("%warpid",):
        return _new_reg_val(tid_kind="warp_uniform", is_warp_id=True)
    if s in ("%ctaid.y",):
        return _new_reg_val(tid_kind="cta_uniform", ctaid_y_dep=True, val_sig=("sreg", s))
    if s.startswith(("%ctaid.", "%ntid.", "%nctaid.", "%gridid", "%nwarpid")):
        return _new_reg_val(tid_kind="cta_uniform", val_sig=("sreg", s))
    iv = _decode_ptx_int_literal(s)
    if iv is not None:
        rb32 = (iv & 0xFFFFFFFF) if (-0x80000000 <= iv <= 0xFFFFFFFF) else None
        return _new_reg_val(
            tid_kind="cta_uniform",
            const_int=iv,
            const_float=float(iv) if abs(iv) <= 10**15 else None,
            raw_bits32=rb32,
            fp_class=_classify_float_val(float(iv)) if abs(iv) <= 10**15 else _FP_CLASS_ALL_FINITE,
            val_sig=("const_int", iv),
        )
    fv = _decode_ptx_float_literal(s)
    if fv is not None:
        return _new_reg_val(
            tid_kind="cta_uniform",
            const_float=fv,
            fp_class=_classify_float_val(fv),
            val_sig=("const_float", fv.hex() if math.isfinite(fv) else str(fv)),
        )
    if s in known_shared:
        return _new_reg_val(tid_kind="cta_uniform", ptr_targets=frozenset({(s, 0, False, None)}), val_sig=("sym", s))
    if s in env:
        return env[s]
    # Uninitialized/parameter register: conservatively unknown FP class (not proven finite, may be anything)
    return _new_reg_val(tid_kind="cta_uniform", fp_class=_FP_CLASS_UNKNOWN)


def _eval_fp_operand_val(
    tok: str,
    env: dict[str, dict[str, Any]],
    known_shared: set[str],
    opcode: str,
) -> dict[str, Any]:
    """Evaluate a PTX FP operand, reinterpreting raw 32-bit bit patterns from `mov.b32` or hex literals (PTX-19)."""
    v = _eval_operand_val(tok, env, known_shared)
    op_l = opcode.lower()
    s = tok.strip()
    if ".f32" in op_l and v.get("raw_bits32") is not None and (
        v.get("from_bit_mov") or bool(re.fullmatch(r"0[xX][0-9a-fA-F]+", s))
    ):
        bf = struct.unpack(">f", struct.pack(">I", int(v["raw_bits32"]) & 0xFFFFFFFF))[0]
        out = dict(v)
        out["const_float"] = bf
        out["fp_class"] = _classify_float_val(bf)
        return out
    return v


def _negate_pred_info(pinfo: tuple[Any, ...]) -> tuple[Any, ...]:
    """Logical complement of a `setp`/`testp` predicate abstraction for paired `p|q` destinations (PTX-21)."""
    if not pinfo:
        return ("unknown",)
    tag = pinfo[0]
    if tag == "const_bool":
        return ("const_bool", not bool(pinfo[1]))
    if tag == "cta_leader":
        axes = pinfo[2] if len(pinfo) >= 3 else frozenset({"x"})
        return ("cta_leader", not bool(pinfo[1]), axes)
    if tag == "cta_leader_cond":
        return ("thread_divergent",)
    if tag == "fp_neginf_eq":
        return ("fp_neginf_eq", pinfo[1], pinfo[2], not bool(pinfo[3]))
    if tag == "fp_finite":
        return ("fp_finite", pinfo[1], pinfo[2], not bool(pinfo[3]))
    if tag in ("warp_subset", "warp_subset_ge"):
        return ("warp_uniform",)
    return pinfo


def _normalize_modular_lane_affine(
    l_off: int | None,
    l_stride: int | None,
    bits: int,
    maxntid: int | None,
    old_tk: str,
) -> tuple[str, int | None, int | None, int | None]:
    """Reduce affine lane offset/stride modulo 2^bits and prove no wraparound collision over launch domain (#83 #4)."""
    if l_stride is None:
        return old_tk, None, l_off, None
    mod_m = 1 << bits
    m_stride = l_stride % mod_m
    if m_stride == 0:
        # Thread term vanished identically modulo 2^bits (e.g. `shl.b32 %r, %tid, 31; shl.b32 %r, %r, 1`)!
        new_ci: int | None = None
        if l_off is not None:
            new_ci = _signed32(l_off & 0xFFFFFFFF) if bits == 32 else (l_off & 0xFFFFFFFFFFFFFFFF)
        return "cta_uniform", new_ci, None, None
    s_stride = (m_stride - mod_m) if m_stride >= (mod_m >> 1) else m_stride
    n_lanes = 32 if old_tk == "warp_lane_injective" else (int(maxntid) if (maxntid is not None and maxntid >= 1) else 1024)
    period = mod_m // math.gcd(m_stride, mod_m)
    if n_lanes > period or (abs(s_stride) * max(1, n_lanes - 1)) >= (mod_m >> 1):
        return "tid_divergent", None, None, None
    new_off = (_signed32(l_off & 0xFFFFFFFF) if bits == 32 else (l_off & 0xFFFFFFFFFFFFFFFF)) if l_off is not None else None
    return old_tk, None, new_off, s_stride


def _step_reaching_ins(
    ins: dict[str, Any],
    env: dict[str, dict[str, Any]],
    known_shared: set[str],
    *,
    maxntid: int | None = None,
    launch_dims: tuple[int, int, int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Per-instruction reaching-definition transfer killing old properties on register overwrite (PTX-21)."""
    dsts = _extract_dst_regs(ins, known_shared)
    if not dsts:
        return env
    nxt = dict(env)
    fam = ins["family"]
    op = ins["opcode"].lower()
    ops = ins["operands"]
    idx = ins["idx"]
    is_predicated = ins["pred"] is not None
    cta_is_1d = launch_dims is None or (launch_dims[1] <= 1 and launch_dims[2] <= 1)
    single_warp = maxntid is not None and maxntid <= 32

    def _assign(reg: str, val: dict[str, Any]) -> None:
        if is_predicated:
            if reg in env:
                nxt[reg] = _join_reg_val(env[reg], val)
            else:
                prior = _new_reg_val(
                    ptr_targets=frozenset({("<unknown_shared>", None, False, None)}) if val["ptr_targets"] else frozenset()
                )
                nxt[reg] = _join_reg_val(prior, val)
        else:
            nxt[reg] = val

    if fam == "mov" and len(ops) >= 2:
        src = _eval_operand_val(ops[1], env, known_shared)
        v = dict(src)
        v["def_id"] = idx
        if op.startswith(("mov.b32", "mov.f32")) and src["const_int"] is not None and src["raw_bits32"] is not None:
            v["from_bit_mov"] = True
        if v["val_sig"] is None and v["tid_kind"] == "cta_uniform":
            v["val_sig"] = ("uniform_reg", dsts[0], idx)
        _assign(dsts[0], v)
        return nxt

    if fam == "cvta" and len(ops) >= 2:
        src = _eval_operand_val(ops[1], env, known_shared)
        v = dict(src)
        v["def_id"] = idx
        _assign(dsts[0], v)
        return nxt

    if fam == "elect":
        mask_val = _decode_ptx_int_literal(ops[1]) if len(ops) >= 2 else 0xFFFFFFFF
        for d in dsts:
            _assign(
                d,
                _new_reg_val(
                    def_id=idx,
                    tid_kind="tid_divergent",
                    pred_info=("warp_elect", mask_val if mask_val is not None else 0xFFFFFFFF),
                ),
            )
        return nxt

    if fam == "vote":
        for d in dsts:
            _assign(
                d,
                _new_reg_val(
                    def_id=idx,
                    tid_kind="warp_uniform",
                    pred_info=("warp_uniform",),
                ),
            )
        return nxt

    if fam == "fp_testp" and len(ops) >= 2:
        src_tok = ops[1].strip()
        src_def = env.get(src_tok, {}).get("def_id")
        if ".finite" in op or ".number" in op:
            pinfo: tuple[Any, ...] = ("fp_finite", src_tok, src_def, True)
        elif ".infinite" in op or ".nan" in op or ".notanumber" in op:
            pinfo = ("fp_finite", src_tok, src_def, False)
        else:
            pinfo = ("unknown",)
        raw_slots = [r.strip() for r in ops[0].split("|")]
        for slot_i, d in enumerate(raw_slots):
            if not d or d == "_":
                continue
            slot_pi = pinfo if slot_i == 0 else _negate_pred_info(pinfo)
            _assign(d, _new_reg_val(def_id=idx, tid_kind="tid_divergent", pred_info=slot_pi))
        return nxt

    if fam == "setp" and len(ops) >= 3:
        a_tok, b_tok = ops[1].strip(), ops[2].strip()
        va = _eval_operand_val(a_tok, env, known_shared)
        vb = _eval_operand_val(b_tok, env, known_shared)
        op_parts = op.split(".")
        cmp_op = op_parts[1] if len(op_parts) > 1 else ""
        bool_op = next((tok for tok in op_parts[2:] if tok in ("and", "or", "xor")), None)
        is_fp_setp = ".f32" in op or ".f64" in op or ".f16" in op or ".bf16" in op

        base_cb: bool | None = None
        if not is_fp_setp:
            if va["const_int"] is not None and vb["const_int"] is not None:
                ia, ib = int(va["const_int"]), int(vb["const_int"])
                if ".u32" in op or ".b32" in op:
                    ia, ib = ia & 0xFFFFFFFF, ib & 0xFFFFFFFF
                elif ".u64" in op or ".b64" in op:
                    ia, ib = ia & 0xFFFFFFFFFFFFFFFF, ib & 0xFFFFFFFFFFFFFFFF
                elif ".s32" in op:
                    ia, ib = _signed32(ia), _signed32(ib)
                if cmp_op == "eq":
                    base_cb = ia == ib
                elif cmp_op == "ne":
                    base_cb = ia != ib
                elif cmp_op in ("lt", "lo"):
                    base_cb = ia < ib
                elif cmp_op in ("le", "ls"):
                    base_cb = ia <= ib
                elif cmp_op in ("gt", "hi"):
                    base_cb = ia > ib
                elif cmp_op in ("ge", "hs"):
                    base_cb = ia >= ib
            elif a_tok == b_tok:
                if cmp_op in ("eq", "le", "ls", "ge", "hs"):
                    base_cb = True
                elif cmp_op in ("ne", "lt", "lo", "gt", "hi"):
                    base_cb = False

        if base_cb is not None:
            pinfo: tuple[Any, ...] = ("const_bool", base_cb)
            tk = "cta_uniform"
        elif is_fp_setp and (
            (vb["const_float"] is not None and math.isinf(vb["const_float"]) and vb["const_float"] < 0)
            or (va["const_float"] is not None and math.isinf(va["const_float"]) and va["const_float"] < 0)
        ):
            reg_t = a_tok if (vb["const_float"] is not None and math.isinf(vb["const_float"])) else b_tok
            r_def = env.get(reg_t, {}).get("def_id")
            if cmp_op in ("eq", "equ"):
                pinfo = ("fp_neginf_eq", reg_t, r_def, True)
            elif cmp_op in ("ne", "neu", "gt", "gtu"):
                pinfo = ("fp_neginf_eq", reg_t, r_def, False)
            else:
                pinfo = ("unknown",)
            tk = "tid_divergent"
        elif (va["is_tid_x"] or va["is_tid_y"] or va["is_tid_z"]) and vb["const_int"] is not None:
            axis_tag = "x" if va["is_tid_x"] else ("y" if va["is_tid_y"] else "z")
            c = vb["const_int"]
            if (cmp_op == "eq" and c == 0) or (cmp_op in ("lt", "lo") and c == 1) or (cmp_op in ("le", "ls") and c == 0):
                pinfo = ("cta_leader", True, frozenset({axis_tag}))
                tk = "tid_divergent"
            elif cmp_op in ("ne",) and c == 0:
                pinfo = ("cta_leader", False, frozenset({axis_tag}))
                tk = "tid_divergent"
            elif va["is_tid_x"] and cmp_op in ("lt", "lo") and c >= 32 and c % 32 == 0:
                pinfo = ("warp_subset", c, c == 32)
                tk = "warp_uniform"
            elif va["is_tid_x"] and cmp_op in ("ge", "hs") and c >= 32 and c % 32 == 0:
                pinfo = ("warp_subset_ge", c, False)
                tk = "warp_uniform"
            else:
                pinfo = ("thread_divergent",)
                tk = "tid_divergent"
        elif va["is_warp_id"] and vb["const_int"] is not None:
            c = vb["const_int"]
            if (cmp_op == "eq" and c == 0) or (cmp_op in ("lt", "lo") and c == 1):
                pinfo = ("warp_subset", 32, True)
                tk = "warp_uniform"
            elif cmp_op in ("lt", "lo") and c > 1:
                pinfo = ("warp_subset", c * 32, False)
                tk = "warp_uniform"
            else:
                pinfo = ("warp_uniform",)
                tk = "warp_uniform"
        elif va["tid_kind"] == "cta_uniform" and vb["tid_kind"] == "cta_uniform":
            pinfo = ("cta_uniform",)
            tk = "cta_uniform"
        elif va["tid_kind"] in ("cta_uniform", "warp_uniform") and vb["tid_kind"] in ("cta_uniform", "warp_uniform"):
            pinfo = ("warp_uniform",)
            tk = "warp_uniform"
        else:
            pinfo = ("thread_divergent",)
            tk = "tid_divergent"

        # Resolve optional 4th predicate operand `c` for `setp.<cmp>.<and|or|xor>.<type> p0|p1, a, b, c`
        # PTX ISA exact semantics (#73 #11): `p0 = cmp BOOL c`, `p1 = (!cmp) BOOL c` (NOT `!(cmp BOOL c)`!)
        c_pi: tuple[Any, ...] = ("unknown",)
        c_tk = "tid_divergent"
        c_cb: bool | None = None
        if bool_op is not None and len(ops) >= 4:
            c_raw = ops[3].strip()
            c_neg = c_raw.startswith("!")
            c_reg = c_raw[1:].strip() if c_neg else c_raw
            vc = env.get(c_reg, _new_reg_val())
            c_pi = _negate_pred_info(vc["pred_info"]) if c_neg else vc["pred_info"]
            c_tk = vc["tid_kind"]
            vc_cb = vc.get("const_bool")
            if vc_cb is not None:
                c_cb = (not vc_cb) if c_neg else bool(vc_cb)
            elif c_pi[0] == "const_bool":
                c_cb = bool(c_pi[1])

        def _combine_bool_slot(
            s_pi: tuple[Any, ...],
            s_tk: str,
            s_cb: bool | None,
        ) -> tuple[tuple[Any, ...], str, bool | None]:
            if bool_op is None:
                return s_pi, s_tk, s_cb
            if bool_op == "and":
                if s_cb is False or c_cb is False:
                    return ("const_bool", False), "cta_uniform", False
                if s_cb is True:
                    return c_pi, c_tk, c_cb
                if c_cb is True:
                    return s_pi, s_tk, s_cb
                s_pos = s_pi[0] in ("cta_leader", "cta_leader_cond") and bool(s_pi[1])
                c_pos = c_pi[0] in ("cta_leader", "cta_leader_cond") and bool(c_pi[1])
                if s_pos and c_pos:
                    ax_s = s_pi[2] if len(s_pi) >= 3 else frozenset({"x"})
                    ax_c = c_pi[2] if len(c_pi) >= 3 else frozenset({"x"})
                    tag_out = "cta_leader" if (s_pi[0] == "cta_leader" and c_pi[0] == "cta_leader") else "cta_leader_cond"
                    return (tag_out, True, ax_s | ax_c), "tid_divergent", None
                if s_pos:
                    ax_s = s_pi[2] if len(s_pi) >= 3 else frozenset({"x"})
                    # Conjunction with unknown predicate: at most 1 thread, MAY be 0 threads! (#73 #11)
                    return ("cta_leader_cond", True, ax_s), "tid_divergent", None
                if c_pos:
                    ax_c = c_pi[2] if len(c_pi) >= 3 else frozenset({"x"})
                    return ("cta_leader_cond", True, ax_c), "tid_divergent", None
                if s_pi[0] in ("cta_uniform", "const_bool") and c_pi[0] in ("cta_uniform", "const_bool"):
                    return ("cta_uniform",), "cta_uniform", None
                out_tk = "tid_divergent" if (_TID_ORDER.get(s_tk, 3) >= 2 or _TID_ORDER.get(c_tk, 3) >= 2) else "warp_uniform"
                return ("thread_divergent",), out_tk, None
            if bool_op == "or":
                if s_cb is True or c_cb is True:
                    return ("const_bool", True), "cta_uniform", True
                if s_cb is False:
                    return c_pi, c_tk, c_cb
                if c_cb is False:
                    return s_pi, s_tk, s_cb
                if s_pi[0] in ("cta_uniform", "const_bool") and c_pi[0] in ("cta_uniform", "const_bool"):
                    return ("cta_uniform",), "cta_uniform", None
                return ("thread_divergent",), "tid_divergent", None
            # bool_op == "xor"
            if s_cb is not None and c_cb is not None:
                xr = bool(s_cb) ^ bool(c_cb)
                return ("const_bool", xr), "cta_uniform", xr
            if s_pi[0] in ("cta_uniform", "const_bool") and c_pi[0] in ("cta_uniform", "const_bool"):
                return ("cta_uniform",), "cta_uniform", None
            return ("thread_divergent",), "tid_divergent", None

        # Assign primary (slot 0: `cmp BOOL c`) and secondary (slot 1: `(!cmp) BOOL c`) independently! (#73 #11)
        raw_slots = [r.strip() for r in ops[0].split("|")]
        for slot_i, d in enumerate(raw_slots):
            if not d or d == "_":
                continue
            s_base_pi = pinfo if slot_i == 0 else _negate_pred_info(pinfo)
            s_base_cb = base_cb if slot_i == 0 else ((not base_cb) if base_cb is not None else None)
            slot_pi, slot_tk, slot_cb = _combine_bool_slot(s_base_pi, tk, s_base_cb)
            _assign(d, _new_reg_val(def_id=idx, tid_kind=slot_tk, const_bool=slot_cb, pred_info=slot_pi))
        return nxt

    if fam in ("mbar_try_wait", "mbar_test_wait"):
        mkeys = _mbar_keys_from_ins(ins, env, known_shared)
        for d in dsts:
            _assign(d, _new_reg_val(def_id=idx, tid_kind="warp_uniform", pred_info=("mbar_ready", mkeys, fam)))
        return nxt

    if fam == "selp" and len(ops) >= 4:
        # `selp.type dst, a, b, pred`: if pred is True -> a, else -> b
        va = _eval_fp_operand_val(ops[1], env, known_shared, op)
        vb = _eval_fp_operand_val(ops[2], env, known_shared, op)
        vp = env.get(ops[3].strip(), _new_reg_val())
        pinfo = vp.get("pred_info", ("unknown",))
        joined = _join_reg_val(va, vb)
        joined["def_id"] = idx
        a_id = (ops[1].strip(), env.get(ops[1].strip(), {}).get("def_id"))
        b_id = (ops[2].strip(), env.get(ops[2].strip(), {}).get("def_id"))
        # Check whether `selp` genuinely sanitizes EVERY `-inf - (-inf)` NaN origin! (PTX-18, MATH-15)
        if pinfo[0] in ("fp_neginf_eq", "fp_finite"):
            _, src_r, src_d, flag_b = pinfo
            tested = (src_r, src_d)
            # True means unsafe (`src == -inf` or `not finite(src)`): selects `a` when unsafe, `b` when safe
            true_is_unsafe = bool(flag_b) if pinfo[0] == "fp_neginf_eq" else (not bool(flag_b))
            if true_is_unsafe:
                a_safe = "nan" not in va["fp_class"] and "neg_inf" not in va["fp_class"] and not va["neginf_sub_risk"]
                b_srcs = vb["neginf_srcs"]
                b_covered = (not vb["neginf_sub_risk"]) or (
                    bool(b_srcs) and (all(s == tested for s in b_srcs) or tested == b_id)
                )
                if a_safe and b_covered:
                    joined["neginf_sub_risk"] = False
                    joined["neginf_srcs"] = frozenset()
                    joined["fp_class"] = (va["fp_class"] | vb["fp_class"]) - {"nan", "neg_inf"}
            else:
                # True means safe (`src != -inf` or `finite(src)`): selects `a` when safe, `b` when unsafe
                b_safe = "nan" not in vb["fp_class"] and "neg_inf" not in vb["fp_class"] and not vb["neginf_sub_risk"]
                a_srcs = va["neginf_srcs"]
                a_covered = (not va["neginf_sub_risk"]) or (
                    bool(a_srcs) and (all(s == tested for s in a_srcs) or tested == a_id)
                )
                if b_safe and a_covered:
                    joined["neginf_sub_risk"] = False
                    joined["neginf_srcs"] = frozenset()
                    joined["fp_class"] = (va["fp_class"] | vb["fp_class"]) - {"nan", "neg_inf"}
        _assign(dsts[0], joined)
        return nxt

    if fam == "bitop" and len(ops) >= 3:
        va = _eval_operand_val(ops[1], env, known_shared)
        vb = _eval_operand_val(ops[2], env, known_shared)
        ci: int | None = None
        tk = va["tid_kind"] if _TID_ORDER[va["tid_kind"]] >= _TID_ORDER[vb["tid_kind"]] else vb["tid_kind"]
        is_warp = False
        mul_info = va["int32_mul_info"]
        l_off: int | None = None
        l_stride: int | None = None
        if op.startswith("and.") and (vb["const_int"] == 0 or va["const_int"] == 0):
            # `and.b32 %r1, %tid, 0` collapses to constant 0 -> NOT lane_injective! (PTX-13!)
            ci = 0
            tk = "cta_uniform"
            mul_info = None
        elif op.startswith("and."):
            if va["const_int"] is not None and vb["const_int"] is not None:
                ci = va["const_int"] & vb["const_int"]
                tk = "cta_uniform"
            else:
                tk = "tid_divergent" if tk in ("lane_injective", "warp_lane_injective") else tk
        elif op.startswith("shr."):
            if va["is_tid_x"] and vb["const_int"] == 5:
                tk = "warp_uniform"
                is_warp = True
            elif va["const_int"] is not None and vb["const_int"] is not None:
                # PTX shift count is unsigned 32-bit; negative counts wrap to >= 2^31 -> shift >= width! (#61 P1)
                sh_u = vb["const_int"] & 0xFFFFFFFF
                if ".s32" in op:
                    ci = _signed32(va["const_int"]) >> min(sh_u, 31)
                elif ".s64" in op:
                    ci = va["const_int"] >> min(sh_u, 63)
                elif ".b64" in op or ".u64" in op:
                    ci = ((va["const_int"] & 0xFFFFFFFFFFFFFFFF) >> sh_u) if sh_u < 64 else 0
                else:
                    ci = ((va["const_int"] & 0xFFFFFFFF) >> sh_u) if sh_u < 32 else 0
            elif tk in ("lane_injective", "warp_lane_injective"):
                tk = "tid_divergent"
        elif op.startswith("shl."):
            op_bits = 64 if (".b64" in op or ".u64" in op or ".s64" in op) else 32
            if vb["const_int"] is not None:
                sh_u = vb["const_int"] & 0xFFFFFFFF
                if va["const_int"] is not None:
                    if op_bits == 64:
                        ci = ((va["const_int"] << sh_u) & 0xFFFFFFFFFFFFFFFF) if sh_u < 64 else 0
                    else:
                        ci = _signed32((va["const_int"] << sh_u) & 0xFFFFFFFF) if sh_u < 32 else 0
                if va["int32_mul_info"] and 0 <= sh_u < 32:
                    mi = dict(va["int32_mul_info"])
                    mi["shift_bits"] = mi.get("shift_bits", 0) + int(sh_u)
                    mul_info = mi
                if va["tid_kind"] in ("lane_injective", "warp_lane_injective") and 0 <= sh_u < op_bits:
                    raw_off = (va["lane_const_off"] << sh_u) if va["lane_const_off"] is not None else None
                    raw_st = (va["lane_stride"] << sh_u) if va.get("lane_stride") is not None else None
                    tk, ci_mod, l_off, l_stride = _normalize_modular_lane_affine(
                        raw_off, raw_st, op_bits, maxntid, va["tid_kind"],
                    )
                    if ci_mod is not None:
                        ci = ci_mod
                elif sh_u >= op_bits:
                    ci = 0
                    tk = "cta_uniform"
                    mul_info = None
            elif tk in ("lane_injective", "warp_lane_injective"):
                tk = "tid_divergent"
        _assign(
            dsts[0],
            _new_reg_val(
                def_id=idx,
                tid_kind=tk,
                const_int=ci,
                is_warp_id=is_warp,
                lane_const_off=l_off,
                lane_stride=l_stride,
                ctaid_y_dep=bool(va["ctaid_y_dep"] or vb["ctaid_y_dep"]),
                int32_mul_info=mul_info,
                val_sig=("const_int", ci) if ci is not None else (("uniform_reg", dsts[0], idx) if tk == "cta_uniform" else None),
            ),
        )
        return nxt

    if fam == "int32_mul" and len(ops) >= 3:
        va = _eval_operand_val(ops[1], env, known_shared)
        vb = _eval_operand_val(ops[2], env, known_shared)
        vc = _eval_operand_val(ops[3], env, known_shared) if len(ops) >= 4 else None
        is_mad = op.startswith("mad.")
        ci: int | None = None
        l_off = None
        l_stride: int | None = None
        if va["const_int"] == 0 or vb["const_int"] == 0:
            ci = (vc["const_int"] if (is_mad and vc is not None and vc["const_int"] is not None) else 0)
            tk = "cta_uniform"
            mul_info = None
        else:
            if va["const_int"] is not None and vb["const_int"] is not None:
                prod = va["const_int"] * vb["const_int"]
                if is_mad and vc is not None and vc["const_int"] is not None:
                    ci = _signed32(prod + vc["const_int"])
                elif not is_mad:
                    ci = _signed32(prod)
            # Bijective nonzero-constant scaling preserves lane_injective / warp_lane_injective ONLY if modularly injective! (#73 #12, #83 #4)
            mul_bits = 64 if ("wide" in op or ".s64" in op or ".u64" in op or ".b64" in op) else 32
            if va["tid_kind"] in ("lane_injective", "warp_lane_injective") and vb["const_int"] not in (None, 0):
                raw_off = None
                if va["lane_const_off"] is not None:
                    raw_off = va["lane_const_off"] * int(vb["const_int"])
                    if is_mad and vc is not None and vc["const_int"] is not None:
                        raw_off += int(vc["const_int"])
                    elif is_mad and vc is not None:
                        raw_off = None
                raw_st = (int(va["lane_stride"]) * int(vb["const_int"])) if va.get("lane_stride") is not None else None
                tk, ci_mod, l_off, l_stride = _normalize_modular_lane_affine(raw_off, raw_st, mul_bits, maxntid, va["tid_kind"])
                if ci_mod is not None:
                    ci = ci_mod
            elif vb["tid_kind"] in ("lane_injective", "warp_lane_injective") and va["const_int"] not in (None, 0):
                raw_off = None
                if vb["lane_const_off"] is not None:
                    raw_off = vb["lane_const_off"] * int(va["const_int"])
                    if is_mad and vc is not None and vc["const_int"] is not None:
                        raw_off += int(vc["const_int"])
                    elif is_mad and vc is not None:
                        raw_off = None
                raw_st = (int(vb["lane_stride"]) * int(va["const_int"])) if vb.get("lane_stride") is not None else None
                tk, ci_mod, l_off, l_stride = _normalize_modular_lane_affine(raw_off, raw_st, mul_bits, maxntid, vb["tid_kind"])
                if ci_mod is not None:
                    ci = ci_mod
            else:
                tk = va["tid_kind"] if _TID_ORDER[va["tid_kind"]] >= _TID_ORDER[vb["tid_kind"]] else vb["tid_kind"]
            mul_info = {
                "line": ins["line"],
                "idx": idx,
                "const_idx": va["const_int"],
                "const_stride": vb["const_int"],
                "const_add": (vc["const_int"] if (is_mad and vc is not None and vc["const_int"] is not None) else 0),
                "has_sym_add": bool(is_mad and vc is not None and vc["const_int"] is None),
                "shift_bits": 0,
                "is_wide": "wide" in op,
            }
        _assign(
            dsts[0],
            _new_reg_val(
                def_id=idx,
                tid_kind=tk,
                const_int=ci,
                lane_const_off=l_off,
                lane_stride=l_stride,
                ctaid_y_dep=bool(va["ctaid_y_dep"] or vb["ctaid_y_dep"] or (vc["ctaid_y_dep"] if vc else False)),
                int32_mul_info=mul_info if not ("wide" in op) else None,
                val_sig=("const_int", ci) if ci is not None else (("uniform_reg", dsts[0], idx) if tk == "cta_uniform" else None),
            ),
        )
        return nxt

    if fam in ("int32_add", "int64_arith") and len(ops) >= 3:
        va = _eval_operand_val(ops[1], env, known_shared)
        vb = _eval_operand_val(ops[2], env, known_shared)
        ci: int | None = None
        if va["const_int"] is not None and vb["const_int"] is not None:
            if op.startswith("add."):
                ci = va["const_int"] + vb["const_int"]
            elif op.startswith("sub."):
                ci = va["const_int"] - vb["const_int"]
            elif op.startswith("mul."):
                ci = va["const_int"] * vb["const_int"]
        # Pointer arithmetic: shift `ptr_targets` by constant offset or mark CTA-private ONLY when provably CTA-injective!
        ptrs: set[tuple[str, int | None, bool, int | None]] = set()
        if not op.startswith("mul.") and (va["ptr_targets"] or vb["ptr_targets"]):
            va_conc = any(not s.startswith("<") for s, _, _, _ in va["ptr_targets"])
            vb_conc = any(not s.startswith("<") for s, _, _, _ in vb["ptr_targets"])
            if va_conc and not vb_conc:
                p_src, o_src = va, vb
            elif vb_conc and not va_conc:
                p_src, o_src = vb, va
            else:
                p_src = va if va["ptr_targets"] else vb
                o_src = vb if va["ptr_targets"] else va
            o_is_cta_priv = (
                (o_src["tid_kind"] == "lane_injective" and cta_is_1d)
                or (o_src["tid_kind"] == "warp_lane_injective" and single_warp)
            )
            for sym, boff, priv, bstride in p_src["ptr_targets"]:
                if op.startswith("add.") and o_src["const_int"] is not None:
                    ptrs.add((sym, (boff + o_src["const_int"]) if boff is not None else None, priv, bstride))
                elif op.startswith("sub.") and o_src["const_int"] is not None and p_src is va:
                    ptrs.add((sym, (boff - o_src["const_int"]) if boff is not None else None, priv, bstride))
                elif o_is_cta_priv and not priv:
                    lo_o = o_src.get("lane_const_off")
                    ls_o = o_src.get("lane_stride")
                    comb_off = (boff + lo_o) if (boff is not None and lo_o is not None) else None
                    ptrs.add((sym, comb_off, True, ls_o))
                else:
                    ptrs.add((sym, None, False, None))

        # Track constant displacement AND affine stride on lane-injective offsets (`4*tid + 4`)! (PTX-13, #73 #12)
        l_off = None
        l_stride = None
        if not ptrs:
            if va["tid_kind"] in ("lane_injective", "warp_lane_injective") and vb["const_int"] is not None:
                tk = va["tid_kind"]
                if va["lane_const_off"] is not None:
                    if op.startswith("add."):
                        l_off = va["lane_const_off"] + int(vb["const_int"])
                        l_stride = va.get("lane_stride")
                    elif op.startswith("sub."):
                        l_off = va["lane_const_off"] - int(vb["const_int"])
                        l_stride = va.get("lane_stride")
                    elif op.startswith("mul."):
                        if vb["const_int"] == 0:
                            tk = "cta_uniform"
                            ci = 0
                        else:
                            ar_bits = 64 if (".s64" in op or ".u64" in op or ".b64" in op) else 32
                            raw_off = va["lane_const_off"] * int(vb["const_int"])
                            raw_st = (int(va["lane_stride"]) * int(vb["const_int"])) if va.get("lane_stride") is not None else None
                            tk, ci_mod, l_off, l_stride = _normalize_modular_lane_affine(raw_off, raw_st, ar_bits, maxntid, va["tid_kind"])
                            if ci_mod is not None:
                                ci = ci_mod
            elif vb["tid_kind"] in ("lane_injective", "warp_lane_injective") and va["const_int"] is not None and op.startswith(("add.", "mul.")):
                tk = vb["tid_kind"]
                if vb["lane_const_off"] is not None:
                    if op.startswith("add."):
                        l_off = vb["lane_const_off"] + int(va["const_int"])
                        l_stride = vb.get("lane_stride")
                    elif va["const_int"] == 0:
                        tk = "cta_uniform"
                        ci = 0
                    else:
                        ar_bits = 64 if (".s64" in op or ".u64" in op or ".b64" in op) else 32
                        raw_off = vb["lane_const_off"] * int(va["const_int"])
                        raw_st = (int(vb["lane_stride"]) * int(va["const_int"])) if vb.get("lane_stride") is not None else None
                        tk, ci_mod, l_off, l_stride = _normalize_modular_lane_affine(raw_off, raw_st, ar_bits, maxntid, vb["tid_kind"])
                        if ci_mod is not None:
                            ci = ci_mod
            else:
                tk = va["tid_kind"] if _TID_ORDER[va["tid_kind"]] >= _TID_ORDER[vb["tid_kind"]] else vb["tid_kind"]
        else:
            tk = va["tid_kind"] if _TID_ORDER[va["tid_kind"]] >= _TID_ORDER[vb["tid_kind"]] else vb["tid_kind"]

        # Propagate int32 mul info through `add.s32` (adding const_add or marking has_sym_add) and i64_from_i32_mul
        mul_info = va["int32_mul_info"] or vb["int32_mul_info"]
        if fam == "int32_add" and mul_info and op.startswith("add."):
            other = vb if va["int32_mul_info"] else va
            mi = dict(mul_info)
            if other["const_int"] is not None:
                mi["const_add"] = mi.get("const_add", 0) + int(other["const_int"])
            else:
                mi["has_sym_add"] = True
            mul_info = mi
        i64_mul = va["i64_from_i32_mul"] or vb["i64_from_i32_mul"]
        if fam == "int64_arith" and i64_mul and op.startswith("mul."):
            other = vb if va["i64_from_i32_mul"] else va
            if other["const_int"] in (2, 4, 8, 16):
                mi = dict(i64_mul)
                mi["shift_bits"] = mi.get("shift_bits", 0) + int(round(math.log2(other["const_int"])))
                i64_mul = mi
        _assign(
            dsts[0],
            _new_reg_val(
                def_id=idx,
                tid_kind=tk,
                const_int=ci,
                lane_const_off=l_off,
                lane_stride=l_stride,
                ptr_targets=frozenset(ptrs),
                ctaid_y_dep=bool(va["ctaid_y_dep"] or vb["ctaid_y_dep"]),
                int32_mul_info=mul_info,
                i64_from_i32_mul=i64_mul,
                val_sig=("const_int", ci) if ci is not None else (("uniform_reg", dsts[0], idx) if tk == "cta_uniform" else None),
            ),
        )
        return nxt

    if fam == "cvt" and len(ops) >= 2:
        va = _eval_operand_val(ops[1], env, known_shared)
        i64_mul = va["i64_from_i32_mul"]
        if ("s64.s32" in op or "u64.u32" in op or "u64.s32" in op or "s64.u32" in op) and va["int32_mul_info"]:
            i64_mul = dict(va["int32_mul_info"])
            i64_mul["cvt_line"] = ins["line"]
            i64_mul["cvt_idx"] = idx
        _assign(
            dsts[0],
            _new_reg_val(
                def_id=idx,
                tid_kind=va["tid_kind"],
                const_int=va["const_int"],
                const_bool=va.get("const_bool"),
                const_float=va["const_float"],
                raw_bits32=va["raw_bits32"],
                from_bit_mov=va["from_bit_mov"],
                lane_const_off=va["lane_const_off"],
                lane_stride=va.get("lane_stride"),
                fp_class=va["fp_class"],
                ptr_targets=va["ptr_targets"],
                ctaid_y_dep=va["ctaid_y_dep"],
                i64_from_i32_mul=i64_mul,
                val_sig=va["val_sig"],
            ),
        )
        return nxt

    if fam == "fp_max" and len(ops) >= 3:
        va = _eval_fp_operand_val(ops[1], env, known_shared, op)
        vb = _eval_fp_operand_val(ops[2], env, known_shared, op)
        fc = va["fp_class"] | vb["fp_class"]
        if "neg_inf" not in va["fp_class"] or "neg_inf" not in vb["fp_class"]:
            fc = fc - {"neg_inf"}
        cf = max(va["const_float"], vb["const_float"]) if (va["const_float"] is not None and vb["const_float"] is not None) else None
        _assign(
            dsts[0],
            _new_reg_val(
                def_id=idx,
                const_float=cf,
                fp_class=fc,
                from_max=("neg_inf" in fc),
            ),
        )
        return nxt

    if fam == "fp_sub" and len(ops) >= 3:
        va = _eval_fp_operand_val(ops[1], env, known_shared, op)
        vb = _eval_fp_operand_val(ops[2], env, known_shared, op)
        fc = va["fp_class"] | vb["fp_class"]
        neginf_risk = ("neg_inf" in va["fp_class"] and "neg_inf" in vb["fp_class"])
        if neginf_risk:
            fc = fc | {"nan"}
        nsrcs_set: set[tuple[str, int | None]] = set()
        if neginf_risk:
            t1, t2 = ops[1].strip(), ops[2].strip()
            if t1 == t2:
                nsrcs_set.add((t1, env.get(t1, {}).get("def_id")))
            elif vb["from_max"]:
                nsrcs_set.add((t2, env.get(t2, {}).get("def_id")))
            elif va["from_max"]:
                nsrcs_set.add((t1, env.get(t1, {}).get("def_id")))
            else:
                nsrcs_set.add((t1, env.get(t1, {}).get("def_id")))
                nsrcs_set.add((t2, env.get(t2, {}).get("def_id")))
        cf = (va["const_float"] - vb["const_float"]) if (va["const_float"] is not None and vb["const_float"] is not None) else None
        _assign(
            dsts[0],
            _new_reg_val(
                def_id=idx,
                const_float=cf,
                fp_class=fc,
                neginf_sub_risk=neginf_risk,
                neginf_srcs=frozenset(nsrcs_set),
            ),
        )
        return nxt

    if fam in ("fp_add", "fp_mul", "fp_fma", "fp_div", "fp_approx", "fp_rcp", "fp_sqrt", "fp_min"):
        srcs = [_eval_fp_operand_val(o, env, known_shared, op) for o in ops[1:]]
        fc: set[str] = set()
        for sv in srcs:
            fc.update(sv["fp_class"])
        if not fc:
            fc = set(_FP_CLASS_UNKNOWN)
        cf: float | None = None
        if len(srcs) >= 2 and srcs[0]["const_float"] is not None and srcs[1]["const_float"] is not None:
            a_f, b_f = srcs[0]["const_float"], srcs[1]["const_float"]
            if math.isfinite(a_f) and math.isfinite(b_f):
                if fam == "fp_mul":
                    cf = a_f * b_f
                elif fam == "fp_add":
                    cf = a_f + b_f
                elif fam == "fp_min":
                    cf = min(a_f, b_f)
                elif fam == "fp_div" and b_f != 0.0:
                    cf = a_f / b_f
        if cf is not None and math.isfinite(cf):
            if ".ftz" in op and ".f32" in op and cf != 0.0 and abs(cf) < _FP_FORMAT_PARAMS["fp32"]["min_normal"]:
                cf = 0.0
                fc = {"zero", "subnormal"}
            else:
                fc = set(_classify_float_val(cf))
        from_ftz_ex2 = bool(fam == "fp_approx" and op.startswith("ex2.approx") and ".ftz" in op)
        if from_ftz_ex2:
            fc.add("zero")
            fc.add("subnormal")
        if fam in ("fp_add", "fp_fma") and any(sv["from_ftz_ex2"] for sv in srcs):
            from_ftz_ex2 = True
            fc.add("subnormal")
        _assign(dsts[0], _new_reg_val(def_id=idx, const_float=cf, fp_class=frozenset(fc), from_ftz_ex2=from_ftz_ex2))
        return nxt

    # Default overwrite: kill stale properties on all dst regs with fresh def_id (PTX-21)
    # Preserve distinct `<param:name>` symbolic identities for `.param` pointer loads so initializing `[%p0]`
    # NEVER marks a distinct parameter `[%p1]` initialized! (#73 #10)
    is_ptr_load = fam in ("ld_param", "ld_global", "ld_shared", "ld_generic") and (
        ".u64" in op or ".b64" in op or ".s64" in op or (fam == "ld_param" and ".u32" in op)
    )
    unk_ptrs: frozenset[tuple[str, int | None, bool, int | None]] = frozenset()
    if is_ptr_load:
        if fam == "ld_param" and len(ops) >= 2:
            m_par = re.search(r"\[\s*([%$A-Za-z_][%$A-Za-z0-9_]*)\s*(?:([+-])\s*(0[xX][0-9a-fA-F]+|\d+))?\s*\]", ops[1])
            if m_par:
                p_off = 0
                if m_par.group(2) and m_par.group(3):
                    mag = _decode_ptx_int_literal(m_par.group(3)) or 0
                    p_off = -mag if m_par.group(2) == "-" else mag
                unk_ptrs = frozenset({(f"<param:{m_par.group(1)}>", p_off, False, None)})
            else:
                unk_ptrs = frozenset({("<unknown_shared>", None, False, None)})
        else:
            unk_ptrs = frozenset({("<unknown_shared>", None, False, None)})
    dst_tk = "cta_uniform" if fam == "ld_param" else "tid_divergent"
    for d in dsts:
        _assign(d, _new_reg_val(def_id=idx, tid_kind=dst_tk, fp_class=_FP_CLASS_UNKNOWN, ptr_targets=unk_ptrs))
    return nxt


def _compute_reaching_env(
    cfg: dict[str, Any],
    known_shared: set[str],
    *,
    maxntid: int | None = None,
    launch_dims: tuple[int, int, int] | None = None,
) -> tuple[dict[int, dict[str, dict[str, Any]]], bool]:
    """Forward worklist reaching-definition analysis producing `env_in[ins_idx]` for every reachable instruction."""
    blocks = cfg["blocks"]
    succs = cfg["succs"]
    reachable = cfg["reachable"]
    exit_id = cfg["exit_id"]

    bb_in: dict[int, dict[str, dict[str, Any]]] = {0: {}}
    ins_env_in: dict[int, dict[str, dict[str, Any]]] = {}
    q = deque([0])
    in_q = {0}
    steps = 0
    max_steps = max(2048, 32 * max(1, len(blocks)))

    while q and steps < max_steps:
        steps += 1
        bid = q.popleft()
        in_q.discard(bid)
        if bid == exit_id or bid not in reachable:
            continue
        cur = dict(bb_in.get(bid, {}))
        for ins in blocks[bid]["insns"]:
            ins_env_in[ins["idx"]] = cur
            cur = _step_reaching_ins(ins, cur, known_shared, maxntid=maxntid, launch_dims=launch_dims)
        for nxt_b in succs[bid]:
            if nxt_b == exit_id or nxt_b not in reachable:
                continue
            if nxt_b not in bb_in:
                bb_in[nxt_b] = cur
                if nxt_b not in in_q:
                    q.append(nxt_b)
                    in_q.add(nxt_b)
            else:
                merged = _join_env(bb_in[nxt_b], cur)
                if merged != bb_in[nxt_b]:
                    bb_in[nxt_b] = merged
                    if nxt_b not in in_q:
                        q.append(nxt_b)
                        in_q.add(nxt_b)

    converged = len(q) == 0
    return ins_env_in, converged


def _compute_versioned_bb_guards(
    cfg: dict[str, Any],
    ins_env_in: dict[int, dict[str, dict[str, Any]]],
) -> dict[int, list[dict[str, Any]]]:
    """Compute exact versioned control-flow guards per reachable BB via conditional-edge dominance (PTX-17, PTX-21)."""
    blocks = cfg["blocks"]
    succs = cfg["succs"]
    reachable = cfg["reachable"]
    edge_conds = cfg["edge_conds"]
    dom = cfg["dom"]
    exit_id = cfg["exit_id"]

    guards: dict[int, list[dict[str, Any]]] = {b: [] for b in reachable if b != exit_id}

    for (u, v), (pred_reg, taken_truth, term_idx) in edge_conds.items():
        if u not in reachable or v not in reachable or v == exit_id:
            continue
        # Reachability from 0 when edge (u, v) is removed -> any block b with u in dom[b] NOT reached without (u, v)
        # is strictly guarded by edge (u, v)!
        without_edge: set[int] = set()
        dq = deque([0])
        while dq:
            cur = dq.popleft()
            if cur in without_edge:
                continue
            without_edge.add(cur)
            for nb in succs[cur]:
                if cur == u and nb == v:
                    continue
                if nb in reachable and nb != exit_id and nb not in without_edge:
                    dq.append(nb)

        p_val = ins_env_in.get(term_idx, {}).get(pred_reg, _new_reg_val())
        g_rec = {
            "branch_bb": u,
            "target_bb": v,
            "pred": pred_reg,
            "def_id": p_val.get("def_id"),
            "truth": bool(taken_truth),
            "pred_info": p_val.get("pred_info", ("unknown",)),
        }
        for b in guards:
            if b not in without_edge and u in dom.get(b, set()):
                guards[b].append(g_rec)

    return guards


def _effective_guards_for_ins(
    ins: dict[str, Any],
    bb_id: int,
    bb_guards: dict[int, list[dict[str, Any]]],
    env_in: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Combine dominating versioned CFG guards with the instruction's own `@p` / `@!p` predicate."""
    out = list(bb_guards.get(bb_id, []))
    if ins["pred"]:
        p_reg = ins["pred"]
        p_val = env_in.get(p_reg, _new_reg_val())
        out.append({
            "branch_bb": None,
            "target_bb": None,
            "pred": p_reg,
            "def_id": p_val.get("def_id"),
            "truth": not bool(ins["pred_neg"]),
            "pred_info": p_val.get("pred_info", ("unknown",)),
        })
    return out


def _guards_disjoint(g1: list[dict[str, Any]], g2: list[dict[str, Any]]) -> bool:
    """Return True iff guard lists `g1` and `g2` have provably disjoint participant sets."""
    for a in g1:
        for b in g2:
            if a["pred"] == b["pred"] and a["def_id"] is not None and a["def_id"] == b["def_id"] and a["truth"] != b["truth"]:
                return True
            if a["branch_bb"] is not None and a["branch_bb"] == b["branch_bb"] and a["truth"] != b["truth"]:
                # Same branch opposite arms -> disjoint only if same predicate definition (always true for same branch_bb!)
                return True
    return False


def _classify_cta_unique_guard(
    eff_guards: list[dict[str, Any]],
    maxntid: int | None,
    launch_dims: tuple[int, int, int] | None = None,
) -> tuple[str, tuple[Any, ...] | None]:
    """Classify CTA-uniqueness of `eff_guards` -> `(status, deterministic_leader_sig)`.

    `status` is one of:
      - `"dead"`: statically False guard (0 threads execute)
      - `"proven"`: provably <= 1 thread per CTA for all legal launches matching kernel directives
      - `"1d_assumed"`: <= 1 thread ONLY under an unstated 1D launch assumption (`ntid.y == ntid.z == 1`)
      - `"violated"`: multiple threads can execute concurrently
    `deterministic_leader_sig` is non-None ONLY when the exact same deterministic CTA-leader thread executes
    (never for `elect.sync` or conditional `(tid==0) && %q`!). (#73 #10, #73 #11)
    """
    zero_axes: set[str] = set()
    uncond_zero_axes: set[str] = set()
    has_warp_elect = False
    has_warp0 = False
    has_cond_leader = False
    for g in eff_guards:
        pi = g["pred_info"]
        truth = bool(g["truth"])
        if pi[0] == "const_bool":
            if truth != bool(pi[1]):
                return "dead", None
            continue
        if pi[0] == "cta_leader" and truth == bool(pi[1]):
            axes = pi[2] if len(pi) >= 3 else frozenset({"x"})
            zero_axes.update(axes)
            uncond_zero_axes.update(axes)
        elif pi[0] == "cta_leader_cond" and truth == bool(pi[1]):
            axes = pi[2] if len(pi) >= 3 else frozenset({"x"})
            zero_axes.update(axes)
            has_cond_leader = True
        if pi[0] == "warp_elect" and truth:
            has_warp_elect = True
        if pi[0] == "warp_subset" and truth and bool(pi[2]):  # is_warp0 == True (e.g. tid < 32 or warpid == 0)
            has_warp0 = True

    if launch_dims is not None:
        req_axes = {"x"}
        if launch_dims[1] > 1:
            req_axes.add("y")
        if launch_dims[2] > 1:
            req_axes.add("z")
        if req_axes <= zero_axes:
            det_sig = ("tid_zero", frozenset(req_axes)) if (req_axes <= uncond_zero_axes and not has_cond_leader and not has_warp_elect) else None
            return "proven", det_sig
        if has_warp_elect:
            if maxntid is not None and maxntid <= 32:
                return "proven", None
            if has_warp0 and (req_axes - {"x"} <= zero_axes):
                return "proven", None
        return "violated", None

    # No `.reqntid`/`.maxntid` launch dimensions declared:
    if {"x", "y", "z"} <= zero_axes:
        det_sig = ("tid_zero", frozenset({"x", "y", "z"})) if ({"x", "y", "z"} <= uncond_zero_axes and not has_cond_leader and not has_warp_elect) else None
        return "proven", det_sig
    if "x" in zero_axes:
        det_sig = ("tid_zero", frozenset(zero_axes)) if ("x" in uncond_zero_axes and not has_cond_leader and not has_warp_elect) else None
        return "1d_assumed", det_sig
    if has_warp_elect and has_warp0:
        return "1d_assumed", None
    return "violated", None


def _is_statically_dead_guard(eff_guards: list[dict[str, Any]]) -> bool:
    """Return True iff `eff_guards` is statically unsatisfiable (constant False or contradictory predicates) (#83 P1)."""
    seen_defs: dict[tuple[str, int], bool] = {}
    seen_bbs: dict[int, bool] = {}
    for g in eff_guards:
        pi = g.get("pred_info", ("unknown",))
        truth = bool(g["truth"])
        if pi and pi[0] == "const_bool" and truth != bool(pi[1]):
            return True
        did = g.get("def_id")
        if did is not None:
            k = (g["pred"], did)
            if k in seen_defs and seen_defs[k] != truth:
                return True
            seen_defs[k] = truth
        bbb = g.get("branch_bb")
        if bbb is not None:
            if bbb in seen_bbs and seen_bbs[bbb] != truth:
                return True
            seen_bbs[bbb] = truth
    return False


def _guard_issuer_multiplicity(
    eff_guards: list[dict[str, Any]],
    maxntid: int | None,
    reqntid: int | None,
    launch_dims: tuple[int, int, int] | None = None,
) -> tuple[int, int | None]:
    """Compute `(min_issuers, max_issuers)` active threads within a CTA given CTA-uniform guards hold (#83 #1/#2)."""
    if _is_statically_dead_guard(eff_guards):
        return 0, 0
    cta_min = int(reqntid) if reqntid is not None else 1
    cta_max: int | None = int(reqntid) if reqntid is not None else (int(maxntid) if maxntid is not None else None)

    t_guards = [g for g in eff_guards if g["pred_info"][0] not in ("cta_uniform", "const_bool")]
    if not t_guards:
        return cta_min, cta_max

    uniq_st, det_sig = _classify_cta_unique_guard(eff_guards, maxntid, launch_dims)
    has_cond_leader = any(g["pred_info"][0] == "cta_leader_cond" for g in t_guards)
    has_unknown_div = any(g["pred_info"][0] in ("thread_divergent", "unknown", "warp_uniform") for g in t_guards)
    has_elect = any(g["pred_info"][0] == "warp_elect" and bool(g["truth"]) for g in t_guards)

    if uniq_st == "proven":
        if det_sig is not None and not has_cond_leader and not has_unknown_div:
            return 1, 1
        if has_elect and not has_cond_leader and not has_unknown_div:
            return 1, 1
        return 0, 1
    if uniq_st == "1d_assumed":
        if not has_cond_leader and not has_unknown_div and launch_dims is None:
            return 1, cta_max
        return 0, cta_max

    # Check pure `warp_elect` across all warps in the CTA (e.g. `elect.sync` without `warp0`)
    if has_elect and all(g["pred_info"][0] == "warp_elect" and bool(g["truth"]) for g in t_guards):
        if reqntid is not None:
            nw = max(1, (int(reqntid) + 31) // 32)
            return nw, nw
        if cta_max is not None:
            return 1, max(1, (cta_max + 31) // 32)
        return 1, None

    # Exact 1D single-predicate partition counts when `.reqntid` is declared (e.g. `tid.x < 32` vs `!(tid.x < 32)`)
    is_1d_exact = reqntid is not None and launch_dims is not None and launch_dims[1] == 1 and launch_dims[2] == 1
    if len(t_guards) == 1 and is_1d_exact:
        g0 = t_guards[0]
        pi = g0["pred_info"]
        truth = bool(g0["truth"])
        n_tot = int(reqntid)
        if pi[0] == "warp_subset":
            c = int(pi[1])
            cnt = min(n_tot, c) if truth else max(0, n_tot - c)
            return cnt, cnt
        if pi[0] == "warp_subset_ge":
            c = int(pi[1])
            cnt = max(0, n_tot - c) if truth else min(n_tot, c)
            return cnt, cnt
        if pi[0] == "cta_leader" and truth != bool(pi[1]):
            cnt = max(0, n_tot - 1)
            return cnt, cnt

    # Conservative upper bound from `_guard_participant_bound`
    ub = _guard_participant_bound(t_guards, launch_dims)
    if ub is not None:
        if has_elect:
            ub = max(1, (ub + 31) // 32)
        if cta_max is not None:
            ub = min(ub, cta_max)
        return 0, ub
    if has_elect and cta_max is not None:
        return 0, max(1, (cta_max + 31) // 32)
    return 0, cta_max


def _is_cta_unique_guard(
    eff_guards: list[dict[str, Any]],
    maxntid: int | None,
    launch_dims: tuple[int, int, int] | None = None,
) -> bool:
    """Return True iff `eff_guards` proves (or under 1D assumption implies) at most ONE thread per CTA executes (PTX-05)."""
    st, _ = _classify_cta_unique_guard(eff_guards, maxntid, launch_dims)
    return st in ("proven", "1d_assumed")


def _is_single_thread_guard(
    eff_guards: list[dict[str, Any]],
    maxntid: int | None = None,
    launch_dims: tuple[int, int, int] | None = None,
) -> bool:
    return _is_cta_unique_guard(eff_guards, maxntid, launch_dims)


def _guard_participant_bound(
    eff_guards: list[dict[str, Any]],
    launch_dims: tuple[int, int, int] | None = None,
) -> int | None:
    """Return upper bound on participating threads implied by `eff_guards`, or None if full CTA / unknown."""
    bound: int | None = None
    if _is_cta_unique_guard(eff_guards, None, launch_dims):
        return 1
    for g in eff_guards:
        pi = g["pred_info"]
        truth = g["truth"]
        if pi[0] == "warp_subset" and truth:
            cnt = int(pi[1])
            if launch_dims is not None and (launch_dims[1] > 1 or launch_dims[2] > 1):
                cnt = cnt * max(1, launch_dims[1]) * max(1, launch_dims[2])
            bound = cnt if bound is None else min(bound, cnt)
    return bound


def _guard_is_divergent_for_cta_bar(eff_guards: list[dict[str, Any]]) -> tuple[bool, str, dict[str, Any] | None]:
    """Check if `eff_guards` restricts a CTA barrier. Returns `(is_restricted, kind, primary_guard)`."""
    for g in eff_guards:
        pi = g["pred_info"]
        truth = g["truth"]
        if pi[0] == "thread_divergent":
            return True, "thread_divergent", g
        if pi[0] in ("cta_leader", "cta_leader_cond"):
            # BOTH positive (`tid == 0`, 1 thread) AND negative (`tid != 0`, N-1 threads) are divergent for CTA bar.sync! (PTX-11)
            return True, ("cta_leader_only" if truth == bool(pi[1]) else "cta_leader_excluded"), g
        if pi[0] == "warp_elect":
            return True, "warp_elect", g
    for g in eff_guards:
        pi = g["pred_info"]
        if pi[0] in ("warp_subset", "warp_subset_ge", "warp_uniform"):
            return True, "warp_subset", g
    return False, "full_cta", None


def _guard_lit_for_ins(ins: dict[str, Any], env_in: dict[str, dict[str, Any]]) -> tuple[str, int | None, bool] | None:
    if not ins["pred"]:
        return None
    p = ins["pred"]
    did = env_in.get(p, {}).get("def_id")
    return (p, did, not bool(ins["pred_neg"]))


def _lits_consistent(lits: frozenset[tuple[str, int | None, bool]], lit: tuple[str, int | None, bool]) -> bool:
    p, d, t = lit
    for p2, d2, t2 in lits:
        if p2 == p and d2 is not None and d2 == d and t2 != t:
            return False
    return True


def _add_lit_bounded(
    lits: frozenset[tuple[str, int | None, bool]],
    lit: tuple[str, int | None, bool],
    cap: int = 6,
) -> frozenset[tuple[str, int | None, bool]]:
    if len(lits) >= cap:
        return lits
    return lits | {lit}


def _analyze_ptx_kernel(
    kernel: dict[str, Any],
    shared_globals: list[dict[str, Any]],
    *,
    arch: str,
    spec_tol: dict[str, Any] | None,
    max_dim: int,
    use_z3: bool,
    input_bound: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """Run all 4 TensorLean-inspired verification pillars on one parsed PTX kernel."""
    kname = kernel["name"]
    insns: list[dict[str, Any]] = kernel["instructions"]
    cfg = kernel["cfg"]
    blocks = cfg["blocks"]
    succs = cfg["succs"]
    preds = cfg["preds"]
    reachable: set[int] = cfg["reachable"]
    exit_id: int = cfg["exit_id"]
    ins_to_bb: dict[int, int] = cfg.get("ins_to_bb", {})
    loops: list[dict[str, Any]] = cfg["loops"]
    maxntid: int | None = kernel.get("maxntid")
    launch_dims: tuple[int, int, int] | None = kernel.get("launch_dims")
    reqntid: int | None = kernel.get("reqntid")

    known_shared: set[str] = {s["name"] for s in shared_globals} | {s["name"] for s in kernel["local_shared"]}

    findings: list[dict[str, Any]] = []
    # Deduplicate by witness identity `(code, instr_idx, detail_key)` instead of `(code, line)` (PTX-23!)
    seen_finding_keys: set[tuple[str, int, str]] = set()
    solver_used = "z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback"
    analysis_complete = True
    budget_exhausted = False

    def _add_finding(
        code: str,
        category: str,
        severity: str,
        line: int,
        message: str,
        *,
        instr_idx: int = -1,
        detail_key: str = "",
        counterexample: dict[str, Any] | None = None,
        reference: str = "arXiv:2612.05654",
    ) -> None:
        key = (code, instr_idx, detail_key)
        if key in seen_finding_keys:
            return
        seen_finding_keys.add(key)
        findings.append({
            "code": code,
            "category": category,
            "severity": severity,
            "kernel": kname,
            "line": int(line),
            "instr_idx": int(instr_idx),
            "message": message,
            "counterexample": counterexample,
            "reference": reference,
        })

    # Report unresolved indirect branches and opaque/external function calls (PTX-02, PTX-17, PTX-23)
    for ub in cfg.get("unresolved_branches", []):
        analysis_complete = False
        _add_finding(
            ub["code"], "cfg_completeness", "medium", ub["line"], ub["message"],
            instr_idx=int(ub.get("instr_idx", -1)), detail_key=ub["message"], reference="PTX ISA .branchtargets",
        )
    for oc_i, oc in enumerate(kernel.get("opaque_calls", [])):
        analysis_complete = False
        oc_idx = int(oc.get("idx", -1))
        _add_finding(
            "PTX-OPAQUE-CALL", "cfg_completeness", "medium", oc["line"],
            f"Unresolved or recursive call to '{oc['callee']}' ({oc['reason']}); callee effects are not modeled.",
            instr_idx=oc_idx, detail_key=f"{oc['callee']}:{oc['line']}:{oc_idx if oc_idx >= 0 else oc_i}", reference="PTX-02",
        )

    if not insns or not blocks:
        return (
            {
                "name": kname,
                "line": kernel["line"],
                "maxntid": maxntid,
                "n_instructions": 0,
                "n_blocks": 0,
                "n_loops": 0,
                "analysis_complete": analysis_complete,
                "budget_exhausted": budget_exhausted,
                "hb_graph": {"nodes": 0, "po_edges": 0, "hb_edges": 0, "acyclic": True, "node_ranks": {}},
                "exempted_unordered_patterns": [],
                "loop_invariants": [],
                "fp_error_bound": None,
            },
            findings,
            solver_used,
        )

    # 1. Per-instruction forward reaching definitions & versioned CFG guards
    ins_env_in, env_conv = _compute_reaching_env(cfg, known_shared, maxntid=maxntid, launch_dims=launch_dims)
    if not env_conv:
        analysis_complete = False
        budget_exhausted = True
        _add_finding(
            "PTX-ANALYSIS-INCOMPLETE", "budget_exhausted", "medium", kernel["line"],
            "Reaching-definition worklist did not converge within step budget; kernel cannot be certified clean.",
            instr_idx=-1, detail_key="reaching_env",
        )
    bb_guards = _compute_versioned_bb_guards(cfg, ins_env_in)

    # Identify blocking wait-spin instructions & spin-loop blocks (BOTH `mbarrier.try_wait` and `mbarrier.test_wait`! PTX-16)
    wait_spin_waits: set[int] = set()
    wait_spin_bbs: set[int] = set()
    for lp in loops:
        if lp.get("is_wait_spin"):
            for bid in lp["blocks"]:
                wait_spin_bbs.add(bid)
                for ins in blocks[bid]["insns"]:
                    if ins["family"] in ("mbar_try_wait", "mbar_test_wait"):
                        wait_spin_waits.add(ins["idx"])

    # Drop unanimous wait-spin exit edges from `bb_guards`: every thread entering a blocking wait-spin exits when ready!
    if wait_spin_bbs:
        for b_k in list(bb_guards.keys()):
            bb_guards[b_k] = [
                g for g in bb_guards[b_k]
                if not (g.get("branch_bb") in wait_spin_bbs and g.get("target_bb") not in wait_spin_bbs)
            ]

    # Precompute effective guards per reachable instruction
    reach_insns: list[dict[str, Any]] = [
        ins for ins in insns if ins_to_bb.get(ins["idx"]) in reachable
    ]
    eff_guards_by_idx: dict[int, list[dict[str, Any]]] = {}
    for ins in reach_insns:
        bid = ins_to_bb[ins["idx"]]
        eff_guards_by_idx[ins["idx"]] = _effective_guards_for_ins(ins, bid, bb_guards, ins_env_in.get(ins["idx"], {}))

    def _bar_explicit_count(ins: dict[str, Any]) -> int | None:
        if ins["family"] not in ("bar_sync", "bar_arrive") or len(ins["operands"]) < 2:
            return None
        ec = _decode_ptx_int_literal(ins["operands"][1])
        if ec is None:
            ec = ins_env_in.get(ins["idx"], {}).get(ins["operands"][1].strip(), {}).get("const_int")
        return ec

    def _is_full_cta_bar_sync(ins: dict[str, Any]) -> bool:
        if ins["family"] != "bar_sync":
            return False
        if ins["pred"] is not None:
            return False
        eff_g = eff_guards_by_idx.get(ins["idx"], [])
        is_r, rk, _ = _guard_is_divergent_for_cta_bar(eff_g)
        if is_r and not (rk == "warp_subset" and len(ins["operands"]) < 2):
            return False
        if len(ins["operands"]) >= 2:
            ec = _bar_explicit_count(ins)
            # Partial or unproved barrier (`bar.sync 0, 32` or `.maxntid` without `.reqntid`) does NOT synchronize full CTA! (#73 #14)
            if ec is None or reqntid is None or ec < reqntid:
                return False
        return True

    def _has_init_unpub(st_set: frozenset[Any]) -> bool:
        return any(isinstance(x, tuple) and x[0] == "init_unpub" for x in st_set)

    def _has_active_or_init(st_set: frozenset[Any]) -> bool:
        return ("published" in st_set) or ("active" in st_set) or _has_init_unpub(st_set)

    def _publish_mbar_set(st_set: frozenset[Any]) -> frozenset[Any]:
        if not _has_init_unpub(st_set):
            return st_set
        return frozenset(x for x in st_set if not (isinstance(x, tuple) and x[0] == "init_unpub")) | {"published"}

    # -----------------------------------------------------------------------
    # 2. Worklist-to-Fixpoint Predicate-Split Sync/Async Dataflow
    #    Covers: PTX-MBAR-INIT, PTX-FENCE-PROXY, PTX-TCGEN05-WAIT,
    #            PTX-WGMMA-WAIT, PTX-CLUSTER-NESTED, PTX-STBULK-SYNC
    # -----------------------------------------------------------------------

    def _empty_sync_state() -> dict[str, Any]:
        return {
            # cluster_pending: frozenset of (count in {0,1,2}, guard_lits)
            "cluster": frozenset({(0, frozenset())}),
            # dirty_smem: frozenset of (sym, off, width, guard_lits, ins_idx)
            "dirty_smem": frozenset(),
            # tcgen_ld: frozenset of (ins_idx, frozenset[dst_regs], guard_lits)
            "tcgen_ld": frozenset(),
            # tcgen_st: frozenset of (ins_idx, frozenset[src_regs], guard_lits)
            "tcgen_st": frozenset(),
            # wgmma_uncomm: frozenset of (ins_idx, frozenset[regs], guard_lits)
            "wgmma_uncomm": frozenset(),
            # wgmma_comm: frozenset of (age_capped_8, ins_idx, frozenset[regs], guard_lits)
            "wgmma_comm": frozenset(),
            # stbulk: frozenset of (sym, off, size_bytes, guard_lits, ins_idx)
            "stbulk": frozenset(),
            # mbar_life: dict[mbar_key, frozenset[{"uninit", "init", "active"}]]
            "mbar_life": {},
        }

    def _join_sync_state(s1: dict[str, Any], s2: dict[str, Any]) -> dict[str, Any]:
        cl = s1["cluster"] | s2["cluster"]
        if len(cl) > 24:
            # Sound widening: preserve max count without dropping pending arrival!
            cl = frozenset({(max(c for c, _ in cl), frozenset())})
        ds = s1["dirty_smem"] | s2["dirty_smem"]
        if len(ds) > 64:
            ds = frozenset({("<unknown_shared>", None, 1, frozenset(), -1)})
        sb = s1["stbulk"] | s2["stbulk"]
        if len(sb) > 64:
            sb = frozenset({("<unknown_shared>", None, 128, frozenset(), -1)})
        ml = dict(s1["mbar_life"])
        for mk, vs in s2["mbar_life"].items():
            ml[mk] = ml.get(mk, frozenset({"uninit"})) | vs
        # Ensure keys only in s1 also record `"uninit"` from s2!
        for mk in list(ml.keys()):
            if mk not in s2["mbar_life"]:
                ml[mk] = ml[mk] | {"uninit"}
        return {
            "cluster": cl,
            "dirty_smem": ds,
            "tcgen_ld": s1["tcgen_ld"] | s2["tcgen_ld"],
            "tcgen_st": s1["tcgen_st"] | s2["tcgen_st"],
            "wgmma_uncomm": s1["wgmma_uncomm"] | s2["wgmma_uncomm"],
            "wgmma_comm": s1["wgmma_comm"] | s2["wgmma_comm"],
            "stbulk": sb,
            "mbar_life": ml,
        }

    def _step_sync_ins(ins: dict[str, Any], st: dict[str, Any], *, report: bool) -> dict[str, Any]:
        nonlocal analysis_complete
        fam = ins["family"]
        op = ins["opcode"].lower()
        ops = ins["operands"]
        idx = ins["idx"]
        ln = ins["line"]
        env = ins_env_in.get(idx, {})
        eff_g = eff_guards_by_idx.get(idx, [])
        # Skip ALL instruction effects and diagnostics when effective guard is statically dead (0 active threads)! (#83 P1)
        if _is_statically_dead_guard(eff_g):
            return st
        lit = _guard_lit_for_ins(ins, env)
        neg_lit = (lit[0], lit[1], not lit[2]) if lit is not None else None
        # Only CTA-uniform predicates denote mutually exclusive CTA executions for CTA-wide shared/st.bulk hazards! (#73 #13)
        lit_is_cta_uniform = (lit is not None) and (env.get(lit[0], {}).get("tid_kind") == "cta_uniform")
        cta_lit = lit if lit_is_cta_uniform else None
        neg_cta_lit = neg_lit if lit_is_cta_uniform else None

        cl = st["cluster"]
        ds = st["dirty_smem"]
        tld = st["tcgen_ld"]
        tst = st["tcgen_st"]
        wu = st["wgmma_uncomm"]
        wc = st["wgmma_comm"]
        sb = st["stbulk"]
        ml = dict(st["mbar_life"])

        def _lit_ok(existing_lits: frozenset[tuple[str, int | None, bool]]) -> bool:
            return lit is None or _lits_consistent(existing_lits, lit)

        def _cta_lit_ok(existing_lits: frozenset[tuple[str, int | None, bool]]) -> bool:
            return cta_lit is None or _lits_consistent(existing_lits, cta_lit)

        # ---- Check live TCGEN05.ld / TCGEN05.st hazards on EVERY instruction (PTX-09) ----
        src_regs = set(_extract_src_regs(ins, known_shared))
        dst_regs = set(_extract_dst_regs(ins, known_shared))
        all_touched_regs = src_regs | dst_regs

        if report and tld and fam != "tcgen_wait_ld":
            for t_idx, t_regs, t_lits in tld:
                if not _lit_ok(t_lits):
                    continue
                overlap_r = sorted(t_regs & all_touched_regs)
                if overlap_r:
                    _add_finding(
                        "PTX-TCGEN05-WAIT", "sync_async_hazard", "high", ln,
                        f"Instruction '{ins['opcode']}' accesses tcgen05.ld register(s) {overlap_r} before `tcgen05.wait::ld`.",
                        instr_idx=idx, detail_key=f"ld_reg:{t_idx}", reference="FA4 #3208/#3261",
                    )
                elif fam in ("bar_sync", "mbar_arrive", "mbar_expect_tx", "tcgen_commit", "tcgen_mma", "cluster_arrive"):
                    _add_finding(
                        "PTX-TCGEN05-WAIT", "sync_async_hazard", "high", ln,
                        f"'{ins['opcode']}' executes with pending `tcgen05.ld` (from line {insns[t_idx]['line']}) without `tcgen05.wait::ld`.",
                        instr_idx=idx, detail_key=f"ld_sync:{t_idx}", reference="FA4 #3208/#3261",
                    )

        if report and tst and fam != "tcgen_wait_st":
            for t_idx, t_regs, t_lits in tst:
                if not _lit_ok(t_lits):
                    continue
                # Same-warp `tcgen05.st` -> `tcgen05.ld` with disjoint register tuples is ISA-pipelined! (PTX-09)
                if fam == "tcgen_ld" and not (t_regs & all_touched_regs):
                    continue
                clobber_r = sorted(t_regs & dst_regs)
                if clobber_r:
                    _add_finding(
                        "PTX-TCGEN05-WAIT", "sync_async_hazard", "high", ln,
                        f"Instruction '{ins['opcode']}' overwrites tcgen05.st source register(s) {clobber_r} before `tcgen05.wait::st`.",
                        instr_idx=idx, detail_key=f"st_clob:{t_idx}", reference="FA4 #3262",
                    )
                elif fam in ("bar_sync", "mbar_arrive", "mbar_expect_tx", "tcgen_commit", "tcgen_mma", "cluster_arrive"):
                    _add_finding(
                        "PTX-TCGEN05-WAIT", "sync_async_hazard", "high", ln,
                        f"'{ins['opcode']}' executes with pending `tcgen05.st` (from line {insns[t_idx]['line']}) without `tcgen05.wait::st`.",
                        instr_idx=idx, detail_key=f"st_sync:{t_idx}", reference="FA4 #3262",
                    )

        # ---- Check live WGMMA accumulator & regA hazards on EVERY instruction (PTX-10) ----
        if report and (wu or wc) and fam not in ("wgmma_mma", "wgmma_commit", "wgmma_wait", "wgmma_fence"):
            live_wgmma: list[tuple[int, frozenset[str], frozenset[tuple[str, int | None, bool]]]] = (
                [(w_i, w_r, w_l) for w_i, w_r, w_l in wu]
                + [(w_i, w_r, w_l) for _, w_i, w_r, w_l in wc]
            )
            for w_idx, w_regs, w_lits in live_wgmma:
                if not _lit_ok(w_lits):
                    continue
                overlap_r = sorted(w_regs & all_touched_regs)
                if overlap_r:
                    _add_finding(
                        "PTX-WGMMA-WAIT", "sync_async_hazard", "high", ln,
                        f"Instruction '{ins['opcode']}' accesses in-flight `wgmma.mma_async` operand register(s) {overlap_r} without `wgmma.commit_group` + `wgmma.wait_group`.",
                        instr_idx=idx, detail_key=f"wgmma_reg:{w_idx}", reference="arXiv:2612.05654 §4.1",
                    )
                    break
                if fam in ("bar_sync", "mbar_arrive", "mbar_expect_tx", "cluster_arrive"):
                    _add_finding(
                        "PTX-WGMMA-WAIT", "sync_async_hazard", "high", ln,
                        f"Barrier/release '{ins['opcode']}' executes while `wgmma.mma_async` (line {insns[w_idx]['line']}) is still in flight.",
                        instr_idx=idx, detail_key=f"wgmma_sync:{w_idx}", reference="arXiv:2612.05654 §4.1",
                    )
                    break

        # ---- Check pending `st.bulk` against ALL overlapping accesses (PTX-12, #73 #13) ----
        if report and sb and fam in ("ld_shared", "st_shared", "tma_store", "tma_load", "wgmma_mma", "st_bulk", "atomic"):
            c_tgts: frozenset[tuple[str, int | None, bool, int | None]] = frozenset()
            c_w = _access_width_bytes(op)
            if fam == "ld_shared" and len(ops) >= 2:
                c_tgts = _parse_bracket_operand(ops[1], env, known_shared)
            elif fam in ("st_shared", "st_bulk") and ops:
                c_tgts = _parse_bracket_operand(ops[0], env, known_shared)
                if fam == "st_bulk" and len(ops) >= 2:
                    c_w = _decode_ptx_int_literal(ops[1]) or 128
            elif fam == "tma_store" and len(ops) >= 2:
                c_tgts = _parse_bracket_operand(ops[1], env, known_shared)
                c_w = _decode_ptx_int_literal(ops[2]) if len(ops) >= 3 else 128
                c_w = c_w or 128
            elif fam == "tma_load" and ops:
                c_tgts = _parse_bracket_operand(ops[0], env, known_shared)
                c_w = 128
            elif fam == "atomic" and ".shared" in op:
                for o in ops:
                    if "[" in o:
                        c_tgts = _parse_bracket_operand(o, env, known_shared)
                        break
            elif fam == "wgmma_mma":
                c_tgts = frozenset({("<unknown_shared>", None, False, None)})
            if c_tgts:
                for b_sym, b_off, b_sz, b_lits, b_idx in sb:
                    if b_idx == idx or not _cta_lit_ok(b_lits):
                        continue
                    if _target_sets_overlap(frozenset({(b_sym, b_off, False, None)}), b_sz, c_tgts, c_w):
                        _add_finding(
                            "PTX-STBULK-SYNC", "sync_async_hazard", "high", ln,
                            f"'{ins['opcode']}' accesses shared region overlapping pending `st.bulk` (line {insns[b_idx]['line']}) without intervening barrier/fence.",
                            instr_idx=idx, detail_key=f"stbulk:{b_idx}", reference="TileLang #2699/#2703",
                        )
                        break

        # ---- State transitions (with predicate splitting for PTX-06 & launch/issuer/param precision #73 #10/#11!) ----
        if fam == "mbar_init":
            mkeys = _mbar_keys_from_ins(ins, env, known_shared)
            uniq_status, init_sig = _classify_cta_unique_guard(eff_g, maxntid, launch_dims)
            has_cond_leader = any(g["pred_info"][0] == "cta_leader_cond" for g in eff_g)
            # Check whether direct `@p` predicate is solely an unconditional leader/elect thread-selector
            direct_is_thread_selector = False
            if lit is not None and not has_cond_leader:
                p_info = env.get(lit[0], {}).get("pred_info", ("unknown",))
                if p_info[0] in ("cta_leader", "warp_elect") and lit[2]:
                    direct_is_thread_selector = True
            if report:
                if uniq_status == "violated":
                    _add_finding(
                        "PTX-MBAR-INIT", "sync_mbarrier", "high", ln,
                        "`mbarrier.init` is not guarded by a CTA-unique leader over all CTA dimensions (x,y,z).",
                        instr_idx=idx, detail_key="not_cta_unique", reference="FA4 #3197",
                    )
                elif uniq_status == "dead":
                    _add_finding(
                        "PTX-MBAR-INIT", "sync_mbarrier", "high", ln,
                        "`mbarrier.init` guard evaluates statically to False (zero threads initialize the mbarrier).",
                        instr_idx=idx, detail_key="dead_init", reference="FA4 #3197",
                    )
                elif uniq_status == "1d_assumed":
                    analysis_complete = False
                    _add_finding(
                        "PTX-MBAR-LAUNCH-ASSUMPTION", "sync_mbarrier", "medium", ln,
                        "`mbarrier.init` guards only 1D `tid.x==0` / warp-0 without `.reqntid`/`.maxntid`; CTA-uniqueness requires a 1D launch (`ntid.y == ntid.z == 1`).",
                        instr_idx=idx, detail_key="1d_launch_assumption", reference="FA4 #3197",
                    )
                if uniq_status != "dead":
                    for mk in mkeys:
                        cur_l = ml.get(mk, frozenset({"uninit"}))
                        if _has_active_or_init(cur_l):
                            _add_finding(
                                "PTX-MBAR-INIT", "sync_mbarrier", "high", ln,
                                f"`mbarrier.init` re-initializes already active mbarrier {mk[0]} without intervening `mbarrier.inval`.",
                                instr_idx=idx, detail_key=f"reinit:{mk}", reference="FA4 #3197",
                            )
            if uniq_status != "dead":
                init_st: Any = "published" if (maxntid is not None and maxntid == 1) else ("init_unpub", init_sig)
                for mk in mkeys:
                    if (lit is None or direct_is_thread_selector) and not has_cond_leader:
                        ml[mk] = frozenset({init_st})
                    else:
                        ml[mk] = ml.get(mk, frozenset({"uninit"})) | {init_st}

        elif fam == "mbar_inval":
            mkeys = _mbar_keys_from_ins(ins, env, known_shared)
            for mk in mkeys:
                if lit is None:
                    ml[mk] = frozenset({"uninit"})
                else:
                    ml[mk] = ml.get(mk, frozenset({"uninit"})) | {"uninit"}

        elif fam == "fence_mbar_init":
            # `fence.mbarrier_init.release.cluster` publishes initialized mbarriers
            for mk in list(ml.keys()):
                ml[mk] = _publish_mbar_set(ml[mk])

        elif fam in ("mbar_arrive", "mbar_expect_tx", "mbar_try_wait", "mbar_test_wait", "cp_async_mbar_arrive"):
            mkeys = _mbar_keys_from_ins(ins, env, known_shared)
            _, cons_sig = _classify_cta_unique_guard(eff_g, maxntid, launch_dims)
            for mk in mkeys:
                cur_l = ml.get(mk, frozenset({"uninit"}))
                if report and "uninit" in cur_l:
                    _add_finding(
                        "PTX-MBAR-INIT", "sync_mbarrier", "high", ln,
                        f"'{ins['opcode']}' uses mbarrier '{mk[0]}' on a path without guaranteed prior `mbarrier.init`.",
                        instr_idx=idx, detail_key=f"uninit:{mk}", reference="PTX-05 / FA4 #3197",
                    )
                if report and _has_init_unpub(cur_l):
                    # Exempt ONLY when consumer is provably the EXACT SAME deterministic initializer thread! (#73 #10)
                    unpub_mismatch = any(
                        isinstance(st_i, tuple)
                        and st_i[0] == "init_unpub"
                        and (st_i[1] is None or cons_sig is None or st_i[1] != cons_sig)
                        for st_i in cur_l
                    )
                    if unpub_mismatch:
                        _add_finding(
                            "PTX-MBAR-INIT", "sync_mbarrier", "high", ln,
                            f"'{ins['opcode']}' uses mbarrier '{mk[0]}' across non-initializer threads without CTA publication (`bar.sync` / `fence.mbarrier_init`).",
                            instr_idx=idx, detail_key=f"unpub:{mk}", reference="PTX-05 / FA4 #3197",
                        )
                if "published" in cur_l:
                    ml[mk] = (cur_l - {"published"}) | {"active"}

        elif fam == "cluster_arrive":
            new_cl: set[tuple[int, frozenset[tuple[str, int | None, bool]]]] = set()
            for cnt, g_lits in cl:
                if lit is None:
                    if report and cnt >= 1:
                        _add_finding(
                            "PTX-CLUSTER-NESTED", "sync_cluster", "high", ln,
                            "Nested `barrier.cluster.arrive` reached before a matching `barrier.cluster.wait`.",
                            instr_idx=idx, detail_key="nested", reference="FA4 #3264",
                        )
                    new_cl.add((min(2, cnt + 1), g_lits))
                else:
                    # Taken path (predicate true)
                    if _lits_consistent(g_lits, lit):
                        if report and cnt >= 1:
                            _add_finding(
                                "PTX-CLUSTER-NESTED", "sync_cluster", "high", ln,
                                "Nested `barrier.cluster.arrive` reached before a matching `barrier.cluster.wait`.",
                                instr_idx=idx, detail_key="nested", reference="FA4 #3264",
                            )
                        new_cl.add((min(2, cnt + 1), _add_lit_bounded(g_lits, lit)))
                    # Skipped path (predicate false)
                    assert neg_lit is not None
                    if _lits_consistent(g_lits, neg_lit):
                        new_cl.add((cnt, _add_lit_bounded(g_lits, neg_lit)))
            cl = frozenset(new_cl) if new_cl else cl

        elif fam == "cluster_wait":
            new_cl = set()
            for cnt, g_lits in cl:
                if lit is None:
                    new_cl.add((0, g_lits))
                else:
                    if _lits_consistent(g_lits, lit):
                        new_cl.add((0, _add_lit_bounded(g_lits, lit)))
                    assert neg_lit is not None
                    if _lits_consistent(g_lits, neg_lit):
                        # Skipped wait preserves pending arrival! (PTX-06)
                        new_cl.add((cnt, _add_lit_bounded(g_lits, neg_lit)))
            cl = frozenset(new_cl) if new_cl else cl

        elif fam in ("st_shared", "cp_async"):
            tgts = _parse_bracket_operand(ops[0], env, known_shared) if ops else frozenset({("<unknown_shared>", None, False, None)})
            w = _access_width_bytes(op)
            added = set(ds)
            l_set = frozenset({cta_lit}) if cta_lit is not None else frozenset()
            for sym, off, _, _ in tgts:
                added.add((sym, off, w, l_set, idx))
            ds = frozenset(added)

        elif fam == "fence_proxy_async":
            # ONLY shared-space `fence.proxy.async` (NOT `.global`!) clears shared proxy obligations! (PTX-08)
            is_global_only = ".global" in op and ".shared" not in op
            if not is_global_only:
                if lit is None:
                    ds = frozenset()
                    sb = frozenset()
                elif neg_cta_lit is not None:
                    # CTA-uniform predicated fence keeps uncleared dirty entries on `!pred` CTA path (PTX-06)
                    kept_ds = set()
                    for sym, off, w, g_lits, d_i in ds:
                        if _lits_consistent(g_lits, neg_cta_lit):
                            kept_ds.add((sym, off, w, _add_lit_bounded(g_lits, neg_cta_lit), d_i))
                    ds = frozenset(kept_ds)
                    kept_sb = set()
                    for sym, off, sz, g_lits, b_i in sb:
                        if _lits_consistent(g_lits, neg_cta_lit):
                            kept_sb.add((sym, off, sz, _add_lit_bounded(g_lits, neg_cta_lit), b_i))
                    sb = frozenset(kept_sb)

        elif fam in ("wgmma_mma", "tcgen_mma", "tma_store"):
            # Check dirty_smem overlap for PTX-FENCE-PROXY (PTX-08, #73 #13!)
            if report and ds:
                if fam == "tma_store" and len(ops) >= 2:
                    c_tgts = _parse_bracket_operand(ops[1], env, known_shared)
                    c_w = _decode_ptx_int_literal(ops[2]) if len(ops) >= 3 else 128
                    c_w = c_w or 128
                else:
                    # wgmma / tcgen05 descriptor regs: use tracked ptr_targets if known, else unknown shared
                    c_set: set[tuple[str, int | None, bool, int | None]] = set()
                    for o in ops[1:]:
                        for r in _extract_reg_tokens(o, known_shared):
                            c_set.update(env.get(r, {}).get("ptr_targets", set()))
                    c_tgts = frozenset(c_set) if c_set else frozenset({("<unknown_shared>", None, False, None)})
                    c_w = 128
                for d_sym, d_off, d_w, d_lits, d_idx in ds:
                    if not _cta_lit_ok(d_lits):
                        continue
                    if _target_sets_overlap(frozenset({(d_sym, d_off, False, None)}), d_w, c_tgts, c_w):
                        _add_finding(
                            "PTX-FENCE-PROXY", "sync_proxy_fence", "high", ln,
                            f"Async engine op '{ins['opcode']}' consumes generic shared write from line {insns[d_idx]['line']} without shared-space `fence.proxy.async`.",
                            instr_idx=idx, detail_key=f"proxy:{d_idx}", reference="FA4 #3260",
                        )
                        break

            if fam == "wgmma_mma":
                # Track accumulator tuple (ops[0]) AND any register-sourced matrix-A tuple (ops[1] if `{...}`) (PTX-10!)
                live_regs: set[str] = set(_extract_reg_tokens(ops[0], known_shared)) if ops else set()
                if len(ops) >= 2 and "{" in ops[1]:
                    live_regs.update(_extract_reg_tokens(ops[1], known_shared))
                l_set = frozenset({lit}) if lit is not None else frozenset()
                wu = wu | {(idx, frozenset(live_regs), l_set)}

        elif fam == "wgmma_commit":
            promoted = {(min(8, age + 1), w_i, w_r, w_l) for age, w_i, w_r, w_l in wc}
            for w_i, w_r, w_l in wu:
                promoted.add((0, w_i, w_r, w_l))
            if lit is None:
                wu = frozenset()
                wc = frozenset(promoted)
            else:
                wc = wc | frozenset(promoted)

        elif fam == "wgmma_wait":
            n_keep = _decode_ptx_int_literal(ops[0]) if ops else 0
            n_keep = max(0, n_keep) if n_keep is not None else 0
            if lit is None:
                wc = frozenset((age, w_i, w_r, w_l) for age, w_i, w_r, w_l in wc if age < n_keep)
            else:
                assert neg_lit is not None
                kept_wc = set()
                for age, w_i, w_r, w_l in wc:
                    if age < n_keep and _lits_consistent(w_l, lit):
                        kept_wc.add((age, w_i, w_r, _add_lit_bounded(w_l, lit)))
                    if _lits_consistent(w_l, neg_lit):
                        kept_wc.add((age, w_i, w_r, _add_lit_bounded(w_l, neg_lit)))
                wc = frozenset(kept_wc)

        elif fam == "tcgen_ld":
            l_regs = frozenset(_extract_reg_tokens(ops[0], known_shared)) if ops else frozenset()
            l_set = frozenset({lit}) if lit is not None else frozenset()
            tld = tld | {(idx, l_regs, l_set)}

        elif fam == "tcgen_st":
            s_regs = frozenset(_extract_reg_tokens(ops[1], known_shared)) if len(ops) >= 2 else frozenset()
            l_set = frozenset({lit}) if lit is not None else frozenset()
            tst = tst | {(idx, s_regs, l_set)}

        elif fam == "tcgen_wait_ld":
            if lit is None:
                tld = frozenset()
            else:
                assert neg_lit is not None
                tld = frozenset(
                    (t_i, t_r, _add_lit_bounded(t_l, neg_lit))
                    for t_i, t_r, t_l in tld
                    if _lits_consistent(t_l, neg_lit)
                )

        elif fam == "tcgen_wait_st":
            if lit is None:
                tst = frozenset()
            else:
                assert neg_lit is not None
                tst = frozenset(
                    (t_i, t_r, _add_lit_bounded(t_l, neg_lit))
                    for t_i, t_r, t_l in tst
                    if _lits_consistent(t_l, neg_lit)
                )

        elif fam == "st_bulk":
            tgts = _parse_bracket_operand(ops[0], env, known_shared) if ops else frozenset({("<unknown_shared>", None, False, None)})
            sz = _decode_ptx_int_literal(ops[1]) if len(ops) >= 2 else 128
            sz = sz if (sz is not None and sz > 0) else 128
            added_sb = set(sb)
            l_set = frozenset({cta_lit}) if cta_lit is not None else frozenset()
            for sym, off, _, _ in tgts:
                added_sb.add((sym, off, sz, l_set, idx))
            sb = frozenset(added_sb)

        elif fam == "bar_sync":
            # Full-CTA barrier:
            # 1) Publishes initialized mbarriers to all CTA threads (PTX-05).
            # 2) Propagates generic shared writes across threads -> clears per-thread `d_lits` on `dirty_smem`
            #    so opposite-predicate async consumers STILL require `fence.proxy.async`! (PTX-08!)
            # 3) Clears `st.bulk` hazards ONLY on full-CTA barrier (`membar.cta` NEVER clears cross-thread `st.bulk`! PTX-12!)
            if _is_full_cta_bar_sync(ins):
                sb = frozenset()
                for mk in list(ml.keys()):
                    ml[mk] = _publish_mbar_set(ml[mk])
                if ds:
                    ds = frozenset((sym, off, w, frozenset(), d_i) for sym, off, w, _gl, d_i in ds)
            elif neg_cta_lit is not None:
                sb = frozenset(
                    (sym, off, sz, _add_lit_bounded(g_lits, neg_cta_lit), b_i)
                    for sym, off, sz, g_lits, b_i in sb
                    if _lits_consistent(g_lits, neg_cta_lit)
                )

        return {
            "cluster": cl,
            "dirty_smem": ds,
            "tcgen_ld": tld,
            "tcgen_st": tst,
            "wgmma_uncomm": wu,
            "wgmma_comm": wc,
            "stbulk": sb,
            "mbar_life": ml,
        }

    def _refine_sync_state_by_edge(
        st: dict[str, Any],
        edge_lit: tuple[str, int | None, bool],
        *,
        is_cta_uniform: bool = False,
    ) -> dict[str, Any]:
        """Refine outgoing sync state by conditional CFG branch literal before joining (PTX-06, #73 #13!)."""
        cl_r = frozenset(
            (cnt, _add_lit_bounded(gl, edge_lit))
            for cnt, gl in st["cluster"]
            if _lits_consistent(gl, edge_lit)
        )
        # Only CTA-uniform branch edges filter CTA-wide `dirty_smem` / `stbulk`! (#73 #13)
        if is_cta_uniform:
            ds_r = frozenset(
                (sym, off, w, _add_lit_bounded(gl, edge_lit), d_i)
                for sym, off, w, gl, d_i in st["dirty_smem"]
                if _lits_consistent(gl, edge_lit)
            )
            sb_r = frozenset(
                (sym, off, sz, _add_lit_bounded(gl, edge_lit), b_i)
                for sym, off, sz, gl, b_i in st["stbulk"]
                if _lits_consistent(gl, edge_lit)
            )
        else:
            ds_r = st["dirty_smem"]
            sb_r = st["stbulk"]
        tld_r = frozenset(
            (ti, tr, _add_lit_bounded(gl, edge_lit))
            for ti, tr, gl in st["tcgen_ld"]
            if _lits_consistent(gl, edge_lit)
        )
        tst_r = frozenset(
            (ti, tr, _add_lit_bounded(gl, edge_lit))
            for ti, tr, gl in st["tcgen_st"]
            if _lits_consistent(gl, edge_lit)
        )
        wu_r = frozenset(
            (wi, wr, _add_lit_bounded(gl, edge_lit))
            for wi, wr, gl in st["wgmma_uncomm"]
            if _lits_consistent(gl, edge_lit)
        )
        wc_r = frozenset(
            (age, wi, wr, _add_lit_bounded(gl, edge_lit))
            for age, wi, wr, gl in st["wgmma_comm"]
            if _lits_consistent(gl, edge_lit)
        )
        return {
            "cluster": cl_r,
            "dirty_smem": ds_r,
            "tcgen_ld": tld_r,
            "tcgen_st": tst_r,
            "wgmma_uncomm": wu_r,
            "wgmma_comm": wc_r,
            "stbulk": sb_r,
            "mbar_life": st["mbar_life"],
        }

    # Run worklist to fixpoint with edge-predicate refinement (PTX-06, PTX-07, #73 #13!)
    edge_conds = cfg.get("edge_conds", {})
    sync_in: dict[int, dict[str, Any]] = {0: _empty_sync_state()}
    wq = deque([0])
    in_wq = {0}
    sync_steps = 0
    max_sync_steps = max(4096, 64 * max(1, len(blocks)))
    while wq and sync_steps < max_sync_steps:
        sync_steps += 1
        bid = wq.popleft()
        in_wq.discard(bid)
        if bid == exit_id or bid not in reachable:
            continue
        cur_st = sync_in[bid]
        for ins in blocks[bid]["insns"]:
            cur_st = _step_sync_ins(ins, cur_st, report=False)
        for nb in succs[bid]:
            if nb == exit_id or nb not in reachable:
                continue
            out_st = cur_st
            ec = edge_conds.get((bid, nb))
            if ec is not None:
                e_pred, e_truth, e_tidx = ec
                e_rv = ins_env_in.get(e_tidx, {}).get(e_pred, {})
                e_def = e_rv.get("def_id")
                if e_def is not None:
                    out_st = _refine_sync_state_by_edge(
                        cur_st,
                        (e_pred, e_def, bool(e_truth)),
                        is_cta_uniform=(e_rv.get("tid_kind") == "cta_uniform"),
                    )
            if nb not in sync_in:
                sync_in[nb] = out_st
                if nb not in in_wq:
                    wq.append(nb)
                    in_wq.add(nb)
            else:
                merged = _join_sync_state(sync_in[nb], out_st)
                if merged != sync_in[nb]:
                    sync_in[nb] = merged
                    if nb not in in_wq:
                        wq.append(nb)
                        in_wq.add(nb)

    if wq:
        analysis_complete = False
        budget_exhausted = True
        _add_finding(
            "PTX-ANALYSIS-INCOMPLETE", "budget_exhausted", "medium", kernel["line"],
            "Synchronization dataflow worklist did not converge within step budget; kernel cannot be certified clean.",
            instr_idx=-1, detail_key="sync_worklist",
        )
    else:
        # Single clean reporting pass over converged fixpoint states
        for bid in sorted(b for b in reachable if b != exit_id):
            cur_st = sync_in[bid]
            for ins in blocks[bid]["insns"]:
                cur_st = _step_sync_ins(ins, cur_st, report=True)

    # -----------------------------------------------------------------------
    # 3. PTX-BAR-DIVERGENT (PTX-11, #73 #14: polarity, exact .reqntid vs .maxntid,
    #    runtime count inconclusive, and ABBA ordered barrier sequence check)
    # -----------------------------------------------------------------------
    # BFS block order (for dynamic barrier ordering along warp-specialized arms)
    bb_bfs_rank: dict[int, int] = {0: 0}
    _bq_ord = deque([0])
    while _bq_ord:
        _cb = _bq_ord.popleft()
        for _nb in succs.get(_cb, []):
            if _nb != exit_id and _nb in reachable and _nb not in bb_bfs_rank:
                bb_bfs_rank[_nb] = len(bb_bfs_rank)
                _bq_ord.append(_nb)

    bar_sync_sites: list[dict[str, Any]] = []
    for ins in reach_insns:
        fam = ins["family"]
        if fam not in ("bar_sync", "bar_arrive", "mbar_try_wait", "mbar_test_wait"):
            continue
        if fam in ("mbar_try_wait", "mbar_test_wait") and ins["idx"] not in wait_spin_waits:
            # Non-spinning try_wait/test_wait is nonblocking (never flag nonblocking probes!)
            continue
        eff_g = eff_guards_by_idx[ins["idx"]]
        if _is_statically_dead_guard(eff_g):
            continue
        is_rest, r_kind, prim_g = _guard_is_divergent_for_cta_bar(eff_g)
        bar_id = "0"
        if fam in ("bar_sync", "bar_arrive") and ins["operands"]:
            raw_bid = ins["operands"][0].strip()
            cid = _decode_ptx_int_literal(raw_bid)
            if cid is None:
                cid = ins_env_in.get(ins["idx"], {}).get(raw_bid, {}).get("const_int")
            bar_id = str(cid) if cid is not None else raw_bid
        exp_count = _bar_explicit_count(ins)

        bar_sync_sites.append({
            "ins": ins,
            "fam": fam,
            "bar_id": bar_id,
            "exp_count": exp_count,
            "has_explicit_count_op": bool(fam in ("bar_sync", "bar_arrive") and len(ins["operands"]) >= 2),
            "is_rest": is_rest,
            "r_kind": r_kind,
            "prim_g": prim_g,
            "eff_g": eff_g,
        })

    for site in bar_sync_sites:
        ins = site["ins"]
        fam = site["fam"]
        idx = ins["idx"]
        ln = ins["line"]
        # Check explicit participant count against exact `.reqntid` vs upper-bound `.maxntid` and runtime counts! (#73 #14)
        if site["has_explicit_count_op"]:
            if site["exp_count"] is None:
                analysis_complete = False
                _add_finding(
                    "PTX-BAR-UNPROVED", "sync_divergence", "medium", ln,
                    f"'{ins['opcode']}' uses a runtime participant count that cannot be statically proved <= CTA launch size.",
                    instr_idx=idx, detail_key="runtime_count", reference="arXiv:2612.05654 §4.1(1)",
                )
            else:
                ec = int(site["exp_count"])
                if maxntid is not None and maxntid < ec:
                    _add_finding(
                        "PTX-BAR-DIVERGENT", "sync_divergence", "high", ln,
                        f"'{ins['opcode']}' requires {ec} participants, exceeding CTA launch bound maxntid={maxntid}.",
                        instr_idx=idx, detail_key="exceeds_maxntid", reference="PTX-11 / arXiv:2612.05654 §4.1(1)",
                    )
                elif reqntid is not None and reqntid < ec:
                    _add_finding(
                        "PTX-BAR-DIVERGENT", "sync_divergence", "high", ln,
                        f"'{ins['opcode']}' requires {ec} participants, exceeding exact launch reqntid={reqntid}.",
                        instr_idx=idx, detail_key="exceeds_reqntid", reference="PTX-11 / arXiv:2612.05654 §4.1(1)",
                    )
                elif reqntid is None and ec > 1:
                    _add_finding(
                        "PTX-BAR-DIVERGENT", "sync_divergence", "high", ln,
                        f"'{ins['opcode']}' requires {ec} participants, but kernel lacks exact `.reqntid >= {ec}` (`.maxntid` is only an upper bound; a smaller launch will deadlock).",
                        instr_idx=idx, detail_key="no_reqntid_for_count", reference="arXiv:2612.05654 §4.1(1)",
                    )
        if not site["is_rest"]:
            continue
        r_kind = site["r_kind"]
        if r_kind in ("thread_divergent", "cta_leader_only", "cta_leader_excluded", "warp_elect"):
            _add_finding(
                "PTX-BAR-DIVERGENT", "sync_divergence", "high", ln,
                f"Blocking barrier '{ins['opcode']}' executes under non-uniform guard ({r_kind}); causes warp/CTA deadlock.",
                instr_idx=idx, detail_key=r_kind, reference="arXiv:2612.05654 §4.1(1)",
            )
            continue

        # Warp-subset guard on bar.sync / barrier.sync:
        if fam in ("bar_sync", "bar_arrive"):
            part_bound = _guard_participant_bound(site["eff_g"], launch_dims)
            if site["exp_count"] is not None:
                if part_bound is not None and part_bound < site["exp_count"]:
                    _add_finding(
                        "PTX-BAR-DIVERGENT", "sync_divergence", "high", ln,
                        f"'{ins['opcode']}' requires {site['exp_count']} participants, but active guard allows at most {part_bound} threads.",
                        instr_idx=idx, detail_key="short_count", reference="PTX-11 / arXiv:2612.05654 §4.1(1)",
                    )
            elif not site["has_explicit_count_op"]:
                # Full-CTA bar.sync under warp-subset guard requires IDENTICAL ORDERED barrier ID sequences on both arms! (#73 #14)
                pg = site["prim_g"]
                same_arm_sites: list[dict[str, Any]] = []
                comp_arm_sites: list[dict[str, Any]] = []
                if pg is not None and pg["def_id"] is not None:
                    for other in bar_sync_sites:
                        if other["fam"] != fam or other["has_explicit_count_op"]:
                            continue
                        og = other["prim_g"]
                        if og is not None and og["pred"] == pg["pred"] and og["def_id"] == pg["def_id"]:
                            if og["truth"] == pg["truth"]:
                                same_arm_sites.append(other)
                            else:
                                comp_arm_sites.append(other)
                same_seq = [
                    s["bar_id"]
                    for s in sorted(same_arm_sites, key=lambda x: (bb_bfs_rank.get(ins_to_bb[x["ins"]["idx"]], 10**9), x["ins"]["idx"]))
                ]
                comp_seq = [
                    s["bar_id"]
                    for s in sorted(comp_arm_sites, key=lambda x: (bb_bfs_rank.get(ins_to_bb[x["ins"]["idx"]], 10**9), x["ins"]["idx"]))
                ]
                if not comp_seq or len(same_seq) != len(comp_seq):
                    _add_finding(
                        "PTX-BAR-DIVERGENT", "sync_divergence", "high", ln,
                        f"Unbalanced warp-specialized '{ins['opcode']} {site['bar_id']}' ({len(same_seq)} barrier site(s) on this arm vs {len(comp_seq)} on complement).",
                        instr_idx=idx, detail_key="unbalanced_warp_spec", reference="arXiv:2612.05654 §4.2",
                    )
                elif same_seq != comp_seq:
                    _add_finding(
                        "PTX-BAR-DIVERGENT", "sync_divergence", "high", ln,
                        f"Warp-specialized branches execute CTA barriers in conflicting order ({same_seq} vs {comp_seq}); causes ABBA deadlock.",
                        instr_idx=idx, detail_key="barrier_order_mismatch", reference="arXiv:2612.05654 §4.2",
                    )

    # -----------------------------------------------------------------------
    # 4. PTX-SMEM-RACE (PTX-13: RAW, WAR, WAW, Cross-Branch, Loop-Carried,
    #    Disjoint Ranges, Strict Injectivity & Exact Val-Sig Fig. 15 Exemptions)
    # -----------------------------------------------------------------------
    exempted_patterns: list[dict[str, Any]] = []
    seen_exempts: set[tuple[str, int]] = set()

    def _record_exempt(pattern: str, ins: dict[str, Any], detail: str) -> None:
        ek = (pattern, ins["idx"])
        if ek not in seen_exempts:
            seen_exempts.add(ek)
            exempted_patterns.append({"pattern": pattern, "line": ins["line"], "detail": detail})

    def _extract_smem_access(ins: dict[str, Any]) -> dict[str, Any] | None:
        fam = ins["family"]
        op = ins["opcode"].lower()
        ops = ins["operands"]
        env = ins_env_in.get(ins["idx"], {})
        is_write = False
        is_atomic = False
        is_comm_atomic = False
        addr_op: str | None = None
        val_sig: tuple[Any, ...] | None = None

        if fam == "ld_shared" and len(ops) >= 2:
            addr_op = ops[1]
        elif fam == "st_shared" and len(ops) >= 2:
            is_write = True
            addr_op = ops[0]
            vv = _eval_operand_val(ops[1], env, known_shared)
            val_sig = vv.get("val_sig")
        elif fam == "atomic" and ".shared" in op:
            is_write = True
            is_atomic = True
            is_comm_atomic = any(c in op for c in _COMMUTATIVE_ATOMIC_OPS)
            for o in ops:
                if "[" in o:
                    addr_op = o
                    break
        else:
            return None

        if not addr_op:
            return None
        tgts = _parse_bracket_operand(addr_op, env, known_shared, maxntid=maxntid, launch_dims=launch_dims)
        if not tgts:
            tgts = frozenset({("<unknown_shared>", None, False, None)})
        all_priv = all(priv for _, _, priv, _ in tgts)
        eff_g = eff_guards_by_idx[ins["idx"]]
        if _is_statically_dead_guard(eff_g):
            return None
        uniq_st, det_sig = _classify_cta_unique_guard(eff_g, maxntid, launch_dims)
        single_thr = uniq_st in ("proven", "1d_assumed")
        if maxntid is not None and maxntid == 1:
            single_thr = True
            issuer_sig: tuple[Any, ...] | None = ("singleton_cta",)
        elif det_sig is not None:
            issuer_sig = det_sig
        elif single_thr:
            el_gs = tuple(
                (g["pred"], g["def_id"])
                for g in eff_g
                if g["pred_info"][0] == "warp_elect" and bool(g["truth"]) and g["def_id"] is not None
            )
            issuer_sig = ("warp_elect", el_gs) if el_gs else None
        else:
            issuer_sig = None
        # Include ALL thread-varying branch arms (not only warp_subset!) so concurrent thread-divergent arms are checked! (#73 #12)
        warp_arms = frozenset(
            (g["branch_bb"], g["truth"])
            for g in eff_g
            if g["branch_bb"] is not None and g["pred_info"][0] not in ("cta_uniform", "const_bool")
        )
        return {
            "ins": ins,
            "idx": ins["idx"],
            "line": ins["line"],
            "is_write": is_write,
            "is_atomic": is_atomic,
            "is_comm_atomic": is_comm_atomic,
            "atomic_op": op.split(".")[2] if (is_atomic and len(op.split(".")) > 2) else "",
            "tgts": tgts,
            "width": _access_width_bytes(op),
            "is_lane_private": all_priv,
            "single_thread": single_thr,
            "issuer_sig": issuer_sig,
            "val_sig": val_sig,
            "eff_g": eff_g,
            "warp_arms": warp_arms,
        }

    def _pair_is_smem_race(a1: dict[str, Any], a2: dict[str, Any]) -> str | None:
        """Return race direction ('RAW'|'WAR'|'WAW') if accesses `a1` and `a2` conflict, else None."""
        if not a1["is_write"] and not a2["is_write"]:
            return None
        if not _target_sets_overlap(a1["tgts"], a1["width"], a2["tgts"], a2["width"]):
            return None
        if a1["is_comm_atomic"] and a2["is_comm_atomic"] and a1["atomic_op"] == a2["atomic_op"]:
            return None
        if a1["is_lane_private"] and a2["is_lane_private"]:
            # Safe ONLY when every shared object accessed by both uses the EXACT SAME constant displacement
            # AND exact same affine lane stride >= max(w1, w2)! Flags `s+4*tid` vs `s+8*tid`! (PTX-13, #73 #12)
            w_req = max(int(a1["width"]), int(a2["width"]))
            all_same_slot = True
            for s1, o1, p1, st1 in a1["tgts"]:
                for s2, o2, p2, st2 in a2["tgts"]:
                    if s1 == s2 or s1.startswith("<") or s2.startswith("<"):
                        if not (
                            p1 and p2
                            and o1 is not None and o2 is not None and o1 == o2
                            and st1 is not None and st2 is not None and st1 == st2 and abs(st1) >= w_req
                        ):
                            all_same_slot = False
                            break
                if not all_same_slot:
                    break
            if all_same_slot:
                return None
        # Exempt single-thread pairs ONLY when both accesses are proven to run on the EXACT SAME issuer thread! (#83 #3)
        if a1["single_thread"] and a2["single_thread"] and a1["issuer_sig"] is not None and a1["issuer_sig"] == a2["issuer_sig"]:
            return None
        if a1["is_write"] and a2["is_write"]:
            # Fig. 15(1): exempt ONLY when BOTH write the provably identical constant/uniform value! (PTX-13)
            if a1["val_sig"] is not None and a1["val_sig"] == a2["val_sig"]:
                return None
            return "WAW"
        if a1["is_write"] and not a2["is_write"]:
            return "RAW"
        return "WAR"

    def _is_cta_smem_barrier(ins: dict[str, Any]) -> bool:
        fam = ins["family"]
        eff_b = eff_guards_by_idx.get(ins["idx"], [])
        if _is_statically_dead_guard(eff_b):
            return False
        if fam in ("cluster_wait",):
            return ins["pred"] is None
        if fam == "bar_sync":
            return _is_full_cta_bar_sync(ins)
        if fam == "bar_warp_sync":
            # In a single-warp CTA (`<= 32` threads), an unconditional full-mask `bar.warp.sync 0xffffffff`
            # synchronizes ordinary shared memory across all CTA lanes (proxy fence for async engines stays separate!). (#83 P1)
            cta_ub = maxntid if maxntid is not None else reqntid
            if cta_ub is not None and cta_ub <= 32 and ins["pred"] is None:
                if not any(g["pred_info"][0] not in ("cta_uniform", "const_bool") for g in eff_b):
                    env_b = ins_env_in.get(ins["idx"], {})
                    mask = _decode_ptx_int_literal(ins["operands"][0]) if ins["operands"] else None
                    if mask is None and ins["operands"]:
                        mask = env_b.get(ins["operands"][0].strip(), {}).get("const_int")
                    if mask is not None and (mask & 0xFFFFFFFF) == 0xFFFFFFFF:
                        return True
        if fam in ("mbar_try_wait", "mbar_test_wait") and ins["idx"] in wait_spin_waits:
            return ins["pred"] is None
        return False

    # Sequential + loop-carried shared memory history worklist (tracks BOTH reads and writes!)
    smem_acc_by_idx: dict[int, dict[str, Any]] = {}
    for ins in reach_insns:
        acc = _extract_smem_access(ins)
        if acc is not None:
            smem_acc_by_idx[ins["idx"]] = acc

    # Compact immutable history tuple: (ins_idx,) since all metadata is in smem_acc_by_idx[ins_idx]!
    smem_in: dict[int, frozenset[int]] = {0: frozenset()}
    sq = deque([0])
    in_sq = {0}
    smem_steps = 0
    max_smem_steps = max(4096, 64 * max(1, len(blocks)))
    while sq and smem_steps < max_smem_steps:
        smem_steps += 1
        bid = sq.popleft()
        in_sq.discard(bid)
        if bid == exit_id or bid not in reachable:
            continue
        cur_h = set(smem_in[bid])
        for ins in blocks[bid]["insns"]:
            if _is_cta_smem_barrier(ins):
                cur_h.clear()
            elif ins["idx"] in smem_acc_by_idx:
                cur_h.add(ins["idx"])
        cur_hf = frozenset(cur_h)
        for nb in succs[bid]:
            if nb == exit_id or nb not in reachable:
                continue
            if nb not in smem_in:
                smem_in[nb] = cur_hf
                if nb not in in_sq:
                    sq.append(nb)
                    in_sq.add(nb)
            else:
                merged = smem_in[nb] | cur_hf
                if merged != smem_in[nb]:
                    smem_in[nb] = merged
                    if nb not in in_sq:
                        sq.append(nb)
                        in_sq.add(nb)

    if sq:
        analysis_complete = False
        budget_exhausted = True
        _add_finding(
            "PTX-ANALYSIS-INCOMPLETE", "budget_exhausted", "medium", kernel["line"],
            "Shared-memory race worklist did not converge within step budget.",
            instr_idx=-1, detail_key="smem_worklist",
        )
    else:
        for bid in sorted(b for b in reachable if b != exit_id):
            cur_h = set(smem_in[bid])
            for ins in blocks[bid]["insns"]:
                if _is_cta_smem_barrier(ins):
                    cur_h.clear()
                    continue
                acc = smem_acc_by_idx.get(ins["idx"])
                if acc is None:
                    continue
                # Single-instruction multi-thread WAW (e.g. `st.volatile.shared.u32 [s], %tid_val`)
                if acc["is_write"] and not acc["is_lane_private"] and not acc["single_thread"]:
                    if acc["is_comm_atomic"]:
                        _record_exempt("commutative_atomic_reduction", ins, f"Commutative atomic '{ins['opcode']}' on shared memory.")
                    elif acc["val_sig"] is not None:
                        _record_exempt("same_value_store", ins, f"Uniform/constant value store '{ins['opcode']}' on shared memory.")
                    else:
                        _add_finding(
                            "PTX-SMEM-RACE", "data_race", "high", ins["line"],
                            f"Multi-thread WAW data race: '{ins['opcode']}' writes thread-varying values to shared memory without lane-private indexing.",
                            instr_idx=ins["idx"], detail_key="self_waw", reference="TileOPs #1584/#1727",
                        )

                # Sequential / loop-carried RAW, WAR, WAW against incoming history
                for prev_idx in sorted(cur_h):
                    if prev_idx == ins["idx"]:
                        continue
                    prev_acc = smem_acc_by_idx[prev_idx]
                    rdir = _pair_is_smem_race(prev_acc, acc)
                    if rdir is not None:
                        _add_finding(
                            "PTX-SMEM-RACE", "data_race", "high", ins["line"],
                            f"Unordered {rdir} shared-memory data race between line {prev_acc['line']} ('{prev_acc['ins']['opcode']}') and line {ins['line']} ('{ins['opcode']}') with no CTA barrier.",
                            instr_idx=ins["idx"], detail_key=f"{rdir}:{prev_idx}", reference="TileOPs #1584/#1727",
                        )
                        break
                cur_h.add(ins["idx"])

    # Cross-branch concurrent warp-specialization RAW/WAR/WAW within the same CTA phase (PTX-13!)
    # Assign CTA phase IDs along CFG (incrementing on CTA barrier)
    phase_of_bb: dict[int, int] = {0: 0}
    pq = deque([0])
    while pq:
        bid = pq.popleft()
        if bid == exit_id or bid not in reachable:
            continue
        p_cur = phase_of_bb[bid]
        for ins in blocks[bid]["insns"]:
            if _is_cta_smem_barrier(ins):
                p_cur += 1
        for nb in succs[bid]:
            if nb == exit_id or nb not in reachable:
                continue
            if nb not in phase_of_bb:
                phase_of_bb[nb] = p_cur
                pq.append(nb)

    accs_by_phase: dict[int, list[dict[str, Any]]] = {}
    for bid in sorted(b for b in reachable if b != exit_id):
        p_cur = phase_of_bb.get(bid, 0)
        for ins in blocks[bid]["insns"]:
            if _is_cta_smem_barrier(ins):
                p_cur += 1
            elif ins["idx"] in smem_acc_by_idx:
                accs_by_phase.setdefault(p_cur, []).append(smem_acc_by_idx[ins["idx"]])

    for phase_id, p_accs in accs_by_phase.items():
        for i_a in range(len(p_accs)):
            a1 = p_accs[i_a]
            if not a1["warp_arms"]:
                continue
            for i_b in range(i_a + 1, len(p_accs)):
                a2 = p_accs[i_b]
                if not a2["warp_arms"]:
                    continue
                # Opposite arms of the same warp-splitting branch execute CONCURRENTLY across warps!
                concurrent_warps = any(
                    b1 == b2 and t1 != t2
                    for (b1, t1) in a1["warp_arms"]
                    for (b2, t2) in a2["warp_arms"]
                )
                if not concurrent_warps:
                    continue
                rdir = _pair_is_smem_race(a1, a2)
                if rdir is not None:
                    _add_finding(
                        "PTX-SMEM-RACE", "data_race", "high", a2["line"],
                        f"Cross-warp concurrent {rdir} shared-memory race across warp-specialized branches (line {a1['line']} vs line {a2['line']}) in CTA phase {phase_id}.",
                        instr_idx=a2["idx"], detail_key=f"xbranch_{rdir}:{a1['idx']}", reference="PTX-13 / TileOPs #1584",
                    )

    # -----------------------------------------------------------------------
    # 5. PTX-WARP-ELECT-SYNC (PTX-14: CFG path-obligation check across latch & next election)
    # -----------------------------------------------------------------------
    for lp in loops:
        if lp.get("is_wait_spin"):
            continue
        lp_bset = set(lp["blocks"])
        lp_insns = [ins for bid in lp["blocks"] for ins in blocks[bid]["insns"]]
        elect_defs: set[tuple[str, int]] = set()
        elect_sites: set[tuple[int, int]] = set()  # (bb, pos)
        for bid in lp["blocks"]:
            for pos, ins in enumerate(blocks[bid]["insns"]):
                if ins["family"] == "elect":
                    elect_sites.add((bid, pos))
                    for d in _extract_dst_regs(ins, known_shared):
                        elect_defs.add((d, ins["idx"]))
        if not elect_defs:
            continue

        # Find blocking wait-spin `mbarrier.try_wait`/`test_wait` AND elected TMA/expect_tx
        # (including branch-around `@!%e bra SK; ISSUE; SK:` via `eff_guards_by_idx`! PTX-14)
        wait_bbs: list[tuple[int, int, int]] = []  # (bid, pos_in_bb, ins_idx)
        tma_sites: list[dict[str, Any]] = []
        for bid in lp["blocks"]:
            for pos, ins in enumerate(blocks[bid]["insns"]):
                if ins["family"] in ("mbar_try_wait", "mbar_test_wait"):
                    wait_bbs.append((bid, pos, ins["idx"]))
                if ins["family"] in ("tma_load", "mbar_expect_tx"):
                    is_elected = any(
                        g["pred_info"][0] == "warp_elect" and g["truth"]
                        for g in eff_guards_by_idx.get(ins["idx"], [])
                    )
                    if not is_elected and ins["pred"] and not ins["pred_neg"]:
                        p_def = ins_env_in.get(ins["idx"], {}).get(ins["pred"], {}).get("def_id")
                        is_elected = (ins["pred"], p_def) in elect_defs
                    if is_elected:
                        tma_sites.append({"bid": bid, "pos": pos, "ins": ins})

        if not wait_bbs or not tma_sites:
            continue

        def _is_full_warp_barrier(ins: dict[str, Any]) -> bool:
            if ins["pred"] is not None:
                return False
            # Must not be dominated by an intra-warp / single-thread branch guard!
            for g in eff_guards_by_idx.get(ins["idx"], []):
                if g["pred_info"][0] in ("warp_elect", "thread_divergent", "cta_leader"):
                    return False
            if ins["family"] == "bar_sync":
                return _is_full_cta_bar_sync(ins)
            if ins["family"] == "bar_warp_sync":
                if not ins["operands"]:
                    return True
                op0 = ins["operands"][0].strip()
                mask = _decode_ptx_int_literal(op0)
                if mask is None:
                    mask = ins_env_in.get(ins["idx"], {}).get(op0, {}).get("const_int")
                # Must PROVE mask == 0xFFFFFFFF (never accept partial or unknown dynamic register masks! PTX-14)
                return mask is not None and (mask & 0xFFFFFFFF) == 0xFFFFFFFF
            return False

        # Exact 2-state CFG obligation check: starting right after every wait-spin exit inside `lp`,
        # does ANY barrier-free path reach the next `elect.sync` (including across loop latches)?
        # Passes BOTH sync-before-issue AND sync-after-issue-before-every-latch; catches missing,
        # bypassable, partial-mask, and branch-around-issue hazards! (PTX-14)
        lp_headers = set(lp.get("headers", [lp["header"]]))
        lp_latches = set(lp["latches"])
        bypassable = False
        for w_bid, w_pos, _ in wait_bbs:
            hit_sync_same_bb = False
            hit_elect_same_bb = False
            for p_i in range(w_pos + 1, len(blocks[w_bid]["insns"])):
                ii = blocks[w_bid]["insns"][p_i]
                if _is_full_warp_barrier(ii):
                    hit_sync_same_bb = True
                    break
                if (w_bid, p_i) in elect_sites:
                    hit_elect_same_bb = True
                    break
            if hit_elect_same_bb:
                bypassable = True
                break
            if hit_sync_same_bb:
                continue

            visited_st: set[tuple[int, bool]] = set()
            q_bfs: deque[tuple[int, bool]] = deque()
            for nb in succs[w_bid]:
                if nb in lp_bset and nb != w_bid:
                    crossed = w_bid in lp_latches and nb in lp_headers
                    q_bfs.append((nb, crossed))
            while q_bfs and not bypassable:
                cb, crossed = q_bfs.popleft()
                if (cb, crossed) in visited_st:
                    continue
                visited_st.add((cb, crossed))
                sync_in_cb = False
                for p_i, ii in enumerate(blocks[cb]["insns"]):
                    if _is_full_warp_barrier(ii):
                        sync_in_cb = True
                        break
                    if (cb, p_i) in elect_sites:
                        bypassable = True
                        break
                if bypassable or sync_in_cb:
                    continue
                for nb in succs[cb]:
                    if nb not in lp_bset:
                        continue
                    is_back = cb in lp_latches and nb in lp_headers
                    if is_back and crossed:
                        # Completed a full second iteration without encountering a full-warp barrier!
                        bypassable = True
                        break
                    nxt_st = (nb, crossed or is_back)
                    if nxt_st not in visited_st:
                        q_bfs.append(nxt_st)
            if bypassable:
                break

        if bypassable:
            t_ins = tma_sites[0]["ins"]
            _add_finding(
                "PTX-WARP-ELECT-SYNC", "sync_warp_elect", "high", t_ins["line"],
                f"Loop contains `elect.sync` -> mbarrier wait -> elected '{t_ins['opcode']}' with a CFG path reaching the next `elect.sync` without an unconditional full-warp `bar.warp.sync 0xffffffff`.",
                instr_idx=t_ins["idx"], detail_key=f"lp_{lp['header']}", reference="FA3 Bug 3 Fig. 21",
            )

    # Precompute acyclic CFG reachability (used by both Section 6 phase-ordered TX check & Section 7 HB graph)
    back_edges: set[tuple[int, int]] = set()
    for lp in loops:
        h_set = set(lp.get("headers", [lp["header"]]))
        for lt in lp["latches"]:
            for h in h_set:
                if h in succs.get(lt, []):
                    back_edges.add((lt, h))

    def _bb_reaches_acyclic(b_from: int, b_to: int) -> bool:
        if b_from == b_to:
            return True
        vis = {b_from}
        q_r = deque([b_from])
        while q_r:
            c = q_r.popleft()
            for nb in succs.get(c, []):
                if (c, nb) in back_edges or nb == exit_id or nb not in reachable:
                    continue
                if nb == b_to:
                    return True
                if nb not in vis:
                    vis.add(nb)
                    q_r.append(nb)
        return False

    non_spin_loop_sets = [set(lp["blocks"]) for lp in loops if not lp.get("is_wait_spin")]

    def _can_precede_or_concurrent(ins_a: dict[str, Any], ins_b: dict[str, Any]) -> bool:
        """True iff `ins_a` can execute before (or concurrently on a disjoint warp with) `ins_b`."""
        if _guards_disjoint(eff_guards_by_idx.get(ins_a["idx"], []), eff_guards_by_idx.get(ins_b["idx"], [])):
            return True
        ba = ins_to_bb[ins_a["idx"]]
        bb = ins_to_bb[ins_b["idx"]]
        if ba == bb:
            if ins_a["idx"] < ins_b["idx"]:
                return True
            return any(ba in lset for lset in non_spin_loop_sets)
        if _bb_reaches_acyclic(ba, bb):
            return True
        return any(ba in lset and bb in lset for lset in non_spin_loop_sets)

    # -----------------------------------------------------------------------
    # 6. PTX-DANGLING-TX (PTX-15, #73 #15, #83 #2 & P1: Phase-ordered Exact-Bytes
    #    with Issuer Multiplicity, Constant-Bool Path Binding & Blocking Wait Fed)
    # -----------------------------------------------------------------------
    mbar_expects: dict[tuple[str, int | None], list[tuple[dict[str, Any], int | None]]] = {}
    mbar_tma_loads: dict[tuple[str, int | None], list[tuple[dict[str, Any], int | None]]] = {}
    mbar_producers: dict[tuple[str, int | None], list[dict[str, Any]]] = {}
    mbar_blocking_waits: dict[tuple[str, int | None], list[dict[str, Any]]] = {}
    mbar_init_count: dict[tuple[str, int | None], int | None] = {}
    mbar_init_seen: set[tuple[str, int | None]] = set()

    for ins in reach_insns:
        fam = ins["family"]
        eff_g_i = eff_guards_by_idx.get(ins["idx"], [])
        if _is_statically_dead_guard(eff_g_i):
            continue
        env = ins_env_in.get(ins["idx"], {})
        mkeys = _mbar_keys_from_ins(ins, env, known_shared)
        if not mkeys:
            continue
        if fam == "mbar_init":
            icnt: int | None = None
            if len(ins["operands"]) >= 2:
                icnt = _decode_ptx_int_literal(ins["operands"][1])
                if icnt is None:
                    icnt = env.get(ins["operands"][1].strip(), {}).get("const_int")
            if icnt is not None and icnt <= 0:
                icnt = None
            for mk in mkeys:
                if mk not in mbar_init_seen:
                    mbar_init_seen.add(mk)
                    mbar_init_count[mk] = icnt
                elif mbar_init_count.get(mk) != icnt:
                    mbar_init_count[mk] = None
        elif fam == "mbar_expect_tx":
            tx_bytes: int | None = None
            if len(ins["operands"]) >= 3:
                tx_bytes = _decode_ptx_int_literal(ins["operands"][2])
                if tx_bytes is None:
                    tx_bytes = env.get(ins["operands"][2].strip(), {}).get("const_int")
            for mk in mkeys:
                mbar_expects.setdefault(mk, []).append((ins, tx_bytes))
                mbar_producers.setdefault(mk, []).append(ins)
        elif fam == "tma_load":
            op = ins["opcode"].lower()
            if "mbarrier" in op or len(ins["operands"]) >= 3:
                deliv_bytes: int | None = None
                if ".tensor." not in op and len(ins["operands"]) >= 4:
                    # 1D `cp.async.bulk [dst], [src], size, [mbar]`
                    deliv_bytes = _decode_ptx_int_literal(ins["operands"][2])
                    if deliv_bytes is None:
                        deliv_bytes = env.get(ins["operands"][2].strip(), {}).get("const_int")
                for mk in mkeys:
                    mbar_tma_loads.setdefault(mk, []).append((ins, deliv_bytes))
        elif fam in ("mbar_arrive", "cp_async_mbar_arrive", "tcgen_commit"):
            for mk in mkeys:
                mbar_producers.setdefault(mk, []).append(ins)
        elif fam in ("mbar_try_wait", "mbar_test_wait") and ins["idx"] in wait_spin_waits:
            # ONLY blocking spin-waits (`try_wait` OR `test_wait` spin loop); NEVER nonblocking single polls! (PTX-15/16)
            for mk in mkeys:
                mbar_blocking_waits.setdefault(mk, []).append(ins)

    def _cta_uniform_lits_for_ins(ii_idx: int) -> tuple[frozenset[tuple[str, int | None, bool]], dict[tuple[str, int | None], bool]]:
        out_u: set[tuple[str, int | None, bool]] = set()
        fixed_c: dict[tuple[str, int | None], bool] = {}
        for g in eff_guards_by_idx.get(ii_idx, []):
            pi = g["pred_info"] if g["pred_info"] else ("unknown",)
            if pi[0] == "const_bool":
                fixed_c[(g["pred"], g["def_id"])] = bool(pi[1])
                out_u.add((g["pred"], g["def_id"], bool(g["truth"])))
            elif pi[0] == "cta_uniform":
                out_u.add((g["pred"], g["def_id"], bool(g["truth"])))
        return frozenset(out_u), fixed_c

    def _find_tx_path_mismatch(
        exp_items: list[tuple[dict[str, Any], int | None]],
        tma_items: list[tuple[dict[str, Any], int | None]],
        *,
        wait_ins: dict[str, Any] | None = None,
        require_exact: bool = False,
    ) -> tuple[str, tuple[int, int] | None]:
        """Evaluate expected vs delivered TMA bytes across feasible CTA-uniform paths with issuer multiplicity (#73 #15, #83 #2 & P1).

        Returns `(status, (expected, delivered) or None)` where status in `{'ok', 'mismatch', 'unproved'}`.
        """
        w_lits, fixed_consts = _cta_uniform_lits_for_ins(wait_ins["idx"]) if wait_ins is not None else (frozenset(), {})
        fixed_all: dict[tuple[str, int | None], bool] = dict(fixed_consts)
        u_vars_set: set[tuple[str, int | None]] = {(p, d) for p, d, _ in w_lits}
        exp_meta: list[tuple[dict[str, Any], int | None, frozenset[tuple[str, int | None, bool]], int, int | None]] = []
        tma_meta: list[tuple[dict[str, Any], int | None, frozenset[tuple[str, int | None, bool]], int, int | None]] = []
        for ei, eb in exp_items:
            el, ef = _cta_uniform_lits_for_ins(ei["idx"])
            fixed_all.update(ef)
            for p, d, _ in el:
                u_vars_set.add((p, d))
            m_lo, m_hi = _guard_issuer_multiplicity(eff_guards_by_idx.get(ei["idx"], []), maxntid, reqntid, launch_dims)
            exp_meta.append((ei, eb, el, m_lo, m_hi))
        for ti, db in tma_items:
            tl, tf = _cta_uniform_lits_for_ins(ti["idx"])
            fixed_all.update(tf)
            for p, d, _ in tl:
                u_vars_set.add((p, d))
            m_lo, m_hi = _guard_issuer_multiplicity(eff_guards_by_idx.get(ti["idx"], []), maxntid, reqntid, launch_dims)
            tma_meta.append((ti, db, tl, m_lo, m_hi))

        # Bind known constant-Boolean predicates before enumerating remaining free CTA-uniform vars! (#83 P1)
        free_vars = sorted(
            (v for v in u_vars_set if v not in fixed_all),
            key=lambda x: (x[0], -1 if x[1] is None else x[1]),
        )
        if len(free_vars) > 8:
            return "unproved", None

        saw_unproved = False
        for mask in range(1 << len(free_vars)):
            assign = dict(fixed_all)
            for bi, fv in enumerate(free_vars):
                assign[fv] = bool((mask >> bi) & 1)
            if any(assign.get((p, d)) != t for p, d, t in w_lits):
                continue

            exp_min = 0
            exp_max: int | None = 0
            del_min = 0
            del_max: int | None = 0
            act_exp: list[tuple[dict[str, Any], int, int, int | None]] = []
            act_del: list[tuple[dict[str, Any], int, int, int | None]] = []
            for ei, eb, el, m_lo, m_hi in exp_meta:
                if eb is not None and all(assign.get((p, d)) == t for p, d, t in el):
                    act_exp.append((ei, int(eb), m_lo, m_hi))
                    exp_min += int(eb) * m_lo
                    if exp_max is not None:
                        exp_max = None if m_hi is None else (exp_max + int(eb) * m_hi)
            for ti, db, tl, m_lo, m_hi in tma_meta:
                if db is not None and all(assign.get((p, d)) == t for p, d, t in tl):
                    act_del.append((ti, int(db), m_lo, m_hi))
                    del_min += int(db) * m_lo
                    if del_max is not None:
                        del_max = None if m_hi is None else (del_max + int(db) * m_hi)

            if not act_exp:
                continue
            # Definite shortfall on this feasible path (`min_expected > max_delivered`)!
            if del_max is not None and exp_min > del_max:
                return "mismatch", (exp_min, del_max)
            # Definite over-delivery when exact equality is required (`min_delivered > max_expected`)!
            if require_exact and exp_max is not None and del_min > exp_max:
                return "mismatch", (exp_max, del_min)
            # Check whether exact balance is proved
            exact_known = (exp_max is not None and del_max is not None and exp_min == exp_max and del_min == del_max)
            if exact_known:
                if (del_min != exp_min) if require_exact else (del_min < exp_min):
                    return "mismatch", (exp_min, del_min)
                continue
            # When multiplicity isn't fixed to a single integer (e.g. `.maxntid` without `.reqntid`),
            # only provably balanced if every active site shares the exact same non-uniform thread-selector signature and per-thread sums match!
            def _t_guard_sig(ii_idx: int) -> frozenset[tuple[str, int | None, bool]]:
                return frozenset(
                    (g["pred"], g["def_id"], bool(g["truth"]))
                    for g in eff_guards_by_idx.get(ii_idx, [])
                    if g["pred_info"][0] not in ("cta_uniform", "const_bool")
                )
            exp_sigs = {_t_guard_sig(ei["idx"]) for ei, _, _, _ in act_exp}
            del_sigs = {_t_guard_sig(ti["idx"]) for ti, _, _, _ in act_del}
            if len(exp_sigs) == 1 and exp_sigs == del_sigs:
                per_exp = sum(eb for _, eb, _, _ in act_exp)
                per_del = sum(db for _, db, _, _ in act_del)
                if (per_del != per_exp) if require_exact else (per_del < per_exp):
                    return "mismatch", (per_exp, per_del)
                continue
            saw_unproved = True

        return ("unproved", None) if saw_unproved else ("ok", None)

    for mk, exp_list in mbar_expects.items():
        tma_list = mbar_tma_loads.get(mk, [])
        if not tma_list:
            for e_ins, e_bytes in exp_list:
                _add_finding(
                    "PTX-DANGLING-TX", "sync_mbarrier_tx", "high", e_ins["line"],
                    f"`mbarrier.arrive.expect_tx` on '{mk[0]}' expects transaction bytes ({e_bytes}) with no reachable matching TMA `complete_tx` load.",
                    instr_idx=e_ins["idx"], detail_key=f"no_tma:{mk}", reference="FA4 #3258",
                )
            continue

        # Runtime expected-byte obligation cannot be proved statically! (#73 #15)
        if any(eb is None for _, eb in exp_list):
            analysis_complete = False
            first_u = next(ei for ei, eb in exp_list if eb is None)
            _add_finding(
                "PTX-TX-UNPROVED", "sync_mbarrier_tx", "medium", first_u["line"],
                f"`mbarrier.arrive.expect_tx` on '{mk[0]}' uses a runtime expected byte count that cannot be statically matched against TMA completions.",
                instr_idx=first_u["idx"], detail_key=f"exp_runtime_unproved:{mk}", reference="PTX-15 / arXiv:2612.05654 §4.2",
            )

        # Phase-ordered per-path byte obligation check before every blocking wait on `mk` (PTX-15, #73 #15, #83 #2!)
        wait_shortfall_reported = False
        for w_ins in mbar_blocking_waits.get(mk, []):
            exp_before = [(ei, eb) for ei, eb in exp_list if _can_precede_or_concurrent(ei, w_ins)]
            if not exp_before:
                continue
            tma_before = [(ti, db) for ti, db in tma_list if _can_precede_or_concurrent(ti, w_ins)]
            if any(db is None for _, db in tma_before):
                analysis_complete = False
                _add_finding(
                    "PTX-TX-UNPROVED", "sync_mbarrier_tx", "medium", w_ins["line"],
                    f"Blocking wait on '{mk[0]}' depends on runtime-descriptor TMA tensor load whose delivered byte count cannot be statically proved.",
                    instr_idx=w_ins["idx"], detail_key=f"desc_unproved:{mk}", reference="PTX-15 / arXiv:2612.05654 §4.2",
                )
                continue
            if all(eb is not None for _, eb in exp_before):
                tx_st, mm = _find_tx_path_mismatch(exp_before, tma_before, wait_ins=w_ins, require_exact=False)
                if tx_st == "unproved":
                    analysis_complete = False
                    _add_finding(
                        "PTX-TX-UNPROVED", "sync_mbarrier_tx", "medium", w_ins["line"],
                        f"Issuer multiplicity or CTA-uniform branches guarding TMA transactions on '{mk[0]}' could not be tightly bounded to prove byte balance.",
                        instr_idx=w_ins["idx"], detail_key=f"tx_unproved_wait:{mk}", reference="PTX-15 / arXiv:2612.05654 §4.2",
                    )
                elif tx_st == "mismatch" and mm is not None:
                    tot_exp_w, tot_del_w = mm
                    wait_shortfall_reported = True
                    _add_finding(
                        "PTX-DANGLING-TX", "sync_mbarrier_tx", "high", w_ins["line"],
                        f"mbarrier '{mk[0]}' expects {tot_exp_w} bytes before blocking wait (line {w_ins['line']}), but a feasible execution path delivers only {tot_del_w} bytes.",
                        instr_idx=w_ins["idx"],
                        detail_key=f"wait_shortfall:{mk}",
                        counterexample={
                            "mbarrier": mk[0],
                            "expected_bytes": tot_exp_w,
                            "delivered_bytes": tot_del_w,
                            "shortfall_bytes": tot_exp_w - tot_del_w,
                        },
                        reference="PTX-15 / arXiv:2612.05654 §4.2",
                    )

        # Kernel-wide total check (when no blocking wait already reported a shortfall)
        has_tensor_unknown = any(db is None for _, db in tma_list)
        if has_tensor_unknown:
            analysis_complete = False
            first_e = exp_list[0][0]
            _add_finding(
                "PTX-TX-UNPROVED", "sync_mbarrier_tx", "medium", first_e["line"],
                f"mbarrier '{mk[0]}' expects transaction bytes, but matching TMA tensor descriptor byte count is runtime-dependent and unproved.",
                instr_idx=first_e["idx"], detail_key=f"desc_unproved_global:{mk}", reference="PTX-15 / arXiv:2612.05654 §4.2",
            )
        elif not wait_shortfall_reported and all(eb is not None for _, eb in exp_list):
            tx_st_g, mm_g = _find_tx_path_mismatch(exp_list, tma_list, wait_ins=None, require_exact=True)
            if tx_st_g == "unproved":
                analysis_complete = False
                first_e = exp_list[0][0]
                _add_finding(
                    "PTX-TX-UNPROVED", "sync_mbarrier_tx", "medium", first_e["line"],
                    f"Issuer multiplicity or CTA-uniform branches guarding TMA transactions on '{mk[0]}' could not be tightly bounded to prove byte balance.",
                    instr_idx=first_e["idx"], detail_key=f"tx_unproved_global:{mk}", reference="PTX-15 / arXiv:2612.05654 §4.2",
                )
            elif tx_st_g == "mismatch" and mm_g is not None:
                total_exp, total_deliv = mm_g
                first_e = exp_list[0][0]
                _add_finding(
                    "PTX-DANGLING-TX", "sync_mbarrier_tx", "high", first_e["line"],
                    f"mbarrier '{mk[0]}' expects {total_exp} transaction bytes, but a feasible path delivers {total_deliv} bytes (shortfall/mismatch).",
                    instr_idx=first_e["idx"],
                    detail_key=f"byte_mismatch:{mk}",
                    counterexample={
                        "mbarrier": mk[0],
                        "expected_bytes": total_exp,
                        "delivered_bytes": total_deliv,
                        "shortfall_bytes": total_exp - total_deliv,
                    },
                    reference="PTX-15 / arXiv:2612.05654 §4.2",
                )

    for mk, w_list in mbar_blocking_waits.items():
        if mk not in mbar_producers:
            for w_ins in w_list:
                _add_finding(
                    "PTX-DANGLING-TX", "sync_mbarrier_tx", "high", w_ins["line"],
                    f"Blocking `{w_ins['opcode']}` on '{mk[0]}' has zero reachable producer arrivals/transactions (`Fed` violation).",
                    instr_idx=w_ins["idx"], detail_key=f"no_prod:{mk}", reference="arXiv:2612.05654 §4.2",
                )

    # -----------------------------------------------------------------------
    # 7. PTX-NODE-RANK-CYCLE (PTX-16, #73 #16 & P1, #83 #1 & P1:
    #    Phase-Epoch & Exact Arrival-Count Aware HB Graph)
    # -----------------------------------------------------------------------
    # Compute full-CTA barrier epochs (`bar.sync` only, NEVER mbarrier wait!) so multi-phase protocols
    # (`arrive -> wait(0) -> bar.sync -> arrive -> wait(1)`) stay acyclic while phase-advanced deadlocks
    # (`arrive -> bar.sync -> wait(1) -> arrive`) and unfed waits (`wait(0); bar.sync; arrive`,
    # `init(2); arrive; wait(0)`) are caught!
    bar_epoch_of_bb: dict[int, int] = {0: 0}
    beq = deque([0])
    while beq:
        bid_e = beq.popleft()
        if bid_e == exit_id or bid_e not in reachable:
            continue
        ep_cur = bar_epoch_of_bb[bid_e]
        for ins_e in blocks[bid_e]["insns"]:
            if _is_full_cta_bar_sync(ins_e) and not _is_statically_dead_guard(eff_guards_by_idx.get(ins_e["idx"], [])):
                ep_cur += 1
        for nb_e in succs[bid_e]:
            if nb_e == exit_id or nb_e not in reachable or (bid_e, nb_e) in back_edges:
                continue
            if nb_e not in bar_epoch_of_bb or ep_cur > bar_epoch_of_bb[nb_e]:
                bar_epoch_of_bb[nb_e] = ep_cur
                beq.append(nb_e)

    def _cta_epoch_of_ins(ins_x: dict[str, Any]) -> int:
        bb_x = ins_to_bb[ins_x["idx"]]
        ep = bar_epoch_of_bb.get(bb_x, 0)
        for bi in blocks[bb_x]["insns"]:
            if bi["idx"] == ins_x["idx"]:
                break
            if _is_full_cta_bar_sync(bi) and not _is_statically_dead_guard(eff_guards_by_idx.get(bi["idx"], [])):
                ep += 1
        return ep

    hb_nodes: list[dict[str, Any]] = []
    for ins in reach_insns:
        fam = ins["family"]
        eff_g_h = eff_guards_by_idx[ins["idx"]]
        if _is_statically_dead_guard(eff_g_h):
            continue
        if fam in ("mbar_arrive", "mbar_expect_tx", "cp_async_mbar_arrive", "tcgen_commit"):
            role = "prod"
        elif fam in ("mbar_try_wait", "mbar_test_wait") and ins["idx"] in wait_spin_waits:
            # Include BOTH blocking `try_wait` and blocking `test_wait` spin loops! Exclude nonblocking probes! (PTX-16)
            role = "cons"
        else:
            continue
        env = ins_env_in.get(ins["idx"], {})
        mkeys = _mbar_keys_from_ins(ins, env, known_shared)
        parity: int | None = None
        if role == "cons" and ".parity" in ins["opcode"].lower() and len(ins["operands"]) >= 3:
            p_tok = ins["operands"][2].strip()
            parity = _decode_ptx_int_literal(p_tok)
            if parity is None:
                parity = env.get(p_tok, {}).get("const_int")
        arr_lo = 0
        arr_hi: int | None = 0
        if role == "prod":
            m_lo, m_hi = _guard_issuer_multiplicity(eff_g_h, maxntid, reqntid, launch_dims)
            per_cnt: int | None = 1
            if fam == "mbar_arrive" and len(ins["operands"]) >= 3 and "expect_tx" not in ins["opcode"].lower():
                per_cnt = _decode_ptx_int_literal(ins["operands"][2])
                if per_cnt is None:
                    per_cnt = env.get(ins["operands"][2].strip(), {}).get("const_int")
            has_nonconst_cta_u = any(g["pred_info"][0] == "cta_uniform" for g in eff_g_h)
            if per_cnt is None or per_cnt < 0:
                arr_lo, arr_hi = 0, None
            else:
                arr_lo = 0 if has_nonconst_cta_u else (m_lo * per_cnt)
                arr_hi = (m_hi * per_cnt) if m_hi is not None else None
        bb_h = ins_to_bb[ins["idx"]]
        hb_nodes.append({
            "nid": len(hb_nodes),
            "ins": ins,
            "idx": ins["idx"],
            "bb": bb_h,
            "in_loop": any(bb_h in lset for lset in non_spin_loop_sets),
            "cta_epoch": _cta_epoch_of_ins(ins),
            "role": role,
            "mkeys": mkeys,
            "parity": parity,
            "arr_lo": arr_lo,
            "arr_hi": arr_hi,
            "eff_g": eff_g_h,
            "key": f"I{ins['idx']}_L{ins['line']}:{fam}",
        })

    po_edges: list[tuple[int, int]] = []
    hb_edges: list[tuple[int, int]] = []

    # PO edges: connect u -> v if v is reachable after u AND participant guards OVERLAP! (PTX-16!)
    for i_u in range(len(hb_nodes)):
        nu = hb_nodes[i_u]
        for i_v in range(len(hb_nodes)):
            if i_u == i_v:
                continue
            nv = hb_nodes[i_v]
            if _guards_disjoint(nu["eff_g"], nv["eff_g"]):
                continue
            if nu["bb"] == nv["bb"]:
                if nu["idx"] < nv["idx"]:
                    po_edges.append((nu["nid"], nv["nid"]))
            elif _bb_reaches_acyclic(nu["bb"], nv["bb"]):
                po_edges.append((nu["nid"], nv["nid"]))

    dom_map: dict[int, set[int]] = cfg.get("dom", {})

    def _node_precedes(na: dict[str, Any], nb: dict[str, Any]) -> bool:
        if na["bb"] == nb["bb"]:
            return na["idx"] < nb["idx"]
        return _bb_reaches_acyclic(na["bb"], nb["bb"])

    def _has_preceding_phase0_wait(nv: dict[str, Any]) -> bool:
        for nw in hb_nodes:
            if nw["nid"] == nv["nid"] or nw["role"] != "cons":
                continue
            if nw["parity"] != 0 or not (nw["mkeys"] & nv["mkeys"]):
                continue
            if _node_precedes(nw, nv):
                return True
        return False

    # Per-wait exact phase-epoch & program-order arrival-count accounting + HB edge construction! (#73 #16, #83 #1 & P1, #91 #1/#2)
    for nv in hb_nodes:
        if nv["role"] != "cons":
            continue
        prior_prods = [
            nu for nu in hb_nodes
            if nu["role"] == "prod" and (nu["mkeys"] & nv["mkeys"]) and nu["cta_epoch"] < nv["cta_epoch"]
        ]
        same_prods = [
            nu for nu in hb_nodes
            if nu["role"] == "prod" and (nu["mkeys"] & nv["mkeys"]) and nu["cta_epoch"] == nv["cta_epoch"]
        ]
        # Partition `same_prods` into dominating PO-before, PO-after, and concurrent/branch producers! (#91 #1/#2)
        before_prods: list[dict[str, Any]] = []
        after_prods: list[dict[str, Any]] = []
        other_same_prods: list[dict[str, Any]] = []
        nv_dom = dom_map.get(nv["bb"], set())
        for nu in same_prods:
            disj = _guards_disjoint(nu["eff_g"], nv["eff_g"])
            if (not disj) and (nu["bb"] in nv_dom) and (nu["bb"] != nv["bb"] or nu["idx"] < nv["idx"]):
                before_prods.append(nu)
            elif (not disj) and _node_precedes(nv, nu):
                after_prods.append(nu)
            else:
                other_same_prods.append(nu)

        # Resolve exact arrival count `N_arr` when all target mbarriers agree on a known `mbarrier.init` count
        init_cnts = {mbar_init_count.get(mk) for mk in nv["mkeys"]}
        n_arr: int | None = next(iter(init_cnts)) if (len(init_cnts) == 1 and next(iter(init_cnts)) is not None) else None
        mk_lbl = next(iter(nv["mkeys"]))[0] if nv["mkeys"] else "<mbar>"

        prior_has_loop = any(nu["in_loop"] for nu in prior_prods)
        prior_lo = sum(nu["arr_lo"] for nu in prior_prods)
        prior_hi: int | None = None if (prior_has_loop or any(nu["arr_hi"] is None for nu in prior_prods)) else sum(int(nu["arr_hi"]) for nu in prior_prods)

        before_has_loop = any(nu["in_loop"] for nu in before_prods)
        before_lo = sum(nu["arr_lo"] for nu in before_prods)
        before_hi: int | None = None if (before_has_loop or any(nu["arr_hi"] is None for nu in before_prods)) else sum(int(nu["arr_hi"]) for nu in before_prods)

        rem_same = other_same_prods + after_prods
        rem_has_loop = any(nu["in_loop"] for nu in rem_same)
        rem_lo = sum(nu["arr_lo"] for nu in rem_same)
        rem_hi: int | None = None if (rem_has_loop or any(nu["arr_hi"] is None for nu in rem_same)) else sum(int(nu["arr_hi"]) for nu in rem_same)

        same_has_loop = any(nu["in_loop"] for nu in same_prods)
        same_lo = sum(nu["arr_lo"] for nu in same_prods)
        same_hi: int | None = None if (same_has_loop or any(nu["arr_hi"] is None for nu in same_prods)) else sum(int(nu["arr_hi"]) for nu in same_prods)

        if n_arr is not None and prior_hi is not None and prior_lo == prior_hi and before_hi is not None and before_lo == before_hi:
            # Step phase state through exact earlier-epoch + dominating PO-before arrivals! (#91 #1/#2)
            # For a single `mbar_expect_tx` site whose multi-warp arrivals exceed `n_arr`, cap single-site step to 1 phase
            # because TMA transaction bytes are still pending until `complete_tx`.
            phases_done_before = prior_lo // n_arr
            rem_before = prior_lo % n_arr
            for bp in before_prods:
                cnt_b = int(bp["arr_lo"])
                if bp["ins"]["family"] == "mbar_expect_tx" and cnt_b > n_arr:
                    if rem_before + cnt_b >= n_arr:
                        phases_done_before += 1
                        rem_before = 0
                else:
                    tot_b = rem_before + cnt_b
                    phases_done_before += tot_b // n_arr
                    rem_before = tot_b % n_arr
            cur_phase_parity = phases_done_before % 2

            if nv["parity"] is not None and (nv["parity"] & 1) != cur_phase_parity:
                # Polling the immediately preceding completed parity (`(phases_done_before - 1) % 2`):
                # ALREADY satisfied by earlier-epoch / PO-before arrivals!
                # Connect ONLY same-epoch `before_prods` (NEVER subsequent-phase `after_prods`! Fixes #91 #2 false cycle).
                for nu in before_prods:
                    hb_edges.append((nu["nid"], nv["nid"]))
            else:
                # Blocking on current active phase `phases_done_before` (needs `n_arr - rem_before` MORE arrivals
                # from concurrent/subsequent same-epoch producers `other_same_prods + after_prods`! Fixes #91 #1 deadlock).
                needed = n_arr - rem_before
                if not rem_same:
                    _add_finding(
                        "PTX-DANGLING-TX", "sync_mbarrier_tx", "high", nv["ins"]["line"],
                        f"Blocking `{nv['ins']['opcode']}` on '{mk_lbl}' (phase {phases_done_before}, parity {cur_phase_parity}) requires {needed} additional arrival(s) "
                        f"({rem_before}/{n_arr} arrived for this phase; no remaining same-epoch producer can reach it).",
                        instr_idx=nv["idx"], detail_key=f"unfed_wait_epoch:{mk_lbl}", reference="arXiv:2612.05654 §4.2",
                    )
                    continue
                if not nv["in_loop"] and rem_hi is not None and rem_hi < needed:
                    _add_finding(
                        "PTX-DANGLING-TX", "sync_mbarrier_tx", "high", nv["ins"]["line"],
                        f"Blocking `{nv['ins']['opcode']}` on '{mk_lbl}' requires {n_arr} arrivals for phase {phases_done_before}, "
                        f"but at most {rem_before + rem_hi} arrival(s) can reach it (`Fed` violation).",
                        instr_idx=nv["idx"], detail_key=f"unfed_wait_arrivals:{mk_lbl}", reference="arXiv:2612.05654 §4.2",
                    )
                elif not nv["in_loop"] and rem_lo < needed:
                    analysis_complete = False
                    _add_finding(
                        "PTX-MBAR-PHASE-UNPROVED", "sync_mbarrier_tx", "medium", nv["ins"]["line"],
                        f"Blocking `{nv['ins']['opcode']}` on '{mk_lbl}' requires {n_arr} arrivals for phase {phases_done_before}, "
                        f"but static minimum reachable arrivals is {rem_before + rem_lo} (conditional or unbounded issuer count).",
                        instr_idx=nv["idx"], detail_key=f"phase_unproved_arr:{mk_lbl}", reference="arXiv:2612.05654 §4.2",
                    )
                for nu in (before_prods + rem_same):
                    hb_edges.append((nu["nid"], nv["nid"]))
        else:
            # Unknown init count or ambiguous prior/before arrival count
            has_prec0 = _has_preceding_phase0_wait(nv)
            if nv["parity"] == 1 and not prior_prods and not before_prods and not has_prec0:
                continue
            cand_prods = same_prods if (nv["parity"] == 1 and (prior_prods or has_prec0)) else (prior_prods + same_prods)
            if not cand_prods:
                _add_finding(
                    "PTX-DANGLING-TX", "sync_mbarrier_tx", "high", nv["ins"]["line"],
                    f"Blocking `{nv['ins']['opcode']}` on '{mk_lbl}' has no reachable producer in or before its CTA epoch (`Fed` violation).",
                    instr_idx=nv["idx"], detail_key=f"unfed_wait_epoch:{mk_lbl}", reference="arXiv:2612.05654 §4.2",
                )
                continue
            if not nv["in_loop"] and n_arr is not None:
                if same_hi is not None and prior_hi is not None and (prior_hi + same_hi) < n_arr and nv["parity"] == 0:
                    _add_finding(
                        "PTX-DANGLING-TX", "sync_mbarrier_tx", "high", nv["ins"]["line"],
                        f"Blocking `{nv['ins']['opcode']}` on '{mk_lbl}' requires {n_arr} arrivals, but at most {prior_hi + same_hi} can reach it (`Fed` violation).",
                        instr_idx=nv["idx"], detail_key=f"unfed_wait_arrivals:{mk_lbl}", reference="arXiv:2612.05654 §4.2",
                    )
                else:
                    analysis_complete = False
                    _add_finding(
                        "PTX-MBAR-PHASE-UNPROVED", "sync_mbarrier_tx", "medium", nv["ins"]["line"],
                        f"Preceding arrivals to '{mk_lbl}' could not be bounded tightly enough to determine phase parity at `{nv['ins']['opcode']}`.",
                        instr_idx=nv["idx"], detail_key=f"phase_unproved_prior:{mk_lbl}", reference="arXiv:2612.05654 §4.2",
                    )
            for nu in cand_prods:
                hb_edges.append((nu["nid"], nv["nid"]))

    all_diff_edges = list(dict.fromkeys(po_edges + hb_edges))
    n_hb = len(hb_nodes)
    acyclic = True
    # Always initialize rank 0 for every node so isolated nodes appear in `node_ranks`! (PTX-23 P2)
    node_ranks: dict[str, int] | None = {hb_nodes[i]["key"]: 0 for i in range(n_hb)}
    if n_hb > 0 and all_diff_edges:
        dist = [0] * n_hb
        for _ in range(n_hb - 1):
            updated = False
            for u, v in all_diff_edges:
                if dist[u] - 1 < dist[v]:
                    dist[v] = dist[u] - 1
                    updated = True
            if not updated:
                break
        cycle_node: int | None = None
        for u, v in all_diff_edges:
            if dist[u] - 1 < dist[v]:
                acyclic = False
                cycle_node = v
                break
        if acyclic:
            node_ranks = {hb_nodes[i]["key"]: int(-dist[i]) for i in range(n_hb)}
        else:
            node_ranks = None
            c_ins = hb_nodes[cycle_node]["ins"] if cycle_node is not None else hb_nodes[0]["ins"]
            _add_finding(
                "PTX-NODE-RANK-CYCLE", "deadlock_cycle", "high", c_ins["line"],
                "Cyclic producer-consumer wait dependency detected by Bellman-Ford node-rank solver (`NoCycle` violation).",
                instr_idx=c_ins["idx"], detail_key="rank_cycle", reference="arXiv:2612.05654 §4.2 Fig. 10",
            )

    # -----------------------------------------------------------------------
    # 8. PTX-NAN-NEGINF (PTX-18, MATH-15) & PTX-FTZ-SUBNORMAL (PTX-19, MATH-16)
    # -----------------------------------------------------------------------
    for ins in reach_insns:
        if _is_statically_dead_guard(eff_guards_by_idx.get(ins["idx"], [])):
            continue
        fam = ins["family"]
        op = ins["opcode"].lower()
        ops = ins["operands"]
        env = ins_env_in.get(ins["idx"], {})

        # PTX-NAN-NEGINF: `ex2.approx` consuming a value with live `neginf_sub_risk` (order-independent `neginf_srcs`!)
        if fam == "fp_approx" and op.startswith("ex2.approx") and len(ops) >= 2:
            sv = _eval_fp_operand_val(ops[1], env, known_shared, op)
            if sv["neginf_sub_risk"]:
                nsrcs = sv["neginf_srcs"]
                val_id = (ops[1].strip(), env.get(ops[1].strip(), {}).get("def_id"))
                # Require dominating CFG guard(s) covering EVERY feasible NaN origin! (PTX-18)
                def _origin_guarded(orig: tuple[str, int | None]) -> bool:
                    for g in eff_guards_by_idx[ins["idx"]]:
                        pi = g["pred_info"]
                        if pi[0] == "fp_finite" and g["truth"] == bool(pi[3]):
                            if (pi[1], pi[2]) == orig or (pi[1], pi[2]) == val_id:
                                return True
                        elif pi[0] == "fp_neginf_eq" and g["truth"] != bool(pi[3]):
                            if (pi[1], pi[2]) == orig or (pi[1], pi[2]) == val_id:
                                return True
                    return False

                cfg_guarded = bool(nsrcs) and all(_origin_guarded(src_t) for src_t in nsrcs)
                if not cfg_guarded:
                    _add_finding(
                        "PTX-NAN-NEGINF", "fp_nan_hazard", "high", ins["line"],
                        f"Unguarded `-inf - (-inf) = NaN` flows into `{ins['opcode']}` without a dominating replacement (`selp`/branch guard) covering all risk origins.",
                        instr_idx=ins["idx"], detail_key="neginf_ex2", reference="Liger Bug 2 #1660",
                    )

        # PTX-FTZ-SUBNORMAL: check actual `fp_class` per operand (reinterpreting `mov.b32` bits & output flush!) (PTX-19!)
        if ".ftz" in op:
            if fam in ("fp_approx", "fp_rcp", "fp_div"):
                denom_tok = ops[2] if (fam == "fp_div" and len(ops) >= 3) else (ops[1] if len(ops) >= 2 else None)
                if denom_tok and (op.startswith(("rcp.", "rsqrt.", "div."))):
                    dv = _eval_fp_operand_val(denom_tok, env, known_shared, op)
                    if "subnormal" in dv["fp_class"]:
                        _add_finding(
                            "PTX-FTZ-SUBNORMAL", "fp_ftz_hazard", "medium", ins["line"],
                            f"FTZ reciprocal/division `{ins['opcode']}` has a potentially subnormal denominator (flushes to 0 -> +/-inf/NaN).",
                            instr_idx=ins["idx"], detail_key="ftz_denom", reference="PTX-19 / FA2",
                        )
            elif fam in ("fp_mul", "fp_fma") and len(ops) >= 3:
                va = _eval_fp_operand_val(ops[1], env, known_shared, op)
                vb = _eval_fp_operand_val(ops[2], env, known_shared, op)
                sub_inf = (
                    ("subnormal" in va["fp_class"] and bool(vb["fp_class"] & {"neg_inf", "pos_inf"}))
                    or ("subnormal" in vb["fp_class"] and bool(va["fp_class"] & {"neg_inf", "pos_inf"}))
                )
                lit_sub = (
                    (va["const_float"] is not None and "subnormal" in va["fp_class"])
                    or (vb["const_float"] is not None and "subnormal" in vb["fp_class"])
                )
                out_sub = False
                if (
                    ".f32" in op
                    and fam == "fp_mul"
                    and va["const_float"] is not None
                    and vb["const_float"] is not None
                    and math.isfinite(va["const_float"])
                    and math.isfinite(vb["const_float"])
                ):
                    prod_f = va["const_float"] * vb["const_float"]
                    if prod_f != 0.0 and abs(prod_f) < _FP_FORMAT_PARAMS["fp32"]["min_normal"]:
                        out_sub = True
                if sub_inf or lit_sub or out_sub:
                    _add_finding(
                        "PTX-FTZ-SUBNORMAL", "fp_ftz_hazard", "medium", ins["line"],
                        f"FTZ multiply `{ins['opcode']}` may flush a subnormal operand or subnormal product to zero.",
                        instr_idx=ins["idx"], detail_key="ftz_mul", reference="PTX-19 / FA2",
                    )

    # -----------------------------------------------------------------------
    # 9. Pillar 2 on PTX: Z3 int32 offset (address-reachable!), loop wrap, TMA overwrite
    # -----------------------------------------------------------------------
    # 9a. Z3-INT32-OFFSET: require `cvt.s64.s32` / `i64_from_i32_mul` to ACTUALLY reach a global address! (MATH-10)
    reported_mul_sites: set[int] = set()
    for ins in reach_insns:
        if ins["family"] not in ("ld_global", "st_global", "tma_load", "tma_store"):
            continue
        env = ins_env_in.get(ins["idx"], {})
        for op_s in ins["operands"]:
            if "[" not in op_s:
                continue
            for r in _extract_reg_tokens(op_s, known_shared):
                rv = env.get(r)
                if not rv:
                    continue
                mi = rv.get("i64_from_i32_mul")
                if mi and mi["idx"] not in reported_mul_sites:
                    reported_mul_sites.add(mi["idx"])
                    add_rng = (-max_dim, max_dim) if mi.get("has_sym_add") else None
                    witness, s_back = _z3_check_int32_offset(
                        max_dim,
                        const_idx=mi.get("const_idx"),
                        const_stride=mi.get("const_stride"),
                        const_add=mi.get("const_add", 0),
                        add_range=add_rng,
                        shift_bits=mi.get("shift_bits", 0),
                        use_z3=use_z3,
                        enforce_dim_bounds=False,
                    )
                    if s_back == "z3_unknown":
                        analysis_complete = False
                        _add_finding(
                            "Z3-SOLVER-UNKNOWN", "z3_solver", "medium", ins["line"],
                            "Z3 returned 'unknown' while checking signed 32-bit global offset overflow.",
                            instr_idx=mi["idx"], detail_key="z3_unk_off",
                        )
                    elif witness is not None:
                        solver_used = s_back
                        _add_finding(
                            "Z3-INT32-OFFSET", "z3_int32_overflow", "high", mi["line"],
                            f"Signed 32-bit offset arithmetic (line {mi['line']}) feeding global access (line {ins['line']}) overflows int32 "
                            f"(idx={witness['idx']}, stride={witness['stride']}, add={witness['const_add']}, shift={witness['shift_bits']} -> wrapped {witness['wrapped_i32']} vs exact {witness['exact_offset_int']}).",
                            instr_idx=mi["idx"], detail_key="i32_off", counterexample=witness, reference="Liger #1570/#1659 / FA4 #3166",
                        )

    # 9b. Z3-LOOP-NONTERM & Candidate Semiring Loop Invariants (MATH-11, MATH-20)
    loop_invariants: list[dict[str, Any]] = []
    for lp in loops:
        if lp.get("is_wait_spin"):
            continue
        lp_insns = [ins for bid in lp["blocks"] for ins in blocks[bid]["insns"]]
        header_bb = lp["header"]
        # Extract loop induction variable (add.s32 / add.s64 + setp.lt / setp.le)
        ind_reg: str | None = None
        ind_is_s32 = False
        step_const: int | None = None
        bound_const: int | None = None
        init_const = 0
        inclusive = False
        loop_line = lp_insns[0]["line"] if lp_insns else kernel["line"]
        loop_ins_idx = lp_insns[0]["idx"] if lp_insns else -1

        for ins in lp_insns:
            op = ins["opcode"].lower()
            ops = ins["operands"]
            if ins["family"] in ("int32_add", "int64_arith") and op.startswith("add.") and len(ops) >= 3:
                if ops[0].strip() == ops[1].strip():
                    ind_reg = ops[0].strip()
                    ind_is_s32 = ".s32" in op
                    step_const = _decode_ptx_int_literal(ops[2])
                    if step_const is None:
                        step_const = ins_env_in.get(ins["idx"], {}).get(ops[2].strip(), {}).get("const_int")
                    loop_line = ins["line"]
                    loop_ins_idx = ins["idx"]
            elif ins["family"] == "setp" and len(ops) >= 3:
                if ".lt." in op or ".le." in op:
                    inclusive = ".le." in op
                    if ind_reg is None or ops[1].strip() == ind_reg:
                        ind_reg = ops[1].strip()
                        if ".s32" in op:
                            ind_is_s32 = True
                        bound_const = _decode_ptx_int_literal(ops[2])
                        if bound_const is None:
                            bound_const = ins_env_in.get(ins["idx"], {}).get(ops[2].strip(), {}).get("const_int")

        # Resolve initial value of `ind_reg` from pre-header predecessor blocks (MATH-11)
        if ind_reg is not None:
            lp_bset = set(lp["blocks"])
            for p_bb in preds.get(header_bb, []):
                if p_bb in reachable and p_bb not in lp_bset and blocks[p_bb]["insns"]:
                    last_p = blocks[p_bb]["insns"][-1]
                    post_p = _step_reaching_ins(last_p, ins_env_in.get(last_p["idx"], {}), known_shared)
                    if ind_reg in post_p and post_p[ind_reg].get("const_int") is not None:
                        init_const = int(post_p[ind_reg]["const_int"])
                        break

        wrap_risk = False
        if ind_is_s32 and (step_const is None or step_const > 0):
            witness, s_back = _z3_check_loop_nonterm_s32(
                step_const, bound_const, init_const=init_const, inclusive=inclusive, use_z3=use_z3
            )
            if s_back == "z3_unknown":
                analysis_complete = False
                _add_finding(
                    "Z3-SOLVER-UNKNOWN", "z3_solver", "medium", loop_line,
                    "Z3 returned 'unknown' while checking 32-bit signed tile-loop termination.",
                    instr_idx=loop_ins_idx, detail_key="z3_unk_loop",
                )
            elif witness is not None:
                wrap_risk = True
                solver_used = s_back
                _add_finding(
                    "Z3-LOOP-NONTERM", "z3_loop_nonterm", "high", loop_line,
                    f"Signed 32-bit tile loop can wrap around without terminating "
                    f"(init={witness['init']}, i={witness['i']}, step={witness['step']}, N={witness['N']} -> next={witness['next_i32']}).",
                    instr_idx=loop_ins_idx, detail_key="i32_loop", counterexample=witness, reference="Liger #1573/#1731",
                )

        # Pillar 4: Candidate Semiring Loop Invariants (honestly tagged `"status": "candidate"`, MATH-20!)
        lp_fams = {ins["family"] for ins in lp_insns}
        recurrences: list[dict[str, Any]] = []
        if lp_fams & {"fp_fma", "fp_add", "wgmma_mma", "tcgen_mma"}:
            recurrences.append({
                "semiring": "(+, *)",
                "status": "candidate",
                "closed_form": "acc_k = acc_0 + sum_{j=0}^{k-1} a_j * b_j",
            })
        if "fp_max" in lp_fams:
            recurrences.append({
                "semiring": "(max, +)",
                "status": "candidate",
                "closed_form": "m_k = max(m_0, max_{j=0}^{k-1} s_j)",
            })
        # Require BOTH max/sub/ex2 AND an accumulator update (fma/mul+add) for online-softmax rescale! (MATH-20)
        has_ex2 = any(ins["family"] == "fp_approx" and ins["opcode"].lower().startswith("ex2.") for ins in lp_insns)
        has_accum_upd = bool(lp_fams & {"fp_fma", "fp_add"})
        if "fp_max" in lp_fams and "fp_sub" in lp_fams and has_ex2 and has_accum_upd:
            recurrences.append({
                "semiring": "(+, *) [online_softmax_rescale]",
                "status": "candidate",
                "closed_form": "o_k = exp(m_{k-1} - m_k) * o_{k-1} + exp(s_k - m_k) * v_k",
            })
        # `(overwrite, _)` ring buffer: stage count S > 1 ONLY when a mask `and ..., (S-1)` flows into the ADDRESS of `st.shared`! (MATH-20!)
        smem_stores = [ins for ins in lp_insns if ins["family"] == "st_shared"]
        if smem_stores:
            # Find registers masked by `and.b32 %r, %idx, (S-1)` where S is power of 2 >= 2
            mod_regs: dict[str, int] = {}
            for ins in lp_insns:
                if ins["family"] == "bitop" and ins["opcode"].lower().startswith("and.") and len(ins["operands"]) >= 3:
                    mask_c = _decode_ptx_int_literal(ins["operands"][2])
                    if mask_c is not None and mask_c >= 1 and ((mask_c + 1) & mask_c) == 0:
                        mod_regs[ins["operands"][0].strip()] = mask_c + 1
            # Propagate which pointer registers actually depend on a `mod_reg`
            addr_stages: dict[str, int] = dict(mod_regs)
            for ins in lp_insns:
                if ins["family"] in ("int32_add", "int32_mul", "int64_arith", "bitop", "cvt", "mov") and ins["operands"]:
                    dst_r = ins["operands"][0].strip()
                    for sr in _extract_src_regs(ins, known_shared):
                        if sr in addr_stages:
                            addr_stages[dst_r] = addr_stages[sr]
                            break
            detected_stages = 1
            for st_ins in smem_stores:
                addr_expr = st_ins["operands"][0] if st_ins["operands"] else ""
                for r in _extract_reg_tokens(addr_expr, known_shared):
                    if r in addr_stages:
                        detected_stages = max(detected_stages, addr_stages[r])
            if detected_stages >= 2:
                recurrences.append({
                    "semiring": "(overwrite, _)",
                    "status": "candidate",
                    "stages": detected_stages,
                    "address_indexed": True,
                    "closed_form": f"smem[j % {detected_stages}] := tile_j",
                })
            else:
                recurrences.append({
                    "semiring": "(overwrite, _)",
                    "status": "candidate",
                    "stages": 1,
                    "address_indexed": False,
                    "closed_form": "smem := last_write (constant address; no ring indexing detected)",
                })

        step_lbl = str(step_const) if step_const is not None else "STEP"
        bnd_lbl = str(bound_const) if bound_const is not None else "N"
        loop_invariants.append({
            "header_bb": header_bb,
            "line": loop_line,
            "is_irreducible": bool(lp.get("is_irreducible", False)),
            "status": "candidate",
            "induction_var": ind_reg,
            "step": step_const,
            "bound": bound_const,
            "init": init_const,
            "inclusive": inclusive,
            "int32_wrap_risk": wrap_risk,
            "ranking_function": f"rank_loop(k) = max(0, ceil(({bnd_lbl} - k) / {step_lbl}))",
            "recurrences": recurrences,
        })

    # 9c. Z3-TMA-UNALIGNED-OVERWRITE: require 2D TMA store + `%ctaid.y` (or group id) flowing into coords! (MATH-12)
    for ins in reach_insns:
        if ins["family"] != "tma_store":
            continue
        op_low = ins["opcode"].lower()
        # 3D/4D/5D tensor TMA stores have independent group dimensions with hardware bounds clipping (not packed 2D overlap)
        if any(dim_tag in op_low for dim_tag in (".3d.", ".4d.", ".5d.")):
            continue
        if ".tensor." in op_low and ".2d." not in op_low:
            continue
        env = ins_env_in.get(ins["idx"], {})
        uses_ctaid_y = False
        inferred_bm: int | None = None
        for op_s in ins["operands"]:
            for r in _extract_reg_tokens(op_s, known_shared):
                rv = env.get(r, {})
                if r == "%ctaid.y" or rv.get("ctaid_y_dep"):
                    uses_ctaid_y = True
                mi_r = rv.get("int32_mul_info") or rv.get("i64_from_i32_mul")
                if mi_r and inferred_bm is None:
                    cs = mi_r.get("const_stride") or mi_r.get("const_idx")
                    if isinstance(cs, int) and cs >= 2:
                        inferred_bm = cs
        if uses_ctaid_y:
            bm_val = inferred_bm if inferred_bm is not None else 64
            witness, s_back = _z3_check_unaligned_tile_overwrite(bm_val, max_dim, use_z3=use_z3)
            if s_back == "z3_unknown":
                analysis_complete = False
                _add_finding(
                    "Z3-SOLVER-UNKNOWN", "z3_solver", "medium", ins["line"],
                    "Z3 returned 'unknown' while checking unaligned 2D TMA store overlap.",
                    instr_idx=ins["idx"], detail_key="z3_unk_tma",
                )
            elif witness is not None:
                solver_used = s_back
                witness_out = dict(witness)
                witness_out["tile_width_inferred"] = inferred_bm is not None
                cond_tag = "" if inferred_bm is not None else " (conditional on runtime tensor descriptor tile height; checked with representative BLOCK_M=64)"
                _add_finding(
                    "Z3-TMA-UNALIGNED-OVERWRITE", "z3_tma_overwrite", "high", ins["line"],
                    f"Grouped 2D TMA store '{ins['opcode']}' can overwrite adjacent group rows when M % BLOCK_M != 0 "
                    f"(witness M={witness['M']}, BLOCK_M={witness['BLOCK_M']} overwrites {witness['overwritten_rows']} row(s)){cond_tag}.",
                    instr_idx=ins["idx"], detail_key="tma_ovw", counterexample=witness_out, reference="DeepGEMM Bug 1",
                )

    # -----------------------------------------------------------------------
    # 10. Backward-Sliced PTX FP DAG Verification (MATH-09, #61 #1/#2, #64 #1/#2)
    # -----------------------------------------------------------------------
    fp_core_families = {"fp_add", "fp_sub", "fp_mul", "fp_fma", "fp_div", "fp_rcp", "fp_sqrt", "fp_max", "fp_min", "fp_approx"}
    fp_type_map = {"f16": "fp16", "f32": "fp32", "f64": "fp64", "bf16": "bf16"}
    all_ptx_type_toks = set(fp_type_map) | {"s8", "s16", "s32", "s64", "u8", "u16", "u32", "u64", "b8", "b16", "b32", "b64"}

    def _is_fp_cvt(ins: dict[str, Any]) -> bool:
        if ins["family"] != "cvt":
            return False
        toks = ins["opcode"].lower().split(".")
        return any(t in fp_type_map for t in toks)

    def _ptx_op_to_fp_kind(ins: dict[str, Any]) -> tuple[str | None, str, str, bool, str]:
        """Return `(fp_kind, dst_dt, src_dt, ftz, round_mode)` with exact PTX `cvt.<rnd>.<dst>.<src>` decoding."""
        op = ins["opcode"].lower()
        fam = ins["family"]
        toks = op.split(".")
        ftz = "ftz" in toks
        rm = next((t for t in toks if t in ("rn", "rz", "rm", "rp", "ru", "rd")), "rn")
        ty_toks = [t for t in toks if t in all_ptx_type_toks]
        if fam == "cvt":
            if len(ty_toks) >= 2 and ty_toks[-2] in fp_type_map:
                dst_dt = fp_type_map[ty_toks[-2]]
                if ty_toks[-1] in fp_type_map:
                    return "cvt", dst_dt, fp_type_map[ty_toks[-1]], ftz, rm
                return None, dst_dt, "fp64", ftz, rm
            return None, "fp32", "fp32", ftz, rm
        dt = fp_type_map[ty_toks[-1]] if (ty_toks and ty_toks[-1] in fp_type_map) else "fp32"
        if fam == "mov":
            return "mov", dt, dt, ftz, rm
        if fam == "selp":
            return "selp", dt, dt, ftz, rm
        if fam == "fp_add":
            return "add", dt, dt, ftz, rm
        if fam == "fp_sub":
            return "sub", dt, dt, ftz, rm
        if fam == "fp_mul":
            return "mul", dt, dt, ftz, rm
        if fam == "fp_fma":
            return "fma", dt, dt, ftz, rm
        if fam == "fp_div":
            return "div", dt, dt, ftz, rm
        if fam == "fp_rcp":
            return "rcp", dt, dt, ftz, rm
        if fam == "fp_sqrt":
            return "sqrt", dt, dt, ftz, rm
        if fam == "fp_max":
            return "max", dt, dt, ftz, rm
        if fam == "fp_min":
            return "min", dt, dt, ftz, rm
        if fam == "fp_approx":
            if op.startswith("ex2.approx"):
                return "ex2_approx", dt, dt, ftz, rm
            if op.startswith("rcp.approx"):
                return "rcp_approx", dt, dt, ftz, rm
            if op.startswith("rsqrt.approx"):
                return "rsqrt_approx", dt, dt, ftz, rm
            if op.startswith("sqrt.approx"):
                return "sqrt_approx", dt, dt, ftz, rm
            if op.startswith("sin.approx"):
                return "sin_approx", dt, dt, ftz, rm
            if op.startswith("cos.approx"):
                return "cos_approx", dt, dt, ftz, rm
            if op.startswith("lg2.approx"):
                return "lg2_approx", dt, dt, ftz, rm
            return None, dt, dt, ftz, rm
        return None, dt, dt, ftz, rm

    # Index all FP ops AND forwarding `mov`/`selp` definitions, propagating FP provenance across `.b32`/`.b64` moves/bitops! (#84 #1)
    all_def_by_reg_idx: dict[tuple[str, int], dict[str, Any]] = {}
    fp_reg_names: set[str] = set()
    fp_insns_list: list[dict[str, Any]] = []
    for ins in reach_insns:
        fam = ins["family"]
        is_fp_op = fam in fp_core_families or _is_fp_cvt(ins)
        if is_fp_op:
            fp_insns_list.append(ins)
            for d in _extract_dst_regs(ins, known_shared):
                all_def_by_reg_idx[(d, ins["idx"])] = ins
                fp_reg_names.add(d)
        elif fam in ("mov", "selp"):
            for d in _extract_dst_regs(ins, known_shared):
                all_def_by_reg_idx[(d, ins["idx"])] = ins

    # Fixpoint propagate FP provenance across `mov.b32`/`selp`/`bitop`/`cvt` so `mov.b32 %bits, %bad; st.global.b32` NEVER drops FP audit! (#84 #1)
    changed_fpr = True
    while changed_fpr:
        changed_fpr = False
        for ins in reach_insns:
            if ins["family"] in ("mov", "selp", "bitop", "cvt"):
                if any(sr in fp_reg_names for sr in _extract_src_regs(ins, known_shared)):
                    for d in _extract_dst_regs(ins, known_shared):
                        if d not in fp_reg_names:
                            fp_reg_names.add(d)
                            changed_fpr = True

    def _traces_to_fp(start_ins: dict[str, Any]) -> bool:
        seen_t: set[int] = set()
        stk = [start_ins]
        while stk:
            cur = stk.pop()
            if cur["idx"] in seen_t:
                continue
            seen_t.add(cur["idx"])
            if cur["family"] in fp_core_families or _is_fp_cvt(cur):
                return True
            if cur["family"] in ("mov", "selp"):
                ec = ins_env_in.get(cur["idx"], {})
                for sr in _extract_src_regs(cur, known_shared):
                    did = ec.get(sr, {}).get("def_id")
                    pi = all_def_by_reg_idx.get((sr, did)) if did is not None else None
                    if pi is not None:
                        stk.append(pi)
        return False

    # Identify ALL observable FP outputs: every global/shared store of an FP-derived value (including multi-def joins! #72 #1, #73 #1)
    output_fp_insns: list[dict[str, Any]] = []
    unresolved_fp_stores: list[tuple[dict[str, Any], str]] = []
    seen_out_idx: set[int] = set()
    for ins in reach_insns:
        if ins["family"] in ("st_global", "st_shared") and len(ins["operands"]) >= 2:
            env = ins_env_in.get(ins["idx"], {})
            op_l = ins["opcode"].lower()
            is_fp_store_op = any(f".{ft}" in op_l for ft in fp_type_map)
            for r in _extract_reg_tokens(ins["operands"][1], known_shared):
                rv = env.get(r)
                d_id = rv.get("def_id") if rv else None
                src_ins = all_def_by_reg_idx.get((r, d_id)) if d_id is not None else None
                if src_ins is not None and _traces_to_fp(src_ins):
                    if src_ins["idx"] not in seen_out_idx:
                        seen_out_idx.add(src_ins["idx"])
                        output_fp_insns.append(src_ins)
                elif (d_id is None and (r in fp_reg_names or (rv is not None and is_fp_store_op))) or (src_ins is None and r in fp_reg_names):
                    # Multi-reaching-def CFG join OR unmodeled bitop feeding a stored FP value: MUST fail closed! (#72 #1, #73 #1, #84 #1)
                    unresolved_fp_stores.append((ins, r))
    if not output_fp_insns and not unresolved_fp_stores and fp_insns_list:
        # Collect ALL sink FP ops (not consumed by another FP op) so no unmodeled op (e.g. tanh.approx) is missed!
        consumed_fp_defs: set[int] = set()
        for ins in reach_insns:
            if ins["family"] in fp_core_families or _is_fp_cvt(ins) or ins["family"] in ("mov", "selp"):
                ec = ins_env_in.get(ins["idx"], {})
                for sr in _extract_src_regs(ins, known_shared):
                    did = ec.get(sr, {}).get("def_id")
                    if did is not None and (sr, did) in all_def_by_reg_idx:
                        consumed_fp_defs.add(did)
        sinks = [fi for fi in fp_insns_list if fi["idx"] not in consumed_fp_defs]
        output_fp_insns = sinks if sinks else [fp_insns_list[-1]]

    def _join_selp_fp_states(a: _FPState, b: _FPState, dt: str) -> _FPState:
        if not a.domain_valid or a.may_overflow:
            return a
        if not b.domain_valid or b.may_overflow:
            return b
        if a == b:
            return a
        assert a.lo is not None and a.hi is not None and b.lo is not None and b.hi is not None
        assert a.atol is not None and a.rtol is not None and b.atol is not None and b.rtol is not None
        return _FPState(
            min(a.lo, b.lo),
            max(a.hi, b.hi),
            max(a.atol, b.atol),
            max(a.rtol, b.rtol),
            dt,
            exact_point=False,
            exact_frac=None,
            proved_inexact=bool(a.proved_inexact or b.proved_inexact),
        )

    fp_bound_report: dict[str, Any] | None = None
    if output_fp_insns or unresolved_fp_stores:
        # Backward slice from ALL observable FP outputs AND all FP defs feeding multi-def joined stores!
        slice_set: dict[int, dict[str, Any]] = {}
        seed_insns: list[dict[str, Any]] = list(output_fp_insns)
        if unresolved_fp_stores:
            unres_regs = {r_u for _, r_u in unresolved_fp_stores}
            for (reg_d, _did), def_ins in all_def_by_reg_idx.items():
                if reg_d in unres_regs and _traces_to_fp(def_ins):
                    seed_insns.append(def_ins)
        bq = deque(seed_insns)
        slice_truncated = False
        while bq:
            cur_i = bq.popleft()
            if cur_i["idx"] in slice_set:
                continue
            if len(slice_set) >= 2048:
                slice_truncated = True
                break
            slice_set[cur_i["idx"]] = cur_i
            env_c = ins_env_in.get(cur_i["idx"], {})
            src_list = cur_i["operands"][1:3] if cur_i["family"] == "selp" else cur_i["operands"][1:]
            for op_s in src_list:
                for sr in _extract_reg_tokens(op_s, known_shared):
                    d_id = env_c.get(sr, {}).get("def_id")
                    p_ins = all_def_by_reg_idx.get((sr, d_id)) if d_id is not None else None
                    if p_ins is not None and p_ins["idx"] not in slice_set:
                        bq.append(p_ins)

        ordered_slice = [slice_set[k] for k in sorted(slice_set)]
        fp_state_by_reg: dict[tuple[str, int | None], _FPState] = {}
        unmodeled_by_reg: dict[tuple[str, int | None], str] = {}
        unmodeled_ops: list[str] = []
        fp_trace: list[dict[str, Any]] = []

        def _fp_input_state_for_tok(tok: str, env_c: dict[str, dict[str, Any]], in_dt: str, opcode: str) -> tuple[_FPState, str | None]:
            t = tok.strip()
            fv = _decode_ptx_float_literal(t)
            if fv is not None:
                if not math.isfinite(fv):
                    return _fp_invalid(in_dt, f"non-finite FP literal {t!r}", may_overflow=True), None
                lit_f = Fraction(fv)
                if abs(lit_f) > Fraction(_FP_FORMAT_PARAMS[in_dt]["max_val"]):
                    return _fp_invalid(in_dt, f"FP literal {t!r} exceeds {in_dt} max_val", may_overflow=True, lo=fv, hi=fv), None
                ex = _fraction_is_exact_in_dtype(lit_f, in_dt)
                return _FPState(fv, fv, 0.0, 0.0, in_dt, exact_point=ex, exact_frac=lit_f if ex else None), None
            rv = env_c.get(t)
            d_id = rv.get("def_id") if rv else None
            if (t, d_id) in unmodeled_by_reg:
                return _fp_invalid(in_dt, f"depends on unmodeled FP op '{unmodeled_by_reg[(t, d_id)]}'"), unmodeled_by_reg[(t, d_id)]
            prev_st = fp_state_by_reg.get((t, d_id))
            if prev_st is not None:
                return prev_st, None
            # Check for CFG join of multiple FP defs (`d_id is None` on an FP register!)
            if rv is not None and d_id is None and t in fp_reg_names:
                return _fp_invalid(in_dt, f"unresolved CFG join on FP register '{t}'"), f"cfg_join:{t}"
            if rv is not None:
                v_fp = _eval_fp_operand_val(t, env_c, known_shared, opcode)
                if v_fp.get("const_float") is not None:
                    cf = float(v_fp["const_float"])
                    if not math.isfinite(cf):
                        return _fp_invalid(in_dt, f"non-finite constant in {t}", may_overflow=True), None
                    lit_f = Fraction(cf)
                    if abs(lit_f) > Fraction(_FP_FORMAT_PARAMS[in_dt]["max_val"]):
                        return _fp_invalid(in_dt, f"constant in {t} exceeds {in_dt} max_val", may_overflow=True, lo=cf, hi=cf), None
                    ex = _fraction_is_exact_in_dtype(lit_f, in_dt)
                    return _FPState(cf, cf, 0.0, 0.0, in_dt, exact_point=ex, exact_frac=lit_f if ex else None), None
            return _FPState(-input_bound, input_bound, 0.0, 0.0, in_dt), None

        for ins in ordered_slice:
            fp_k, dst_dt, src_dt, op_ftz, op_rm = _ptx_op_to_fp_kind(ins)
            dst_r_list = _extract_dst_regs(ins, known_shared)
            if fp_k is None:
                unmodeled_ops.append(ins["opcode"])
                for d in dst_r_list:
                    unmodeled_by_reg[(d, ins["idx"])] = ins["opcode"]
                continue

            env_c = ins_env_in.get(ins["idx"], {})
            val_ops = ins["operands"][1:3] if fp_k == "selp" else ins["operands"][1:]
            in_sts: list[_FPState] = []
            dep_unmod: str | None = None
            for tok in val_ops:
                st_in, u_tag = _fp_input_state_for_tok(tok, env_c, src_dt, ins["opcode"])
                if u_tag is not None and dep_unmod is None:
                    dep_unmod = u_tag
                in_sts.append(st_in)

            if dep_unmod is not None:
                for d in dst_r_list:
                    unmodeled_by_reg[(d, ins["idx"])] = dep_unmod
                continue

            if fp_k == "mov":
                out_st = in_sts[0] if in_sts else _FPState(-input_bound, input_bound, 0.0, 0.0, dst_dt)
            elif fp_k == "selp":
                if len(in_sts) >= 2:
                    out_st = _join_selp_fp_states(in_sts[0], in_sts[1], dst_dt)
                else:
                    out_st = in_sts[0] if in_sts else _FPState(-input_bound, input_bound, 0.0, 0.0, dst_dt)
            else:
                try:
                    out_st = _fp_step_op(fp_k, in_sts, dst_dt, ftz=op_ftz, round_mode=op_rm)
                except ValueError:
                    unmodeled_ops.append(ins["opcode"])
                    for d in dst_r_list:
                        unmodeled_by_reg[(d, ins["idx"])] = ins["opcode"]
                    continue

            for d in dst_r_list:
                fp_state_by_reg[(d, ins["idx"])] = out_st
            fp_trace.append({
                "step": f"fp_{ins['idx']}:{fp_k}",
                "line": ins["line"],
                "dtype": out_st.dtype,
                "round_mode": op_rm,
                "lo": out_st.lo,
                "hi": out_st.hi,
                "atol": out_st.atol,
                "rtol": out_st.rtol,
                "domain_valid": out_st.domain_valid,
                "may_overflow": out_st.may_overflow,
            })

            if fp_k not in ("mov", "selp") and (not out_st.domain_valid or out_st.may_overflow):
                f_code = "PTX-FP-OVERFLOW" if out_st.may_overflow and "zero" not in str(out_st.domain_issue) else "PTX-FP-DOMAIN"
                _add_finding(
                    f_code, "fp_domain_overflow", "high", ins["line"],
                    f"FP operation '{ins['opcode']}' has invalid domain or overflow: {out_st.domain_issue}.",
                    instr_idx=ins["idx"], detail_key=f"fp_inv:{ins['idx']}", reference="arXiv:2612.05654 §4.4",
                )

        # Evaluate EVERY observable FP output independently (INCLUDING multi-def joined FP stores! #72 #1, #73 #1)
        out_evals: list[dict[str, Any]] = []
        for out_ins in output_fp_insns:
            d_list = _extract_dst_regs(out_ins, known_shared)
            d_key = (d_list[0], out_ins["idx"]) if d_list else ("", out_ins["idx"])
            u_reason = unmodeled_by_reg.get(d_key)
            o_st = fp_state_by_reg.get(d_key)
            if u_reason is not None or o_st is None or slice_truncated:
                o_within: bool | None = False if spec_tol is not None else None
                o_margin: float | None = None
                o_status: str | None = "unproved" if spec_tol is not None else None
                if spec_tol is not None:
                    analysis_complete = False
                out_evals.append({
                    "ins": out_ins,
                    "state": o_st,
                    "unmodeled": u_reason or ("slice_truncated" if slice_truncated else "unresolved"),
                    "within_tol": o_within,
                    "tol_margin": o_margin,
                    "tol_status": o_status,
                })
            else:
                o_within, o_margin, o_status = _evaluate_spec_tol_detail(o_st, spec_tol, input_bound)
                out_evals.append({
                    "ins": out_ins,
                    "state": o_st,
                    "unmodeled": None,
                    "within_tol": o_within,
                    "tol_margin": o_margin,
                    "tol_status": o_status,
                })

        for st_ins, st_reg in unresolved_fp_stores:
            analysis_complete = False
            st_op_toks = st_ins["opcode"].lower().split(".")
            st_dt = next((fp_type_map[t] for t in reversed(st_op_toks) if t in fp_type_map), "fp32")
            unres_st = _fp_invalid(st_dt, f"unresolved CFG join on stored FP register '{st_reg}'")
            unmodeled_ops.append(f"cfg_join_store:{st_reg}")
            out_evals.append({
                "ins": st_ins,
                "state": unres_st,
                "unmodeled": f"cfg_join_store:{st_reg}",
                "within_tol": False if spec_tol is not None else None,
                "tol_margin": None,
                "tol_status": "unproved" if spec_tol is not None else None,
            })
            if spec_tol is None:
                _add_finding(
                    "PTX-FP-JOIN-UNPROVED", "fp_tolerance", "medium", st_ins["line"],
                    f"Stored FP register '{st_reg}' at line {st_ins['line']} merges multiple reaching definitions across CFG branches; FP output bound is unproved.",
                    instr_idx=st_ins["idx"], detail_key=f"fp_join:{st_ins['idx']}:{st_reg}", reference="arXiv:2612.05654 §4.4",
                )

        # Emit PTX-FP-TOL for EVERY failing observable output & pick representative worst output
        failing_evals = [oe for oe in out_evals if oe["within_tol"] is False]
        for foe in failing_evals:
            f_ins = foe["ins"]
            f_st = foe["state"]
            assert spec_tol is not None
            if foe["unmodeled"]:
                msg = (
                    f"Kernel FP output at line {f_ins['line']} depends on unmodeled/unresolved FP operation "
                    f"'{foe['unmodeled']}' and cannot be proved within spec_tol ({spec_tol['mode']}; tol_status=unproved)."
                )
            else:
                msg = (
                    f"Kernel FP output at line {f_ins['line']} could not be proved within spec_tol "
                    f"({spec_tol['mode']}; tol_status={foe['tol_status']}, atol={f_st.atol if f_st else None}, rtol={f_st.rtol if f_st else None})."
                )
            _add_finding(
                "PTX-FP-TOL", "fp_tolerance", "high", f_ins["line"], msg,
                instr_idx=f_ins["idx"], detail_key=f"fp_tol:{f_ins['idx']}", counterexample=None, reference="arXiv:2612.05654 §4.4 Table 3",
            )

        if failing_evals:
            # Prefer refuted > domain_invalid > unproved as representative report
            failing_evals.sort(key=lambda e: (0 if e["tol_status"] == "refuted" else (1 if (e["state"] and not e["state"].domain_valid) else 2)))
            rep = failing_evals[0]
        else:
            valid_evals = [oe for oe in out_evals if oe["state"] is not None]
            if valid_evals:
                valid_evals.sort(
                    key=lambda e: (
                        0 if not e["state"].domain_valid else 1,
                        -float(_fp_input_err_envelope(e["state"]) or 0.0),
                    )
                )
                rep = valid_evals[0]
            else:
                rep = out_evals[0]

        rep_st: _FPState | None = rep["state"]
        agg_within: bool | None = (False if failing_evals else (True if spec_tol is not None else None))
        agg_status: str | None = (rep["tol_status"] if failing_evals else ("proved" if spec_tol is not None else None))
        agg_margin: float | None = rep["tol_margin"] if (failing_evals or len(out_evals) == 1) else (
            min((oe["tol_margin"] for oe in out_evals if oe["tol_margin"] is not None), default=None)
        )
        max_err = _fp_input_err_envelope(rep_st) if rep_st is not None else None
        fp_bound_report = {
            "dtype": rep_st.dtype if rep_st is not None else "fp32",
            "input_bound": input_bound,
            "domain_valid": bool(rep_st.domain_valid) if rep_st is not None else False,
            "may_overflow": bool(rep_st.may_overflow) if rep_st is not None else False,
            "domain_issue": rep_st.domain_issue if rep_st is not None else (f"unmodeled: {rep['unmodeled']}" if rep["unmodeled"] else None),
            "lo": rep_st.lo if rep_st is not None else None,
            "hi": rep_st.hi if rep_st is not None else None,
            "atol": rep_st.atol if rep_st is not None else None,
            "rtol": rep_st.rtol if rep_st is not None else None,
            "max_total_error": max_err,
            "spec_tol": spec_tol,
            "within_tol": agg_within,
            "tol_status": agg_status,
            "tol_margin": agg_margin,
            "n_outputs_checked": len(out_evals),
            "unmodeled_ops": sorted(set(unmodeled_ops)),
            "slice_truncated": slice_truncated,
            "trace": fp_trace,
        }

    kernel_summary = {
        "name": kname,
        "line": kernel["line"],
        "maxntid": maxntid,
        "n_instructions": len(insns),
        "n_blocks": len(blocks),
        "n_loops": len(loops),
        "analysis_complete": analysis_complete,
        "budget_exhausted": budget_exhausted,
        "hb_graph": {
            "nodes": n_hb,
            "po_edges": len(po_edges),
            "hb_edges": len(hb_edges),
            "acyclic": acyclic,
            "node_ranks": node_ranks,
        },
        "exempted_unordered_patterns": exempted_patterns,
        "loop_invariants": loop_invariants,
        "fp_error_bound": fp_bound_report,
    }
    return kernel_summary, findings, solver_used


def verify_ptx_kernel(
    ptx_source: str | Path,
    *,
    arch: str | None = None,
    spec_tol: dict[str, Any] | None = None,
    max_dim: int = 131072,
    use_z3: bool = True,
    input_bound: float = 6.0,
) -> dict[str, Any]:
    """Audit PTX source or `.ptx` file across synchronization/race/deadlock, Z3 integer/loop/TMA, FP error, and loop invariants."""
    norm_arch = _normalize_arch(arch)
    md = _validate_positive_int(max_dim, "max_dim")
    in_bnd = _validate_input_bound(input_bound, "input_bound", allow_zero=False)
    if not isinstance(use_z3, bool):
        raise ValueError(f"use_z3 must be a bool, got {use_z3!r}")
    norm_tol = _validate_spec_tol(spec_tol)

    parsed = parse_ptx_kernels(ptx_source)
    parse_errors = list(parsed.get("parse_errors", []))
    target_arch = norm_arch or (parsed["target"] or "sm_90a")

    all_findings: list[dict[str, Any]] = []
    kernel_summaries: list[dict[str, Any]] = []
    solver_backend = "z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback"

    for pe in parse_errors:
        all_findings.append({
            "code": str(pe.get("code", "PTX-PARSE-ERROR")),
            "category": "parse_error",
            "severity": "high",
            "kernel": str(pe.get("kernel", "<module>")),
            "line": int(pe.get("line", 1)),
            "instr_idx": -1,
            "message": str(pe.get("message", "PTX parse error")),
            "counterexample": None,
            "reference": "PTX ISA",
        })

    if parsed["n_kernels"] == 0:
        all_findings.append({
            "code": "PTX-PARSE-NO-ENTRY",
            "category": "parse_error",
            "severity": "high",
            "kernel": "<module>",
            "line": 1,
            "instr_idx": -1,
            "message": "No PTX `.entry` kernel definitions were found.",
            "counterexample": None,
            "reference": "PTX ISA",
        })

    # Still analyze every successfully parsed kernel for diagnostics even if another entry was truncated! (#51 #2)
    for k in parsed["kernels"]:
        ksum, kfind, ksolv = _analyze_ptx_kernel(
            k,
            parsed["shared_globals"],
            arch=target_arch,
            spec_tol=norm_tol,
            max_dim=md,
            use_z3=use_z3,
            input_bound=in_bnd,
        )
        kernel_summaries.append(ksum)
        all_findings.extend(kfind)
        if ksolv == "z3":
            solver_backend = "z3"

    n_high = sum(1 for f in all_findings if f["severity"] == "high")
    n_med = sum(1 for f in all_findings if f["severity"] == "medium")
    n_low = sum(1 for f in all_findings if f["severity"] == "low")
    # True ONLY when an actual Z3 solver produced a witness (NEVER static_fallback! MATH-13)
    has_z3_ce = any(
        isinstance(f.get("counterexample"), dict) and f["counterexample"].get("solver") == "z3"
        for f in all_findings
    )
    all_complete = all(ks.get("analysis_complete", True) for ks in kernel_summaries)
    any_budget_exhausted = any(ks.get("budget_exhausted", False) for ks in kernel_summaries)

    if parse_errors or parsed["n_kernels"] == 0:
        status = "parse_error"
        ok = False
    elif n_high > 0:
        status = "fail"
        ok = False
    elif not all_complete:
        status = "inconclusive"
        ok = False
    elif n_med > 0:
        status = "warn"
        ok = True
    else:
        status = "pass"
        ok = True

    return _ensure_json_finite({
        "status": status,
        "ok": ok,
        "target_arch": target_arch,
        "solver_backend": solver_backend,
        "analysis_complete": bool(all_complete and not parse_errors and parsed["n_kernels"] > 0),
        "budget_exhausted": bool(any_budget_exhausted),
        "kernels": kernel_summaries,
        "findings": all_findings,
        "summary": {
            "n_kernels": len(kernel_summaries),
            "n_high": n_high,
            "n_medium": n_med,
            "n_low": n_low,
            "has_z3_counterexample": has_z3_ce,
        },
        "scope_note": SCOPE_NOTE,
    })


# ---------------------------------------------------------------------------
# Triton AST Symbolic Verifier (Sequential Program-Order SSA, MATH-07/11/12/14/15)
# ---------------------------------------------------------------------------


def _ast_const_int(node: ast.AST, env: dict[str, dict[str, Any]], meta: dict[str, int]) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _ast_const_int(node.operand, env, meta)
        return -inner if inner is not None else None
    if isinstance(node, ast.Name):
        if node.id in env and env[node.id].get("const_int") is not None:
            return int(env[node.id]["const_int"])
        if node.id in meta:
            return int(meta[node.id])
    return None


def _ast_is_neginf_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        op = node.operand
        if isinstance(op, ast.Call) and isinstance(op.func, ast.Name) and op.func.id == "float" and len(op.args) == 1:
            a0 = op.args[0]
            if isinstance(a0, ast.Constant) and isinstance(a0.value, str) and a0.value.strip().lower() == "inf":
                return True
        if isinstance(op, ast.Attribute) and op.attr == "inf":
            return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float" and len(node.args) == 1:
        a0 = node.args[0]
        if isinstance(a0, ast.Constant) and isinstance(a0.value, str) and a0.value.strip().lower() == "-inf":
            return True
    return False


def _ast_call_name(node: ast.Call) -> str:
    fn = node.func
    if isinstance(fn, ast.Attribute):
        return fn.attr
    if isinstance(fn, ast.Name):
        return fn.id
    return ""


def _ast_is_int64_dtype_arg(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute) and node.attr in ("int64", "uint64"):
        return True
    if isinstance(node, ast.Name) and node.id in ("int64", "uint64"):
        return True
    return False


def _ast_is_int32_dtype_arg(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute) and node.attr in ("int32", "uint32", "int16", "uint16", "int8", "uint8"):
        return True
    if isinstance(node, ast.Name) and node.id in ("int32", "uint32", "int16", "uint16", "int8", "uint8"):
        return True
    return False


def _ast_names_in(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _ast_fp_dtype_arg(node: ast.AST) -> str | None:
    """Decode explicit Triton/PyTorch FP dtype argument in `.to(...)` / `tl.cast(...)` (#72 #3, #73 #4)."""
    raw: str | None = None
    if isinstance(node, ast.Attribute):
        raw = node.attr
    elif isinstance(node, ast.Name):
        raw = node.id
    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
        raw = node.value
    if not raw:
        return None
    low = raw.strip().lower()
    mapping = {
        "float16": "fp16",
        "fp16": "fp16",
        "half": "fp16",
        "bfloat16": "bf16",
        "bf16": "bf16",
        "float32": "fp32",
        "fp32": "fp32",
        "float": "fp32",
        "float64": "fp64",
        "fp64": "fp64",
        "double": "fp64",
        "float8e4nv": "fp8_e4m3",
        "float8e4b15": "fp8_e4m3",
        "float8_e4m3fn": "fp8_e4m3",
        "fp8_e4m3": "fp8_e4m3",
        "fp8": "fp8_e4m3",
        "float8e5": "fp8_e5m2",
        "float8_e5m2": "fp8_e5m2",
        "fp8_e5m2": "fp8_e5m2",
    }
    return mapping.get(low)


def _ast_pointer_elem_dtype(node: ast.AST | None) -> tuple[str | None, bool]:
    """Decode `tl.pointer_type(T)` / `pointer_type(T)`. Returns `(fp_dtype_or_None, is_pointer_type_call)` (#83 #7, #84 #4)."""
    if not isinstance(node, ast.Call):
        return None, False
    cn = _ast_call_name(node)
    if cn != "pointer_type":
        return None, False
    arg0 = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg in ("element_ty", "dtype", "ty")), None)
    if arg0 is None:
        return None, True
    return _ast_fp_dtype_arg(arg0), True


def _resolve_ptr_elem_dtype(
    ptr_node: ast.AST | None,
    bindings: dict[str, int],
    ssa_defs: dict[int, dict[str, Any]],
    default_dt: str,
) -> tuple[str | None, str | None]:
    """Resolve explicit destination/source pointer element FP dtype through casts, pointer arithmetic, and SSA (#83 #7, #84 #4)."""
    if ptr_node is None:
        return None, "missing pointer argument"

    def _trace(nd: ast.AST, bmap: dict[str, int], depth: int) -> tuple[str, str | None]:
        if depth > 30:
            return "err", "pointer dtype resolution recursion limit"
        if isinstance(nd, ast.Constant):
            return "offset", None
        if isinstance(nd, ast.Name):
            vid = bmap.get(nd.id)
            if vid is not None:
                sdef = ssa_defs.get(vid)
                if sdef is None:
                    return "default", None
                if sdef.get("ambiguous"):
                    # Check if any branch/loop RHS contains an explicit pointer cast -> fail-closed if ambiguous!
                    ex_list = list(sdef.get("extra_exprs") or [])
                    if sdef.get("expr") is not None:
                        ex_list.append(sdef["expr"])
                    casts_seen: set[str] = set()
                    for ex_nd in ex_list:
                        for sub in ast.walk(ex_nd):
                            if isinstance(sub, ast.Call) and _ast_call_name(sub) in ("pointer_type", "to", "cast"):
                                k, v = _trace(sub, sdef["bindings"], depth + 1)
                                if k == "err":
                                    return "err", v
                                if k == "cast" and v is not None:
                                    casts_seen.add(v)
                    if len(casts_seen) > 1:
                        return "err", f"branch/loop-ambiguous pointer_type casts on '{nd.id}'"
                    if len(casts_seen) == 1:
                        return "err", f"branch/loop-ambiguous pointer '{nd.id}' with pointer_type cast"
                    return "default", None
                if sdef.get("expr") is not None:
                    return _trace(sdef["expr"], sdef["bindings"], depth + 1)
            return "default", None
        if isinstance(nd, ast.BinOp):
            if isinstance(nd.op, (ast.Add, ast.Sub)):
                lk, lv = _trace(nd.left, bmap, depth + 1)
                rk, rv = _trace(nd.right, bmap, depth + 1)
                if lk == "err":
                    return "err", lv
                if rk == "err":
                    return "err", rv
                if lk == "cast" and rk == "cast":
                    if lv == rv:
                        return "cast", lv
                    return "err", f"conflicting pointer element dtypes ({lv} vs {rv})"
                if lk == "cast":
                    return "cast", lv
                if rk == "cast":
                    return "cast", rv
                return "default", None
            return "offset", None
        if isinstance(nd, ast.Call):
            cn = _ast_call_name(nd)
            if cn in ("arange", "program_id", "cdiv", "full", "zeros"):
                return "offset", None
            if cn == "to" and isinstance(nd.func, ast.Attribute):
                dt_arg = nd.args[0] if nd.args else next((kw.value for kw in nd.keywords if kw.arg == "dtype"), None)
                p_dt, is_ptr_ty = _ast_pointer_elem_dtype(dt_arg)
                if is_ptr_ty:
                    if p_dt is not None:
                        return "cast", p_dt
                    return "err", "unresolved element dtype in .to(tl.pointer_type(...))"
                if dt_arg is not None:
                    if _ast_is_int64_dtype_arg(dt_arg) or _ast_is_int32_dtype_arg(dt_arg):
                        # Offset cast (e.g. `pid.to(tl.int64)`) inside `base + pid.to(tl.int64)`!
                        return "offset", None
                    return "err", "unresolved .to(...) cast on pointer expression"
                return "err", "missing dtype in .to(...) on pointer expression"
            if cn == "cast":
                dt_arg = nd.args[1] if len(nd.args) >= 2 else next((kw.value for kw in nd.keywords if kw.arg == "dtype"), None)
                p_dt, is_ptr_ty = _ast_pointer_elem_dtype(dt_arg)
                if is_ptr_ty:
                    if p_dt is not None:
                        return "cast", p_dt
                    return "err", "unresolved element dtype in tl.cast(..., tl.pointer_type(...))"
                if dt_arg is not None and (_ast_is_int64_dtype_arg(dt_arg) or _ast_is_int32_dtype_arg(dt_arg)):
                    return "offset", None
                return "err", "unresolved tl.cast(...) on pointer expression"
            if cn == "make_block_ptr":
                base_arg = nd.args[0] if nd.args else next((kw.value for kw in nd.keywords if kw.arg == "base"), None)
                return _trace(base_arg, bmap, depth + 1) if base_arg is not None else ("default", None)
            if cn == "advance" and nd.args:
                return _trace(nd.args[0], bmap, depth + 1)
            return "default", None
        return "default", None

    kind, val = _trace(ptr_node, bindings, 0)
    if kind == "err":
        return None, val or "unresolved pointer element dtype"
    if kind == "cast" and val is not None:
        return val, None
    return default_dt, None


def _extract_triton_ast_unwrapped(kernel_obj: Any) -> tuple[Any, dict[str, Any], ast.FunctionDef | None, str | None]:
    """Unwrap Triton kernel wrapper chain and extract AST strictly from the unwrapped kernel (#72 #6, #84 #9)."""
    from .auto_custom import _unwrap_triton_jit

    jf, meta_defaults = _unwrap_triton_jit(kernel_obj)
    fn_def: ast.FunctionDef | None = None
    raw_src: str | None = None

    inner_fn = getattr(jf, "fn", None)
    if inspect.isfunction(inner_fn):
        try:
            raw_src = inspect.getsource(inner_fn)
        except (OSError, TypeError):
            raw_src = None
        if raw_src is None:
            inner_src = getattr(inner_fn, "_src", None)
            if isinstance(inner_src, str) and inner_src.strip():
                raw_src = inner_src
            else:
                # Only trust outer `jf.src` when `jf` is a genuine Triton JITFunction wrapper,
                # NEVER an arbitrary wrapper's `_src` merely sharing `inner_fn.__name__`! (#84 #9)
                is_real_triton_jit = (
                    type(jf).__module__.startswith("triton.")
                    and hasattr(jf, "signature")
                    and isinstance(getattr(jf, "src", None), str)
                )
                if is_real_triton_jit:
                    cand_src = getattr(jf, "src")
                    if cand_src.strip():
                        try:
                            cand_tree = ast.parse(textwrap.dedent(cand_src))
                            cand_fn = next((n for n in cand_tree.body if isinstance(n, ast.FunctionDef)), None)
                            if cand_fn is not None and cand_fn.name == inner_fn.__name__:
                                fn_def = cand_fn
                        except SyntaxError:
                            fn_def = None
    elif inspect.isfunction(jf):
        try:
            raw_src = inspect.getsource(jf)
        except (OSError, TypeError):
            raw_src = getattr(jf, "_src", None) if isinstance(getattr(jf, "_src", None), str) else None
    else:
        cand = getattr(jf, "_src", None)
        if isinstance(cand, str) and cand.strip():
            raw_src = cand

    if fn_def is None and isinstance(raw_src, str) and raw_src.strip():
        try:
            tree = ast.parse(textwrap.dedent(raw_src))
            fn_def = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
        except SyntaxError:
            fn_def = None

    parsed_name = fn_def.name if fn_def is not None else None
    return jf, meta_defaults, fn_def, parsed_name


def _is_valid_neginf_where_cond(
    where_call: ast.Call,
    exp_node: ast.AST,
    operand_names: set[str],
    diff_names: set[str] | None = None,
) -> bool:
    """Verify `tl.where(cond, t_val, f_val)` explicitly guards `-inf` / `NaN` and does NOT select `exp(NaN)` (MATH-15, #73 #7)."""
    if len(where_call.args) < 3:
        return False
    cond, t_val, f_val = where_call.args[0], where_call.args[1], where_call.args[2]
    if isinstance(cond, ast.Constant):
        return False
    diff_set = diff_names or set()
    cond_names = _ast_names_in(cond)
    touches_operand = bool(cond_names & operand_names)
    touches_diff = bool(cond_names & diff_set)
    if not (touches_operand or touches_diff):
        return False
    exp_in_true = any(n is exp_node for n in ast.walk(t_val))
    exp_in_false = any(n is exp_node for n in ast.walk(f_val))
    if not (exp_in_true ^ exp_in_false):
        return False

    # Require explicit proven `-inf` / `NaN` / `isfinite` guard respecting IEEE-754 NaN comparison semantics!
    if isinstance(cond, ast.Compare) and len(cond.ops) == 1 and len(cond.comparators) == 1:
        op = cond.ops[0]
        rhs_neg = _ast_is_neginf_literal(cond.comparators[0]) or _ast_is_neginf_literal(cond.left)
        if rhs_neg:
            # Comparing the DIFFERENCE `t = -inf - (-inf) = NaN` against `-inf`:
            # `NaN != -inf` is TRUE and `NaN == -inf` is FALSE -> NEITHER guards NaN! (#73 #7)
            other_side = cond.left if _ast_is_neginf_literal(cond.comparators[0]) else cond.comparators[0]
            other_names = _ast_names_in(other_side)
            if other_names & diff_set and not (other_names & operand_names):
                return False
            if not (other_names & operand_names):
                return False
            if isinstance(op, ast.Eq):
                return exp_in_false
            if isinstance(op, (ast.NotEq, ast.Gt)):
                return exp_in_true
            return False
        # Self-comparison on NaN-bearing difference (`t == t` is False for NaN; `t != t` is True for NaN)
        if isinstance(cond.left, ast.Name) and isinstance(cond.comparators[0], ast.Name):
            lid, rid = cond.left.id, cond.comparators[0].id
            if lid == rid and lid in diff_set:
                if isinstance(op, ast.Eq):
                    return exp_in_true
                if isinstance(op, ast.NotEq):
                    return exp_in_false
            # Equality of the two `-inf` operands `m_new == m_i` -> when equal (incl. -inf == -inf), fallback in `t_val`
            if isinstance(op, ast.Eq) and {lid, rid} <= operand_names and lid != rid:
                return exp_in_false
        return False

    if isinstance(cond, ast.Call):
        cn = _ast_call_name(cond)
        if cn == "isnan":
            return exp_in_false
        if cn == "isinf":
            # `isinf(NaN)` is FALSE -> `isinf(t)` does NOT guard `t = NaN`; only valid on `-inf` operands! (#73 #7)
            return exp_in_false and touches_operand
        if cn == "isfinite":
            return exp_in_true
    return False


def _lower_triton_expr_to_fp_ops(
    expr: ast.AST,
    bindings: dict[str, int],
    ssa_defs: dict[int, dict[str, Any]],
    dtype: str,
    input_bound: float,
    *,
    meta_map: dict[str, int] | None = None,
    dst_dtype: str | None = None,
    max_nodes: int = 128,
) -> tuple[list[dict[str, Any]] | None, bool, str | None]:
    """Lower a stored Triton Python AST expression using statement-ordered SSA bindings into an FP op-DAG (#72 #2/#3, #73 #4, #83 #5/#7, #84 #3–#7)."""
    ops: list[dict[str, Any]] = []
    # Each lowered slot is `(slot_name, slot_dtype, is_py_scalar)`
    vid_slots: dict[int, tuple[str, str, bool]] = {}
    param_slots: dict[str, tuple[str, str, bool]] = {}
    m_map = meta_map or {}
    _dt_rank = {"fp8_e5m2": 1, "fp8_e4m3": 1, "fp16": 2, "bf16": 2, "fp32": 3, "fp64": 4}

    def _promote_dt(d1: str, d2: str) -> str:
        return d1 if _dt_rank.get(d1, 3) >= _dt_rank.get(d2, 3) else d2

    def _emit(item: dict[str, Any], *, is_py_scalar: bool = False) -> tuple[str, str, bool]:
        if len(ops) >= max_nodes:
            raise OverflowError("DAG size limit")
        nm = f"t{len(ops)}"
        item["name"] = nm
        ops.append(item)
        return nm, str(item["dtype"]), is_py_scalar

    def _const_int_expr(nd: ast.AST, bmap: dict[str, int], depth: int = 0) -> int | None:
        if depth > 20:
            return None
        if isinstance(nd, ast.Constant) and isinstance(nd.value, int) and not isinstance(nd.value, bool):
            return int(nd.value)
        if isinstance(nd, ast.Name):
            if nd.id in m_map:
                return int(m_map[nd.id])
            vid = bmap.get(nd.id)
            if vid is not None:
                sd = ssa_defs.get(vid)
                if sd and not sd.get("ambiguous") and sd.get("expr") is not None:
                    return _const_int_expr(sd["expr"], sd["bindings"], depth + 1)
            return None
        if isinstance(nd, ast.UnaryOp) and isinstance(nd.op, ast.USub):
            iv = _const_int_expr(nd.operand, bmap, depth + 1)
            return (-iv) if iv is not None else None
        if isinstance(nd, ast.UnaryOp) and isinstance(nd.op, ast.UAdd):
            return _const_int_expr(nd.operand, bmap, depth + 1)
        if isinstance(nd, ast.BinOp):
            lv = _const_int_expr(nd.left, bmap, depth + 1)
            rv = _const_int_expr(nd.right, bmap, depth + 1)
            if lv is not None and rv is not None:
                if isinstance(nd.op, ast.Add):
                    return lv + rv
                if isinstance(nd.op, ast.Sub):
                    return lv - rv
                if isinstance(nd.op, ast.Mult):
                    return lv * rv
        return None

    def _const_bool_expr(nd: ast.AST, bmap: dict[str, int], depth: int = 0) -> bool | None:
        if depth > 20:
            return None
        if isinstance(nd, ast.Constant) and isinstance(nd.value, bool):
            return bool(nd.value)
        if isinstance(nd, ast.Name):
            vid = bmap.get(nd.id)
            if vid is not None:
                sd = ssa_defs.get(vid)
                if sd and not sd.get("ambiguous") and sd.get("expr") is not None:
                    return _const_bool_expr(sd["expr"], sd["bindings"], depth + 1)
        return None

    def _const_fp_or_nonfinite(nd: ast.AST, bmap: dict[str, int], depth: int = 0) -> tuple[str, float | None]:
        """Classify a constant `other=` argument in `tl.load`: `('none'|'finite'|'nonfinite'|'unknown', val)`."""
        if depth > 20:
            return "unknown", None
        if isinstance(nd, ast.Constant):
            if nd.value is None:
                return "none", None
            if isinstance(nd.value, (int, float)) and not isinstance(nd.value, bool):
                fv = float(nd.value)
                return ("finite", fv) if math.isfinite(fv) else ("nonfinite", None)
            return "unknown", None
        if isinstance(nd, ast.UnaryOp) and isinstance(nd.op, (ast.USub, ast.UAdd)):
            k, v = _const_fp_or_nonfinite(nd.operand, bmap, depth + 1)
            if k == "finite" and v is not None:
                return "finite", (-v if isinstance(nd.op, ast.USub) else v)
            return k, None
        if isinstance(nd, ast.Call) and _ast_call_name(nd) == "float" and len(nd.args) == 1:
            a0 = nd.args[0]
            if isinstance(a0, ast.Constant) and isinstance(a0.value, (str, int, float)) and not isinstance(a0.value, bool):
                try:
                    fv = float(a0.value)
                except ValueError:
                    return "unknown", None
                return ("finite", fv) if math.isfinite(fv) else ("nonfinite", None)
        if isinstance(nd, ast.Attribute) and nd.attr in ("inf", "nan"):
            return "nonfinite", None
        if isinstance(nd, ast.Name):
            if nd.id in m_map:
                return "finite", float(m_map[nd.id])
            vid = bmap.get(nd.id)
            if vid is not None:
                sd = ssa_defs.get(vid)
                if sd and not sd.get("ambiguous") and sd.get("expr") is not None:
                    return _const_fp_or_nonfinite(sd["expr"], sd["bindings"], depth + 1)
        return "unknown", None

    def _infer_vec_width(nd: ast.AST, bmap: dict[str, int], depth: int = 0) -> int | None:
        if depth > 25:
            return None
        if isinstance(nd, ast.Name):
            vid = bmap.get(nd.id)
            if vid is not None:
                sd = ssa_defs.get(vid)
                if sd is not None:
                    vw = sd.get("vec_width")
                    if isinstance(vw, int) and vw >= 1:
                        return vw
                    if not sd.get("ambiguous") and sd.get("expr") is not None:
                        return _infer_vec_width(sd["expr"], sd["bindings"], depth + 1)
            return None
        if isinstance(nd, ast.Call):
            cn = _ast_call_name(nd)
            if cn == "arange" and len(nd.args) >= 2:
                lo_a = _const_int_expr(nd.args[0], bmap, depth + 1)
                hi_a = _const_int_expr(nd.args[1], bmap, depth + 1)
                if lo_a is not None and hi_a is not None and hi_a >= lo_a:
                    return int(hi_a - lo_a)
                return None
            if cn == "load":
                ptr_a = nd.args[0] if nd.args else next((kw.value for kw in nd.keywords if kw.arg in ("pointer", "ptr")), None)
                return _infer_vec_width(ptr_a, bmap, depth + 1) if ptr_a is not None else None
            if cn in ("full", "zeros") and nd.args:
                sh = nd.args[0]
                if isinstance(sh, (ast.Tuple, ast.List)) and sh.elts:
                    prod = 1
                    for el in sh.elts:
                        iv = _const_int_expr(el, bmap, depth + 1)
                        if iv is None or iv < 1:
                            return None
                        prod *= iv
                    return prod
                iv = _const_int_expr(sh, bmap, depth + 1)
                return iv if (iv is not None and iv >= 1) else None
            if cn == "to" and isinstance(nd.func, ast.Attribute):
                return _infer_vec_width(nd.func.value, bmap, depth + 1)
            if cn in ("cast", "exp", "exp2", "sqrt", "rsqrt", "sin", "cos", "log", "log2") and nd.args:
                return _infer_vec_width(nd.args[0], bmap, depth + 1)
            if cn in ("maximum", "minimum") and len(nd.args) >= 2:
                w0 = _infer_vec_width(nd.args[0], bmap, depth + 1)
                w1 = _infer_vec_width(nd.args[1], bmap, depth + 1)
                return max(w for w in (w0, w1) if w is not None) if (w0 is not None or w1 is not None) else None
            return None
        if isinstance(nd, ast.UnaryOp):
            return _infer_vec_width(nd.operand, bmap, depth + 1)
        if isinstance(nd, ast.BinOp):
            w0 = _infer_vec_width(nd.left, bmap, depth + 1)
            w1 = _infer_vec_width(nd.right, bmap, depth + 1)
            if w0 is not None and w1 is not None:
                return max(w0, w1)
            return w0 if w0 is not None else w1
        return None

    def _decode_downcast_rounding(rm_node: ast.AST | None) -> str:
        if rm_node is None or (isinstance(rm_node, ast.Constant) and rm_node.value is None):
            return "rn"
        if isinstance(rm_node, ast.Constant) and isinstance(rm_node.value, str):
            r_low = rm_node.value.strip().lower()
            rm_map = {"rtne": "rn", "rn": "rn", "rtz": "rz", "rz": "rz", "rtu": "rp", "rp": "rp", "rtd": "rm", "rm": "rm"}
            if r_low in rm_map:
                return rm_map[r_low]
            raise ValueError(f"unsupported fp_downcast_rounding={rm_node.value!r}")
        raise ValueError("unresolved non-constant fp_downcast_rounding in cast/.to")

    def _align_scalar_with_tensor(
        lv: str, ldt: str, l_sc: bool, rv: str, rdt: str, r_sc: bool,
    ) -> tuple[str, str, str, bool]:
        """Apply Triton scalar-tensor promotion: Python scalar adopts tensor dtype without promoting fp32->fp64 (#84 #7)."""
        if l_sc and r_sc:
            return lv, rv, _promote_dt(ldt, rdt), True
        if l_sc and not r_sc:
            op_dt = rdt
            if ldt != op_dt:
                lv, _, _ = _emit({"op": "cvt", "args": [lv], "dtype": op_dt}, is_py_scalar=False)
            return lv, rv, op_dt, False
        if r_sc and not l_sc:
            op_dt = ldt
            if rdt != op_dt:
                rv, _, _ = _emit({"op": "cvt", "args": [rv], "dtype": op_dt}, is_py_scalar=False)
            return lv, rv, op_dt, False
        return lv, rv, _promote_dt(ldt, rdt), False

    def _lower(node: ast.AST, cur_bindings: dict[str, int], depth: int = 0) -> tuple[str, str, bool]:
        if depth > 40:
            raise ValueError("recursion limit")

        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            fv = float(node.value)
            if not math.isfinite(fv):
                raise ValueError("non-finite constant in stored expression")
            return _emit({"op": "input", "lo": fv, "hi": fv, "dtype": "fp64"}, is_py_scalar=True)

        if isinstance(node, ast.Name):
            vid = cur_bindings.get(node.id)
            if vid is not None:
                if vid in vid_slots:
                    return vid_slots[vid]
                sdef = ssa_defs.get(vid)
                if sdef is None or sdef.get("ambiguous") or sdef.get("expr") is None:
                    raise ValueError(f"branch/loop-ambiguous variable '{node.id}'")
                res = _lower(sdef["expr"], sdef["bindings"], depth + 1)
                vid_slots[vid] = res
                return res
            if node.id in m_map:
                fv = float(m_map[node.id])
                return _emit({"op": "input", "lo": fv, "hi": fv, "dtype": "fp64"}, is_py_scalar=True)
            if node.id in param_slots:
                return param_slots[node.id]
            res = _emit({"op": "input", "lo": -input_bound, "hi": input_bound, "dtype": dtype}, is_py_scalar=False)
            param_slots[node.id] = res
            return res

        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                sub_v, sub_dt, sub_sc = _lower(node.operand, cur_bindings, depth + 1)
                op_dt = sub_dt if sub_dt in ("fp16", "bf16", "fp32", "fp64") else dtype
                return _emit({"op": "sub", "args": [0.0, sub_v], "dtype": op_dt}, is_py_scalar=sub_sc)
            if isinstance(node.op, ast.UAdd):
                return _lower(node.operand, cur_bindings, depth + 1)
            raise ValueError("unsupported unary op")

        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                exp_k = _const_int_expr(node.right, cur_bindings)
                if exp_k is None or exp_k < 0 or exp_k > 16:
                    raise ValueError(f"unsupported power exponent {exp_k!r}")
                lv, ldt, l_sc = _lower(node.left, cur_bindings, depth + 1)
                op_dt = ldt if ldt in ("fp16", "bf16", "fp32", "fp64") else dtype
                if exp_k == 0:
                    return _emit({"op": "input", "lo": 1.0, "hi": 1.0, "dtype": op_dt}, is_py_scalar=l_sc)
                if exp_k == 1:
                    return lv, op_dt, l_sc
                acc_v, acc_dt, acc_sc = lv, op_dt, l_sc
                for _ in range(exp_k - 1):
                    acc_v, acc_dt, acc_sc = _emit({"op": "mul", "args": [acc_v, lv], "dtype": op_dt}, is_py_scalar=l_sc)
                return acc_v, acc_dt, acc_sc
            lv, ldt, l_sc = _lower(node.left, cur_bindings, depth + 1)
            rv, rdt, r_sc = _lower(node.right, cur_bindings, depth + 1)
            lv, rv, op_dt, res_sc = _align_scalar_with_tensor(lv, ldt, l_sc, rv, rdt, r_sc)
            if isinstance(node.op, ast.Add):
                op_nm = "add"
            elif isinstance(node.op, ast.Sub):
                op_nm = "sub"
            elif isinstance(node.op, ast.Mult):
                op_nm = "mul"
            elif isinstance(node.op, ast.Div):
                op_nm = "div"
            else:
                raise ValueError(f"unsupported binop {type(node.op).__name__}")
            return _emit({"op": op_nm, "args": [lv, rv], "dtype": op_dt}, is_py_scalar=res_sc)

        if isinstance(node, ast.Call):
            cn = _ast_call_name(node)
            if cn == "load":
                if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords):
                    raise ValueError("starred/kwargs unpacking in tl.load")
                kw_m = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
                ptr_arg = node.args[0] if len(node.args) >= 1 else (kw_m.get("pointer") or kw_m.get("ptr"))
                mask_arg = node.args[1] if len(node.args) >= 2 else kw_m.get("mask")
                other_arg = node.args[2] if len(node.args) >= 3 else kw_m.get("other")
                pad_arg = kw_m.get("padding_option")
                if pad_arg is not None and not (isinstance(pad_arg, ast.Constant) and pad_arg.value in (None, "", "zero")):
                    raise ValueError("unmodeled padding_option in tl.load")
                load_dt, ptr_err = _resolve_ptr_elem_dtype(ptr_arg, cur_bindings, ssa_defs, dtype)
                if ptr_err is not None or load_dt is None:
                    raise ValueError(ptr_err or "unresolved pointer element dtype in tl.load")
                mask_val = _const_bool_expr(mask_arg, cur_bindings) if mask_arg is not None else None
                if other_arg is not None:
                    okind, oval = _const_fp_or_nonfinite(other_arg, cur_bindings)
                    if okind == "none":
                        if mask_val is False:
                            raise ValueError("tl.load with mask=False and undefined other=None")
                        return _emit({"op": "input", "lo": -input_bound, "hi": input_bound, "dtype": load_dt}, is_py_scalar=False)
                    if mask_val is True:
                        return _emit({"op": "input", "lo": -input_bound, "hi": input_bound, "dtype": load_dt}, is_py_scalar=False)
                    if okind == "nonfinite":
                        raise ValueError("non-finite other= in masked tl.load")
                    if okind == "finite" and oval is not None:
                        if mask_val is False:
                            raw_ov, _, _ = _emit({"op": "input", "lo": oval, "hi": oval, "dtype": "fp64"}, is_py_scalar=True)
                            return _emit({"op": "cvt", "args": [raw_ov], "dtype": load_dt}, is_py_scalar=False)
                        # Runtime mask can select either loaded value in `[-input_bound, input_bound]` or `cvt(other, load_dt)` (#84 #5)
                        st_ov = _fp_apply_rounding(
                            oval, oval, 0.0, 0.0, load_dt,
                            exact_point_candidate=True, exact_frac=Fraction(oval),
                        )
                        if not st_ov.domain_valid or st_ov.may_overflow:
                            raw_ov, _, _ = _emit({"op": "input", "lo": oval, "hi": oval, "dtype": "fp64"}, is_py_scalar=True)
                            return _emit({"op": "cvt", "args": [raw_ov], "dtype": load_dt}, is_py_scalar=False)
                        lo_w = min(-input_bound, oval)
                        hi_w = max(input_bound, oval)
                        ov_err = (st_ov.atol or 0.0) + (st_ov.rtol or 0.0) * abs(oval)
                        return _emit(
                            {"op": "input", "lo": lo_w, "hi": hi_w, "atol": ov_err, "dtype": load_dt},
                            is_py_scalar=False,
                        )
                    raise ValueError("unmodeled non-constant other= in tl.load")
                if mask_val is False:
                    raise ValueError("tl.load with mask=False and missing other=")
                return _emit({"op": "input", "lo": -input_bound, "hi": input_bound, "dtype": load_dt}, is_py_scalar=False)

            if cn in ("exp", "exp2", "sqrt", "rsqrt", "sin", "cos", "log", "log2") and len(node.args) == 1:
                av, adt, a_sc = _lower(node.args[0], cur_bindings, depth + 1)
                op_dt = dtype if a_sc else adt
                mapped = "ex2_approx" if cn == "exp2" else ("lg2" if cn == "log2" else cn)
                return _emit({"op": mapped, "args": [av], "dtype": op_dt}, is_py_scalar=False)

            if cn in ("maximum", "minimum") and len(node.args) == 2:
                av, adt, a_sc = _lower(node.args[0], cur_bindings, depth + 1)
                bv, bdt, b_sc = _lower(node.args[1], cur_bindings, depth + 1)
                av, bv, op_dt, res_sc = _align_scalar_with_tensor(av, adt, a_sc, bv, bdt, b_sc)
                return _emit({"op": "max" if cn == "maximum" else "min", "args": [av, bv], "dtype": op_dt}, is_py_scalar=res_sc)

            if cn == "sum" and len(node.args) >= 1:
                # Connected `tl.sum(x, axis=...)` lowered directly into the op-DAG so outer arithmetic is NEVER dropped! (#83 #5, #84 #3)
                kw_m = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
                allowed_kw = {"axis", "keep_dims", "dtype"}
                if any(k not in allowed_kw for k in kw_m) or any(kw.arg is None for kw in node.keywords):
                    raise ValueError("unsupported keyword argument in tl.sum")
                av, adt, a_sc = _lower(node.args[0], cur_bindings, depth + 1)
                k_lanes = _infer_vec_width(node.args[0], cur_bindings)
                if k_lanes is None or k_lanes < 1:
                    raise ValueError("unresolved reduction lane count for tl.sum")
                sum_dt = adt if not a_sc else dtype
                if "dtype" in kw_m:
                    dt_ov = _ast_fp_dtype_arg(kw_m["dtype"])
                    if dt_ov is None:
                        raise ValueError("unresolved dtype= in tl.sum")
                    sum_dt = dt_ov
                elif sum_dt in ("fp16", "bf16", "fp8_e4m3", "fp8_e5m2"):
                    sum_dt = "fp32"
                if k_lanes == 1:
                    if sum_dt != adt:
                        return _emit({"op": "cvt", "args": [av], "dtype": sum_dt}, is_py_scalar=False)
                    return av, adt, False
                return _emit({"op": "sum_reduce", "args": [av], "dtype": sum_dt, "reduction_len": k_lanes}, is_py_scalar=False)

            if cn in ("max", "min") and len(node.args) >= 1:
                # 1D reduction `tl.max(x, axis=...)` / `tl.min(x, axis=...)` preserves per-element range & error enclosure
                av, adt, a_sc = _lower(node.args[0], cur_bindings, depth + 1)
                return av, (dtype if a_sc else adt), False

            if cn == "to" and isinstance(node.func, ast.Attribute):
                av, _, _ = _lower(node.func.value, cur_bindings, depth + 1)
                kw_m = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
                if any(kw.arg is None for kw in node.keywords):
                    raise ValueError("kwargs unpacking in .to(...)")
                dt_arg = node.args[0] if len(node.args) >= 1 else kw_m.get("dtype")
                rm_arg = node.args[1] if len(node.args) >= 2 else kw_m.get("fp_downcast_rounding")
                bc_arg = node.args[2] if len(node.args) >= 3 else kw_m.get("bitcast")
                if bc_arg is not None and _const_bool_expr(bc_arg, cur_bindings) is not False:
                    raise ValueError("bitcast=True in .to(...) is unmodeled")
                tgt_dt = _ast_fp_dtype_arg(dt_arg) if dt_arg is not None else None
                if tgt_dt is None:
                    raise ValueError("unresolved target FP dtype in .to(...)")
                rm = _decode_downcast_rounding(rm_arg)
                return _emit({"op": "cvt", "args": [av], "dtype": tgt_dt, "round_mode": rm}, is_py_scalar=False)

            if cn == "cast" and len(node.args) >= 2:
                av, _, _ = _lower(node.args[0], cur_bindings, depth + 1)
                kw_m = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
                if any(kw.arg is None for kw in node.keywords):
                    raise ValueError("kwargs unpacking in tl.cast(...)")
                rm_arg = node.args[2] if len(node.args) >= 3 else kw_m.get("fp_downcast_rounding")
                bc_arg = node.args[3] if len(node.args) >= 4 else kw_m.get("bitcast")
                if bc_arg is not None and _const_bool_expr(bc_arg, cur_bindings) is not False:
                    raise ValueError("bitcast=True in tl.cast(...) is unmodeled")
                tgt_dt = _ast_fp_dtype_arg(node.args[1])
                if tgt_dt is None:
                    raise ValueError("unresolved target FP dtype in tl.cast(...)")
                rm = _decode_downcast_rounding(rm_arg)
                return _emit({"op": "cvt", "args": [av], "dtype": tgt_dt, "round_mode": rm}, is_py_scalar=False)

            raise ValueError(f"unsupported call {cn!r}")

        raise ValueError(f"unsupported AST node {type(node).__name__}")

    try:
        root_v, root_dt, root_sc = _lower(expr, bindings, 0)
        # Apply implicit conversion to destination pointer element type when storing a different dtype or Python scalar (#83 #7, #84 #4)!
        if dst_dtype is not None and (root_dt != dst_dtype or root_sc):
            _emit({"op": "cvt", "args": [root_v], "dtype": dst_dtype}, is_py_scalar=False)
        return ops, True, None
    except (ValueError, OverflowError) as exc:
        return None, False, str(exc)


def _audit_triton_ast_symbolic(
    fn_def: ast.FunctionDef | None,
    kernel_name: str,
    *,
    meta: dict[str, int] | None = None,
    max_dim: int = 131072,
    use_z3: bool = True,
    grid: int | tuple[int, ...] | None = None,
) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    """Sequential program-order SSA symbolic audit of a Triton kernel AST (MATH-07/11/12/14/15)."""
    if fn_def is None:
        return [], "not_run", {"ast_available": False}

    meta_map = dict(meta or {})
    grid_axes: tuple[int, ...] | None = None
    if isinstance(grid, int) and grid > 0:
        grid_axes = (int(grid),)
    elif isinstance(grid, (tuple, list)) and grid:
        grid_axes = tuple(max(1, int(g)) for g in grid if isinstance(g, int) and not isinstance(g, bool))

    findings: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, str]] = set()
    solver_used = "z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback"
    stats: dict[str, Any] = {
        "ast_available": True,
        "has_dot": False,
        "has_exp": False,
        "has_max": False,
        "has_reduce": False,
        "has_rsqrt": False,
        "has_div": False,
        "has_atomic": False,
        "has_unknown_math": False,
        "has_loop": False,
        "store_exprs": [],
        "store_records": [],
        "ssa_defs": {},
        "var_ast_env": {},
    }

    def _add(
        code: str,
        category: str,
        severity: str,
        line: int,
        message: str,
        *,
        detail_key: str = "",
        counterexample: dict[str, Any] | None = None,
        reference: str = "arXiv:2612.05654",
    ) -> None:
        k = (code, line, detail_key)
        if k in seen_keys:
            return
        seen_keys.add(k)
        findings.append({
            "code": code,
            "category": category,
            "severity": severity,
            "kernel": kernel_name,
            "line": int(line),
            "message": message,
            "counterexample": counterexample,
            "reference": reference,
        })

    env: dict[str, dict[str, Any]] = {}
    var_ast_env: dict[str, ast.AST] = {}
    ssa_defs: dict[int, dict[str, Any]] = {}
    cur_ssa: dict[str, int] = {}
    ssa_seq = 0

    def _new_ssa(
        var_name: str,
        expr_nd: ast.AST | None,
        bind_snap: dict[str, int],
        *,
        ambiguous: bool = False,
        extra_exprs: list[ast.AST] | None = None,
        vec_width: int | None = None,
    ) -> int:
        nonlocal ssa_seq
        ssa_seq += 1
        ssa_defs[ssa_seq] = {
            "name": var_name,
            "expr": expr_nd,
            "bindings": bind_snap,
            "ambiguous": ambiguous,
            "extra_exprs": list(extra_exprs or []),
            "vec_width": vec_width,
        }
        return ssa_seq

    def _assigned_names_in(stmts: list[ast.stmt]) -> set[str]:
        out_n: set[str] = set()
        for st_n in stmts:
            for sub in ast.walk(st_n):
                if isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        if isinstance(t, ast.Name):
                            out_n.add(t.id)
                elif isinstance(sub, (ast.AnnAssign, ast.AugAssign)):
                    if isinstance(sub.target, ast.Name):
                        out_n.add(sub.target.id)
                elif isinstance(sub, ast.For) and isinstance(sub.target, ast.Name):
                    out_n.add(sub.target.id)
        return out_n

    all_args = list(fn_def.args.args)
    defaults = list(fn_def.args.defaults)
    if defaults:
        for arg, dval in zip(all_args[-len(defaults):], defaults):
            ci = _ast_const_int(dval, {}, meta_map)
            if ci is not None:
                meta_map.setdefault(arg.arg, ci)

    def _default_props() -> dict[str, Any]:
        return {
            "is_pid": False,
            "axis": None,
            "pid_lin": None,       # dict[axis, coeff] when exact affine combination of program_ids; {} = constant
            "pid_const": 0,
            "exact_range": False,  # True when `[min_bound, max_bound)` is known dense & reachable (e.g. `pid % C`)
            "is_i64": False,
            "min_bound": 0,
            "max_bound": None,
            "const_int": None,
            "const_bool": None,
            "is_neginf": False,
            "is_max_neginf": False,
            "is_neginf_diff": False,
            "neginf_diff_names": set(),
            "is_vec": False,
            "vec_width": None,
        }

    def _axis_limit(ax: int) -> int:
        if grid_axes is not None:
            return grid_axes[ax] if ax < len(grid_axes) else 1
        return max_dim

    def _bounds_from_pid_lin(pid_lin: dict[int, int], pid_const: int) -> tuple[int, int]:
        lo = int(pid_const)
        hi_incl = int(pid_const)
        for ax, coeff in pid_lin.items():
            ax_max = max(0, _axis_limit(ax) - 1)
            if coeff > 0:
                hi_incl += coeff * ax_max
            elif coeff < 0:
                lo += coeff * ax_max
        return lo, hi_incl + 1

    def _apply_pid_lin(prop: dict[str, Any], pid_lin: dict[int, int], pid_const: int) -> dict[str, Any]:
        cleaned = {int(ax): int(c) for ax, c in pid_lin.items() if int(c) != 0}
        prop["pid_lin"] = cleaned
        prop["pid_const"] = int(pid_const)
        if not cleaned:
            prop["is_pid"] = False
            prop["axis"] = None
            prop["const_int"] = int(pid_const)
            prop["min_bound"] = int(pid_const)
            prop["max_bound"] = int(pid_const) + 1
            prop["exact_range"] = True
        else:
            prop["is_pid"] = True
            prop["axis"] = next(iter(cleaned)) if len(cleaned) == 1 else None
            prop["const_int"] = None
            lo_b, hi_b = _bounds_from_pid_lin(cleaned, int(pid_const))
            prop["min_bound"] = lo_b
            prop["max_bound"] = hi_b
            prop["exact_range"] = True
        return prop

    def _merge_vec_width(lp: dict[str, Any], rp: dict[str, Any]) -> int | None:
        if lp["is_vec"] and rp["is_vec"]:
            lw, rw = lp.get("vec_width"), rp.get("vec_width")
            if isinstance(lw, int) and isinstance(rw, int):
                return max(lw, rw)
            return None
        if lp["is_vec"]:
            return lp.get("vec_width")
        if rp["is_vec"]:
            return rp.get("vec_width")
        return None

    def _check_pid_mult(lp: dict[str, Any], rp: dict[str, Any], node: ast.AST) -> None:
        nonlocal solver_used
        if not (lp["is_pid"] or rp["is_pid"]) or (lp["is_i64"] or rp["is_i64"]):
            return
        pid_p = lp if lp["is_pid"] else rp
        oth_p = rp if lp["is_pid"] else lp
        c_stride = oth_p["const_int"]
        if c_stride == 0:
            # `p * 0` is identically 0 -> NEVER fires int32 overflow! (MATH-14)
            return

        # Exact affine PID representation (`p + p`, `p - p`, `32768 - p`, `p0 + p1`) — solves directly over real grid axes! (#83 #8)
        p_lin = pid_p.get("pid_lin")
        if isinstance(p_lin, dict):
            if not p_lin:
                return
            stride_lim = max(abs(c_stride), max_dim) if c_stride is not None else min(_INT32_MAX, max_dim * max_dim)
            ax_lims = {ax: _axis_limit(ax) for ax in p_lin}
            witness, s_back = _z3_check_int32_affine_offset(
                p_lin,
                int(pid_p.get("pid_const", 0)),
                ax_lims,
                const_stride=c_stride,
                max_stride=stride_lim,
                use_z3=use_z3,
            )
            if s_back == "z3_unknown":
                _add(
                    "Z3-SOLVER-UNKNOWN", "z3_solver", "medium", getattr(node, "lineno", 1),
                    "Z3 returned 'unknown' while checking Triton affine int32 offset multiplication.",
                    detail_key="z3_unk_off",
                )
            elif witness is not None:
                solver_used = s_back
                _add(
                    "Z3-INT32-OFFSET", "z3_int32_overflow", "high", getattr(node, "lineno", 1),
                    f"Triton `tl.program_id(...) * stride` computes a 32-bit signed product without widening to `tl.int64` "
                    f"(witness pids={witness['pids']}, idx={witness['idx']}, stride={witness['stride']} -> wrapped {witness['wrapped_i32']} vs exact {witness['exact_offset_int']}).",
                    detail_key=f"mul:{getattr(node, 'col_offset', 0)}",
                    counterexample=witness,
                    reference="Liger #1570/#1659/#1692",
                )
            return

        idx_lo = int(pid_p.get("min_bound", 0))
        idx_lim = pid_p["max_bound"] if pid_p["max_bound"] is not None else max_dim
        stride_lim = max(abs(c_stride), max_dim) if c_stride is not None else min(_INT32_MAX, max_dim * max_dim)

        if not pid_p.get("exact_range", False):
            # Non-affine/unmodeled PID relation: never publish an unverified impossible witness; report inconclusive if coarse range could wrap (#83 #8)!
            w_probe, s_back = _z3_check_int32_offset(
                max_dim,
                const_stride=c_stride,
                use_z3=use_z3,
                min_idx=idx_lo,
                max_idx=idx_lim,
                max_stride=stride_lim,
            )
            if w_probe is not None or s_back == "z3_unknown":
                _add(
                    "Z3-INT32-INCONCLUSIVE", "z3_int32_overflow", "medium", getattr(node, "lineno", 1),
                    "Non-affine `tl.program_id(...)` expression could not be verified exactly for signed 32-bit overflow; widen to `tl.int64`.",
                    detail_key=f"mul_inconc:{getattr(node, 'col_offset', 0)}",
                    counterexample=None,
                    reference="Liger #1570/#1659/#1692",
                )
            return

        # Dense reachable non-affine range (e.g. `pid % C` or `pid & mask`)
        witness, s_back = _z3_check_int32_offset(
            max_dim,
            const_stride=c_stride,
            use_z3=use_z3,
            min_idx=idx_lo,
            max_idx=idx_lim,
            max_stride=stride_lim,
        )
        if s_back == "z3_unknown":
            _add(
                "Z3-SOLVER-UNKNOWN", "z3_solver", "medium", getattr(node, "lineno", 1),
                "Z3 returned 'unknown' while checking Triton int32 offset multiplication.",
                detail_key="z3_unk_off",
            )
        elif witness is not None:
            solver_used = s_back
            _add(
                "Z3-INT32-OFFSET", "z3_int32_overflow", "high", getattr(node, "lineno", 1),
                f"Triton `tl.program_id(...) * stride` computes a 32-bit signed product without widening to `tl.int64` "
                f"(witness idx={witness['idx']}, stride={witness['stride']} -> wrapped {witness['wrapped_i32']} vs exact {witness['exact_offset_int']}).",
                detail_key=f"mul:{getattr(node, 'col_offset', 0)}",
                counterexample=witness,
                reference="Liger #1570/#1659/#1692",
            )

    def _eval_expr(node: ast.AST, where_stack: list[ast.Call]) -> dict[str, Any]:
        nonlocal solver_used

        if isinstance(node, ast.Constant):
            p = _default_props()
            if isinstance(node.value, bool):
                p["const_bool"] = bool(node.value)
            elif isinstance(node.value, int):
                _apply_pid_lin(p, {}, int(node.value))
            return p

        if isinstance(node, ast.Name):
            if node.id in env:
                d = dict(env[node.id])
                d["neginf_diff_names"] = set(d.get("neginf_diff_names", set()))
                if isinstance(d.get("pid_lin"), dict):
                    d["pid_lin"] = dict(d["pid_lin"])
                return d
            p = _default_props()
            if node.id in meta_map:
                _apply_pid_lin(p, {}, int(meta_map[node.id]))
            return p

        if isinstance(node, ast.UnaryOp):
            inner = _eval_expr(node.operand, where_stack)
            if _ast_is_neginf_literal(node):
                p = _default_props()
                p["is_neginf"] = True
                return p
            if isinstance(node.op, ast.USub):
                if isinstance(inner.get("pid_lin"), dict):
                    _apply_pid_lin(
                        inner,
                        {ax: -c for ax, c in inner["pid_lin"].items()},
                        -int(inner.get("pid_const", 0)),
                    )
                elif inner["const_int"] is not None:
                    v_neg = -inner["const_int"]
                    inner["const_int"] = v_neg
                    inner["min_bound"] = v_neg
                    inner["max_bound"] = v_neg + 1
                elif inner["is_pid"]:
                    old_lo = int(inner.get("min_bound", 0))
                    old_hi = int(inner["max_bound"]) if inner["max_bound"] is not None else max_dim
                    inner["min_bound"] = -(old_hi - 1)
                    inner["max_bound"] = -old_lo + 1
            return inner

        if isinstance(node, ast.BinOp):
            lp = _eval_expr(node.left, where_stack)
            rp = _eval_expr(node.right, where_stack)
            out = _default_props()
            out["is_vec"] = bool(lp["is_vec"] or rp["is_vec"])
            out["vec_width"] = _merge_vec_width(lp, rp)
            out["is_i64"] = bool(lp["is_i64"] or rp["is_i64"])

            if isinstance(node.op, ast.Div):
                stats["has_div"] = True

            if isinstance(node.op, ast.Mod):
                c_mod = rp["const_int"]
                out["is_pid"] = lp["is_pid"]
                out["axis"] = lp["axis"]
                out["min_bound"] = 0
                out["pid_lin"] = None
                if c_mod is not None and c_mod > 0:
                    out["max_bound"] = c_mod
                    if lp["max_bound"] is not None:
                        out["max_bound"] = min(lp["max_bound"], c_mod)
                    out["exact_range"] = bool(isinstance(lp.get("pid_lin"), dict) and len(lp["pid_lin"]) == 1 and next(iter(lp["pid_lin"].values())) == 1 and lp.get("pid_const", 0) == 0)
                else:
                    out["max_bound"] = lp["max_bound"]
                return out

            if isinstance(node.op, ast.BitAnd):
                c_mask = rp["const_int"] if rp["const_int"] is not None else lp["const_int"]
                src_p = lp if rp["const_int"] is not None else rp
                out["is_pid"] = bool(lp["is_pid"] or rp["is_pid"])
                out["min_bound"] = 0
                out["pid_lin"] = None
                if c_mask is not None and c_mask >= 0:
                    out["max_bound"] = c_mask + 1
                    is_pow2_mask = (c_mask & (c_mask + 1)) == 0
                    if is_pow2_mask and isinstance(src_p.get("pid_lin"), dict) and len(src_p["pid_lin"]) == 1 and next(iter(src_p["pid_lin"].values())) == 1 and src_p.get("pid_const", 0) == 0:
                        out["max_bound"] = min(src_p["max_bound"] or (c_mask + 1), c_mask + 1)
                        out["exact_range"] = True
                return out

            if isinstance(node.op, ast.Mult):
                _check_pid_mult(lp, rp, node)
                if isinstance(lp.get("pid_lin"), dict) and rp["const_int"] is not None:
                    c_m = int(rp["const_int"])
                    _apply_pid_lin(out, {ax: c * c_m for ax, c in lp["pid_lin"].items()}, int(lp.get("pid_const", 0)) * c_m)
                elif isinstance(rp.get("pid_lin"), dict) and lp["const_int"] is not None:
                    c_m = int(lp["const_int"])
                    _apply_pid_lin(out, {ax: c * c_m for ax, c in rp["pid_lin"].items()}, int(rp.get("pid_const", 0)) * c_m)
                else:
                    if lp["const_int"] is not None and rp["const_int"] is not None:
                        _apply_pid_lin(out, {}, lp["const_int"] * rp["const_int"])
                    else:
                        out["is_pid"] = bool(lp["is_pid"] or rp["is_pid"])
                        out["pid_lin"] = None
                        out["exact_range"] = False
                return out

            if isinstance(node.op, (ast.Add, ast.Sub)):
                if isinstance(node.op, ast.Sub) and (lp["is_neginf"] or lp["is_max_neginf"]) and (rp["is_neginf"] or rp["is_max_neginf"]):
                    # Track `-inf - (-inf)` risk through local variables like `t = m - n`! (MATH-15)
                    out["is_neginf_diff"] = True
                    out["neginf_diff_names"] = _ast_names_in(node.left) | _ast_names_in(node.right)
                # Exact affine combination of PIDs & constants: handles `p + p`, `p - p` (= 0!), `32768 - p`, `p0 + p1` (#83 #8)!
                if isinstance(lp.get("pid_lin"), dict) and isinstance(rp.get("pid_lin"), dict):
                    sgn = 1 if isinstance(node.op, ast.Add) else -1
                    merged_lin: dict[int, int] = dict(lp["pid_lin"])
                    for ax, c in rp["pid_lin"].items():
                        merged_lin[ax] = merged_lin.get(ax, 0) + sgn * c
                    merged_c = int(lp.get("pid_const", 0)) + sgn * int(rp.get("pid_const", 0))
                    _apply_pid_lin(out, merged_lin, merged_c)
                    return out
                if lp["const_int"] is not None and rp["const_int"] is not None:
                    cv = (lp["const_int"] + rp["const_int"]) if isinstance(node.op, ast.Add) else (lp["const_int"] - rp["const_int"])
                    _apply_pid_lin(out, {}, cv)
                    return out
                out["is_pid"] = bool(lp["is_pid"] or rp["is_pid"])
                out["pid_lin"] = None
                out["exact_range"] = False
                if lp["is_pid"] and rp["const_int"] is not None:
                    delta = rp["const_int"] if isinstance(node.op, ast.Add) else -rp["const_int"]
                    out["min_bound"] = int(lp.get("min_bound", 0)) + delta
                    out["max_bound"] = (int(lp["max_bound"]) + delta) if lp["max_bound"] is not None else None
                    out["exact_range"] = bool(lp.get("exact_range", False))
                elif rp["is_pid"] and lp["const_int"] is not None:
                    c_left = int(lp["const_int"])
                    r_lo = int(rp.get("min_bound", 0))
                    r_hi = int(rp["max_bound"]) if rp["max_bound"] is not None else max_dim
                    if isinstance(node.op, ast.Add):
                        out["min_bound"] = r_lo + c_left
                        out["max_bound"] = (int(rp["max_bound"]) + c_left) if rp["max_bound"] is not None else None
                    else:
                        out["min_bound"] = c_left - (r_hi - 1)
                        out["max_bound"] = c_left - r_lo + 1
                    out["exact_range"] = bool(rp.get("exact_range", False))
                else:
                    out["min_bound"] = lp.get("min_bound", 0) if lp["is_pid"] else rp.get("min_bound", 0)
                    out["max_bound"] = lp["max_bound"] if lp["is_pid"] else rp["max_bound"]
                return out

            return out

        if isinstance(node, ast.Call):
            cname = _ast_call_name(node)

            if cname == "where":
                new_ws = where_stack + [node]
                arg_props = [_eval_expr(a, new_ws) for a in node.args]
                for kw in node.keywords:
                    _eval_expr(kw.value, new_ws)
                out = _default_props()
                out["is_vec"] = any(p["is_vec"] for p in arg_props)
                widths = [p["vec_width"] for p in arg_props if p["is_vec"] and isinstance(p.get("vec_width"), int)]
                if widths and all(isinstance(p.get("vec_width"), int) for p in arg_props if p["is_vec"]):
                    out["vec_width"] = max(widths)
                return out

            # Casts: evaluate inner operand FIRST, then update `is_i64` (including narrowing back to int32! MATH-14)
            if cname == "to" and isinstance(node.func, ast.Attribute):
                inner_p = _eval_expr(node.func.value, where_stack)
                for a in node.args:
                    _eval_expr(a, where_stack)
                for kw in node.keywords:
                    _eval_expr(kw.value, where_stack)
                if any(_ast_is_int64_dtype_arg(a) for a in node.args) or any(
                    kw.arg == "dtype" and _ast_is_int64_dtype_arg(kw.value) for kw in node.keywords
                ):
                    inner_p["is_i64"] = True
                elif any(_ast_is_int32_dtype_arg(a) for a in node.args) or any(
                    kw.arg == "dtype" and _ast_is_int32_dtype_arg(kw.value) for kw in node.keywords
                ):
                    inner_p["is_i64"] = False
                return inner_p

            if cname == "cast" and len(node.args) >= 2:
                inner_p = _eval_expr(node.args[0], where_stack)
                if _ast_is_int64_dtype_arg(node.args[1]):
                    inner_p["is_i64"] = True
                elif _ast_is_int32_dtype_arg(node.args[1]):
                    inner_p["is_i64"] = False
                return inner_p

            if cname == "program_id":
                axis = _ast_const_int(node.args[0], env, meta_map) if node.args else 0
                axis = axis if (axis is not None and axis >= 0) else 0
                p = _default_props()
                _apply_pid_lin(p, {axis: 1}, 0)
                return p

            if cname == "arange":
                for a in node.args:
                    _eval_expr(a, where_stack)
                p = _default_props()
                p["is_vec"] = True
                if len(node.args) >= 2:
                    lo_a = _ast_const_int(node.args[0], env, meta_map)
                    hi_a = _ast_const_int(node.args[1], env, meta_map)
                    if lo_a is not None and hi_a is not None and hi_a >= lo_a:
                        p["vec_width"] = int(hi_a - lo_a)
                return p

            if cname == "full":
                p = _default_props()
                p["is_vec"] = True
                for a in node.args:
                    ap = _eval_expr(a, where_stack)
                    if ap["is_neginf"] or _ast_is_neginf_literal(a):
                        p["is_neginf"] = True
                for kw in node.keywords:
                    kp = _eval_expr(kw.value, where_stack)
                    if kw.arg == "value" and (kp["is_neginf"] or _ast_is_neginf_literal(kw.value)):
                        p["is_neginf"] = True
                return p

            if cname == "load":
                p = _default_props()
                for a in node.args:
                    ap = _eval_expr(a, where_stack)
                    p["is_vec"] = p["is_vec"] or ap["is_vec"]
                    if ap["is_vec"] and isinstance(ap.get("vec_width"), int):
                        p["vec_width"] = ap["vec_width"]
                for kw in node.keywords:
                    kp = _eval_expr(kw.value, where_stack)
                    if kw.arg == "other" and (kp["is_neginf"] or _ast_is_neginf_literal(kw.value)):
                        p["is_neginf"] = True
                return p

            if cname in ("maximum", "max"):
                stats["has_max"] = True
                if cname == "max":
                    stats["has_reduce"] = True
                arg_ps = [_eval_expr(a, where_stack) for a in node.args]
                for kw in node.keywords:
                    _eval_expr(kw.value, where_stack)
                p = _default_props()
                p["is_vec"] = any(ap["is_vec"] for ap in arg_ps)
                if any(ap["is_neginf"] or ap["is_max_neginf"] for ap in arg_ps):
                    p["is_neginf"] = True
                    p["is_max_neginf"] = True
                return p

            if cname in ("exp", "exp2"):
                stats["has_exp"] = True
                if node.args:
                    arg0 = node.args[0]
                    ap0 = _eval_expr(arg0, where_stack)
                    if ap0["is_neginf_diff"]:
                        # Keep `-inf` operands SEPARATE from the NaN-bearing difference `t`! (#73 #7)
                        op_names = set(ap0["neginf_diff_names"])
                        diff_names = {arg0.id} if isinstance(arg0, ast.Name) else set()
                        guarded = any(
                            _is_valid_neginf_where_cond(wc, node, op_names, diff_names)
                            for wc in where_stack
                        )
                        if not guarded:
                            _add(
                                "TRITON-NAN-NEGINF", "fp_nan_hazard", "high", getattr(node, "lineno", 1),
                                f"`tl.{cname}(...)` can evaluate `-inf - (-inf) = NaN` on all-masked tiles without a valid `-inf`/`NaN` `tl.where` guard.",
                                detail_key=f"exp:{getattr(node, 'col_offset', 0)}",
                                reference="Liger Bug 2 #1660",
                            )
                return _default_props()

            if cname == "store":
                # Bind `pointer`, `value`, `mask` across BOTH positional and keyword args; NEVER drop keyword stores! (#83 #6, #84 #2)
                unresolved_store = False
                unresolved_reason: str | None = None
                ptr_node: ast.AST | None = None
                val_node: ast.AST | None = None
                mask_node: ast.AST | None = None
                if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords):
                    unresolved_store = True
                    unresolved_reason = "starred/kwargs unpacking in tl.store"
                else:
                    kw_by_name: dict[str, ast.AST] = {}
                    for kw in node.keywords:
                        if kw.arg is not None:
                            kw_by_name[kw.arg] = kw.value
                    ptr_node = node.args[0] if len(node.args) >= 1 else (kw_by_name.get("pointer") or kw_by_name.get("ptr"))
                    val_node = node.args[1] if len(node.args) >= 2 else (kw_by_name.get("value") or kw_by_name.get("val"))
                    mask_node = node.args[2] if len(node.args) >= 3 else kw_by_name.get("mask")
                    if len(node.args) >= 1 and ("pointer" in kw_by_name or "ptr" in kw_by_name):
                        unresolved_store = True
                        unresolved_reason = "duplicate pointer argument in tl.store"
                    elif len(node.args) >= 2 and ("value" in kw_by_name or "val" in kw_by_name):
                        unresolved_store = True
                        unresolved_reason = "duplicate value argument in tl.store"
                    elif ptr_node is None or val_node is None:
                        unresolved_store = True
                        unresolved_reason = "could not bind pointer/value arguments in tl.store"

                # Evaluate every argument expression exactly once while capturing `ptr_p` and `mask_p`
                ptr_p = _default_props()
                mask_p: dict[str, Any] | None = None
                for a in node.args:
                    ap = _eval_expr(a, where_stack)
                    if a is ptr_node:
                        ptr_p = ap
                    if a is mask_node:
                        mask_p = ap
                for kw in node.keywords:
                    kp = _eval_expr(kw.value, where_stack)
                    if kw.value is ptr_node:
                        ptr_p = kp
                    if kw.value is mask_node:
                        mask_p = kp

                if val_node is not None:
                    stats["store_exprs"].append(val_node)
                # Always emit one store obligation per `tl.store` call, even when argument binding failed! (#83 #6, #84 #2)
                stats["store_records"].append({
                    "ptr_expr": ptr_node,
                    "expr": val_node,
                    "bindings": dict(cur_ssa),
                    "line": getattr(node, "lineno", 1),
                    "unresolved": unresolved_store,
                    "unresolved_reason": unresolved_reason,
                })

                # Catch BOTH literal `mask=True` AND constant-True variable `m = True; tl.store(..., mask=m)`! (MATH-12)
                # Respect actual `tl.arange(lo, hi)` lane width when known so 1-lane stores don't report 127 overwritten rows! (#73 P1)
                if ptr_p["is_vec"]:
                    is_vacuous_mask = (
                        mask_node is None
                        or (isinstance(mask_node, ast.Constant) and (mask_node.value is None or bool(mask_node.value)))
                        or (mask_p is not None and mask_p.get("const_bool") is True)
                    )
                    if is_vacuous_mask:
                        if isinstance(ptr_p.get("vec_width"), int):
                            bm_guess = int(ptr_p["vec_width"])
                        else:
                            bm_guess = int(meta_map.get("BLOCK_M", meta_map.get("BLOCK_SIZE_M", meta_map.get("BLOCK_SIZE", 128))))
                        if bm_guess >= 2:
                            witness, s_back = _z3_check_unaligned_tile_overwrite(bm_guess, max_dim, use_z3=use_z3)
                            if s_back == "z3_unknown":
                                _add(
                                    "Z3-SOLVER-UNKNOWN", "z3_solver", "medium", getattr(node, "lineno", 1),
                                    "Z3 returned 'unknown' while checking unmasked Triton tile store.",
                                    detail_key="z3_unk_store",
                                )
                            elif witness is not None:
                                solver_used = s_back
                                _add(
                                    "TRITON-UNALIGNED-STORE", "z3_tma_overwrite", "high", getattr(node, "lineno", 1),
                                    f"Vector `tl.store` lacks a non-vacuous boundary `mask=`; unaligned M={witness['M']} with BLOCK_M={witness['BLOCK_M']} overwrites {witness['overwritten_rows']} row(s).",
                                    detail_key=f"store:{getattr(node, 'col_offset', 0)}",
                                    counterexample=witness,
                                    reference="DeepGEMM Bug 1",
                                )
                return _default_props()

            if cname == "dot":
                stats["has_dot"] = True
            elif cname in ("sum", "min", "argmax", "argmin"):
                stats["has_reduce"] = True
            elif cname in ("rsqrt", "sqrt"):
                stats["has_rsqrt"] = True
            elif cname in ("div", "fdiv"):
                stats["has_div"] = True
            elif cname.startswith("atomic_"):
                stats["has_atomic"] = True
            elif cname in ("sin", "cos", "log", "log2", "erf", "tanh", "sigmoid", "cdiv"):
                if cname != "cdiv":
                    stats["has_unknown_math"] = True

            if isinstance(node.func, ast.Attribute):
                _eval_expr(node.func.value, where_stack)
            for a in node.args:
                _eval_expr(a, where_stack)
            for kw in node.keywords:
                _eval_expr(kw.value, where_stack)
            return _default_props()

        p = _default_props()
        for child in ast.iter_child_nodes(node):
            cp = _eval_expr(child, where_stack)
            p["is_vec"] = p["is_vec"] or cp["is_vec"]
        return p

    def _walk_stmts(stmts: list[ast.stmt]) -> None:
        nonlocal solver_used, cur_ssa
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                rhs_p = _eval_expr(stmt.value, [])
                snap = dict(cur_ssa)
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        env[tgt.id] = dict(rhs_p)
                        var_ast_env[tgt.id] = stmt.value
                        cur_ssa[tgt.id] = _new_ssa(tgt.id, stmt.value, snap, vec_width=rhs_p.get("vec_width"))
            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    rhs_p = _eval_expr(stmt.value, [])
                    snap = dict(cur_ssa)
                    if isinstance(stmt.target, ast.Name):
                        env[stmt.target.id] = dict(rhs_p)
                        var_ast_env[stmt.target.id] = stmt.value
                        cur_ssa[stmt.target.id] = _new_ssa(stmt.target.id, stmt.value, snap, vec_width=rhs_p.get("vec_width"))
            elif isinstance(stmt, ast.AugAssign):
                rhs_p = _eval_expr(stmt.value, [])
                snap = dict(cur_ssa)
                if isinstance(stmt.target, ast.Name):
                    old_p = dict(env.get(stmt.target.id, _default_props()))
                    if isinstance(old_p.get("pid_lin"), dict):
                        old_p["pid_lin"] = dict(old_p["pid_lin"])
                    # Lower `p *= 65536` through the exact same binary-mult overflow check! (MATH-14)
                    if isinstance(stmt.op, ast.Mult):
                        _check_pid_mult(old_p, rhs_p, stmt)
                        if isinstance(old_p.get("pid_lin"), dict) and rhs_p["const_int"] is not None:
                            c_m = int(rhs_p["const_int"])
                            _apply_pid_lin(old_p, {ax: c * c_m for ax, c in old_p["pid_lin"].items()}, int(old_p.get("pid_const", 0)) * c_m)
                        else:
                            old_p["pid_lin"] = None
                            old_p["exact_range"] = False
                            old_p["const_int"] = None
                    elif isinstance(stmt.op, (ast.Add, ast.Sub)):
                        if isinstance(old_p.get("pid_lin"), dict) and isinstance(rhs_p.get("pid_lin"), dict):
                            sgn = 1 if isinstance(stmt.op, ast.Add) else -1
                            m_lin = dict(old_p["pid_lin"])
                            for ax, c in rhs_p["pid_lin"].items():
                                m_lin[ax] = m_lin.get(ax, 0) + sgn * c
                            _apply_pid_lin(old_p, m_lin, int(old_p.get("pid_const", 0)) + sgn * int(rhs_p.get("pid_const", 0)))
                        elif old_p["is_pid"] and rhs_p["const_int"] is not None:
                            delta = rhs_p["const_int"] if isinstance(stmt.op, ast.Add) else -rhs_p["const_int"]
                            old_p["min_bound"] = int(old_p.get("min_bound", 0)) + delta
                            old_p["max_bound"] = (int(old_p["max_bound"]) + delta) if old_p["max_bound"] is not None else None
                            old_p["const_int"] = None
                        else:
                            old_p["pid_lin"] = None
                            old_p["exact_range"] = False
                            old_p["const_int"] = None
                    else:
                        old_p["pid_lin"] = None
                        old_p["exact_range"] = False
                        old_p["const_int"] = None
                    old_p["is_vec"] = bool(old_p["is_vec"] or rhs_p["is_vec"])
                    old_p["vec_width"] = _merge_vec_width(old_p, rhs_p)
                    env[stmt.target.id] = old_p
                    synth_expr = ast.BinOp(
                        left=ast.Name(id=stmt.target.id, ctx=ast.Load()),
                        op=stmt.op,
                        right=stmt.value,
                    )
                    cur_ssa[stmt.target.id] = _new_ssa(stmt.target.id, synth_expr, snap, vec_width=old_p.get("vec_width"))
            elif isinstance(stmt, ast.Expr):
                _eval_expr(stmt.value, [])
            elif isinstance(stmt, ast.For):
                stats["has_loop"] = True
                if isinstance(stmt.iter, ast.Call) and _ast_call_name(stmt.iter) in ("range",):
                    r_args = stmt.iter.args
                    init_c = 0
                    bnd_c: int | None = None
                    step_c: int | None = 1
                    if len(r_args) == 1:
                        bnd_c = _ast_const_int(r_args[0], env, meta_map)
                        step_c = 1
                    elif len(r_args) == 2:
                        init_c = _ast_const_int(r_args[0], env, meta_map) or 0
                        bnd_c = _ast_const_int(r_args[1], env, meta_map)
                        step_c = 1
                    elif len(r_args) >= 3:
                        init_c = _ast_const_int(r_args[0], env, meta_map) or 0
                        bnd_c = _ast_const_int(r_args[1], env, meta_map)
                        step_c = _ast_const_int(r_args[2], env, meta_map)
                    if len(r_args) >= 3 and (step_c is None or step_c >= 2):
                        witness, s_back = _z3_check_loop_nonterm_s32(
                            step_c, bnd_c, init_const=init_c, inclusive=False, use_z3=use_z3
                        )
                        if s_back == "z3_unknown":
                            _add(
                                "Z3-SOLVER-UNKNOWN", "z3_solver", "medium", getattr(stmt, "lineno", 1),
                                "Z3 returned 'unknown' while checking Triton 32-bit range loop termination.",
                                detail_key="z3_unk_for",
                            )
                        elif witness is not None:
                            solver_used = s_back
                            _add(
                                "Z3-LOOP-NONTERM", "z3_loop_nonterm", "high", getattr(stmt, "lineno", 1),
                                f"Triton stepped loop `range({init_c}, ..., step={witness['step']})` can wrap signed int32 at i={witness['i']} -> {witness['next_i32']}; use `range(0, tl.cdiv(N, BLOCK))`.",
                                detail_key="for_range",
                                counterexample=witness,
                                reference="Liger #1573/#1731",
                            )
                loop_mod = _assigned_names_in(stmt.body + stmt.orelse)
                if isinstance(stmt.target, ast.Name):
                    loop_mod.add(stmt.target.id)
                pre_loop_ssa = dict(cur_ssa)
                # Collect loop-body RHS expressions per modified var so template matching sees connected loop ops!
                loop_rhs_by_var: dict[str, list[ast.AST]] = {vn: [] for vn in loop_mod}
                for sub_s in ast.walk(stmt):
                    if isinstance(sub_s, ast.Assign):
                        for t in sub_s.targets:
                            if isinstance(t, ast.Name) and t.id in loop_rhs_by_var:
                                loop_rhs_by_var[t.id].append(sub_s.value)
                    elif isinstance(sub_s, (ast.AnnAssign, ast.AugAssign)) and sub_s.value is not None:
                        if isinstance(sub_s.target, ast.Name) and sub_s.target.id in loop_rhs_by_var:
                            loop_rhs_by_var[sub_s.target.id].append(sub_s.value)
                for vn in sorted(loop_mod):
                    cur_ssa[vn] = _new_ssa(vn, None, pre_loop_ssa, ambiguous=True, extra_exprs=loop_rhs_by_var[vn])
                _walk_stmts(stmt.body)
                _walk_stmts(stmt.orelse)
                post_snap = dict(cur_ssa)
                for vn in sorted(loop_mod):
                    cur_ssa[vn] = _new_ssa(vn, None, post_snap, ambiguous=True, extra_exprs=loop_rhs_by_var[vn])
            elif isinstance(stmt, ast.If):
                _eval_expr(stmt.test, [])
                pre_if = dict(cur_ssa)
                cur_ssa = dict(pre_if)
                _walk_stmts(stmt.body)
                body_ssa = dict(cur_ssa)
                cur_ssa = dict(pre_if)
                _walk_stmts(stmt.orelse)
                else_ssa = dict(cur_ssa)
                merged_ssa = dict(pre_if)
                for vn in sorted(set(body_ssa) | set(else_ssa)):
                    bv = body_ssa.get(vn)
                    ev = else_ssa.get(vn)
                    if bv == ev and bv is not None:
                        merged_ssa[vn] = bv
                    else:
                        extras: list[ast.AST] = []
                        if bv is not None and ssa_defs.get(bv, {}).get("expr") is not None:
                            extras.append(ssa_defs[bv]["expr"])
                        if ev is not None and ssa_defs.get(ev, {}).get("expr") is not None:
                            extras.append(ssa_defs[ev]["expr"])
                        merged_ssa[vn] = _new_ssa(vn, None, pre_if, ambiguous=True, extra_exprs=extras)
                cur_ssa = merged_ssa
            elif isinstance(stmt, ast.While):
                stats["has_loop"] = True
                _eval_expr(stmt.test, [])
                loop_mod = _assigned_names_in(stmt.body + stmt.orelse)
                pre_w = dict(cur_ssa)
                for vn in sorted(loop_mod):
                    cur_ssa[vn] = _new_ssa(vn, None, pre_w, ambiguous=True)
                _walk_stmts(stmt.body)
                _walk_stmts(stmt.orelse)
                post_w = dict(cur_ssa)
                for vn in sorted(loop_mod):
                    cur_ssa[vn] = _new_ssa(vn, None, post_w, ambiguous=True)
            elif isinstance(stmt, ast.With):
                _walk_stmts(stmt.body)
            elif isinstance(stmt, ast.Return) and stmt.value is not None:
                _eval_expr(stmt.value, [])

    _walk_stmts(fn_def.body)
    stats["var_ast_env"] = var_ast_env
    stats["ssa_defs"] = ssa_defs
    return findings, solver_used, stats


def verify_triton_kernel(
    kernel_obj: Any,
    *,
    grid: int | tuple[int, ...] = (128,),
    block_sizes: dict[str, int] | None = None,
    dtype: str = "bf16",
    gpu: GPU | str | None = None,
    max_dim: int = 131072,
    use_z3: bool = True,
    spec_tol: dict[str, Any] | None = None,
    input_bound: float = 6.0,
) -> dict[str, Any]:
    """Symbolic safety, Z3 offset/loop/store, FP error bound, and optional compiled-PTX audit for a Triton kernel."""
    from .ecosystem import lint_triton_kernel

    dt = _normalize_fp_dtype(dtype, "dtype")
    md = _validate_positive_int(max_dim, "max_dim")
    in_bnd = _validate_input_bound(input_bound, "input_bound", allow_zero=False)
    if not isinstance(use_z3, bool):
        raise ValueError(f"use_z3 must be a bool, got {use_z3!r}")
    norm_tol = _validate_spec_tol(spec_tol)

    if isinstance(gpu, str):
        device, _ = parse_device_spec(gpu)
    else:
        device = gpu or GPU_PRESETS["rtx5090_measured"]

    # Always resolve AST strictly from the UNWRAPPED kernel `jf`, never an outer wrapper `_src`! (#72 #6)
    jf, meta_defaults, fn_def, parsed_fn_name = _extract_triton_ast_unwrapped(kernel_obj)

    kernel_name = parsed_fn_name or getattr(jf, "__name__", None) or getattr(kernel_obj, "__name__", "triton_kernel")
    meta: dict[str, int] = {str(k): int(v) for k, v in meta_defaults.items() if isinstance(v, int) and not isinstance(v, bool)}
    if block_sizes:
        meta.update({str(k): int(v) for k, v in block_sizes.items()})

    # Check if compiled PTX is attached on `.asm["ptx"]` (prefer unwrapped `jf` first)
    attached_ptx: str | None = None
    asm_obj = getattr(jf, "asm", None) or getattr(kernel_obj, "asm", None)
    if isinstance(asm_obj, dict) and isinstance(asm_obj.get("ptx"), str) and asm_obj["ptx"].strip():
        attached_ptx = asm_obj["ptx"]

    # Hard soundness gate (#51 #3, MATH-07): if BOTH AST and compiled PTX are unavailable, return parse_error!
    if fn_def is None and attached_ptx is None:
        return _ensure_json_finite({
            "status": "parse_error",
            "ok": False,
            "kernel": kernel_name,
            "device": device.name,
            "dtype": dt,
            "input_bound": in_bnd,
            "solver_backend": "not_run",
            "lint_metrics": None,
            "fp_error_bound": {
                "status": "unavailable",
                "reason": "no inspectable Triton Python AST or compiled .asm['ptx'] available",
            },
            "ptx_audit": None,
            "findings": [
                {
                    "code": "TRITON-PARSE-UNAVAILABLE",
                    "category": "parse_error",
                    "severity": "high",
                    "kernel": kernel_name,
                    "line": 1,
                    "message": f"Cannot audit target '{kernel_name}': neither Python AST source nor compiled `.asm['ptx']` is available.",
                    "counterexample": None,
                    "reference": "arXiv:2612.05654",
                }
            ],
            "summary": {
                "n_high": 1,
                "n_medium": 0,
                "n_low": 0,
                "has_z3_counterexample": False,
            },
            "scope_note": SCOPE_NOTE,
        })

    lint_rep = lint_triton_kernel(
        kernel_obj,
        grid=grid,
        block_sizes=block_sizes,
        dtype=dt,
        gpu=device,
        verify_symbolic=False,
        max_dim=md,
    )

    findings, solver_backend, ast_stats = _audit_triton_ast_symbolic(
        fn_def,
        kernel_name,
        meta=meta,
        max_dim=md,
        use_z3=use_z3,
        grid=grid,
    )

    # Audit attached `.asm["ptx"]` forwarding `input_bound` & `spec_tol` (#51 #4)
    ptx_audit: dict[str, Any] | None = None
    if attached_ptx is not None:
        ptx_audit = verify_ptx_kernel(
            attached_ptx,
            arch=device.arch if str(device.arch).startswith("sm") else None,
            spec_tol=norm_tol,
            max_dim=md,
            use_z3=use_z3,
            input_bound=in_bnd,
        )
        findings.extend(ptx_audit["findings"])
        if ptx_audit["solver_backend"] == "z3":
            solver_backend = "z3"

    # Per-store SSA op-DAG lowering & connected-producer template matching — NEVER fabricate fake `[-42, 42]`! (#72 #2/#3, #73 #4)
    fp_bound: dict[str, Any]
    if fn_def is not None:
        store_records = ast_stats.get("store_records") or []
        ssa_defs = ast_stats.get("ssa_defs") or {}
        n_atom = 4 if ast_stats["has_atomic"] else 1
        red_len = max(1, int(meta.get("BLOCK_K", meta.get("BLOCK_N", meta.get("BLOCK_M", meta.get("BLOCK_SIZE", 128))))))

        def _connected_ops_for_store(expr_nd: ast.AST, bind_map: dict[str, int]) -> dict[str, bool]:
            """Inspect ONLY the producer DAG connected to `expr_nd` (ignores dead unrelated statements like `junk = tl.sum(...)`!)."""
            flags = {
                "has_dot": False,
                "has_exp": False,
                "has_max": False,
                "has_reduce": False,
                "has_rsqrt": False,
                "has_div": False,
                "has_pow": False,
                "has_unknown_math": False,
            }
            seen_vids: set[int] = set()

            def _scan_expr(nd: ast.AST, bmap: dict[str, int], depth: int = 0) -> None:
                if depth > 40:
                    return
                for sub in ast.walk(nd):
                    if isinstance(sub, ast.BinOp):
                        if isinstance(sub.op, ast.Div):
                            flags["has_div"] = True
                        elif isinstance(sub.op, ast.Pow):
                            flags["has_pow"] = True
                    elif isinstance(sub, ast.Call):
                        cn = _ast_call_name(sub)
                        if cn == "dot":
                            flags["has_dot"] = True
                        elif cn in ("exp", "exp2"):
                            flags["has_exp"] = True
                        elif cn == "maximum":
                            flags["has_max"] = True
                        elif cn == "max":
                            flags["has_max"] = True
                            flags["has_reduce"] = True
                        elif cn in ("sum", "min", "argmax", "argmin"):
                            flags["has_reduce"] = True
                        elif cn in ("rsqrt", "sqrt"):
                            flags["has_rsqrt"] = True
                        elif cn in ("div", "fdiv"):
                            flags["has_div"] = True
                        elif cn in ("sin", "cos", "log", "log2", "erf", "tanh", "sigmoid", "where"):
                            flags["has_unknown_math"] = True
                    elif isinstance(sub, ast.Name):
                        vid = bmap.get(sub.id)
                        if vid is not None and vid not in seen_vids:
                            seen_vids.add(vid)
                            sd = ssa_defs.get(vid)
                            if sd:
                                if sd.get("expr") is not None:
                                    _scan_expr(sd["expr"], sd["bindings"], depth + 1)
                                for ex_e in sd.get("extra_exprs", []):
                                    _scan_expr(ex_e, sd["bindings"], depth + 1)

            _scan_expr(expr_nd, bind_map, 0)
            return flags

        def _unavailable_fp_bound(reason: str) -> dict[str, Any]:
            return {
                "status": "unavailable",
                "kind": "unmodeled",
                "dtype": dt,
                "accum_dtype": "fp32",
                "reduction_len": None,
                "input_bound": in_bnd,
                "approx_exp": bool(ast_stats["has_exp"]),
                "atomic_writers": n_atom,
                "permutation_invariant": None,
                "domain_valid": False,
                "may_overflow": False,
                "domain_issue": reason,
                "lo": None,
                "hi": None,
                "atol": None,
                "rtol": None,
                "max_total_error": None,
                "spec_tol": norm_tol,
                "within_tol": False if norm_tol is not None else None,
                "tol_status": "unproved" if norm_tol is not None else "not_checked",
                "tol_margin": None,
                "template_matched": False,
                "scope_note": reason,
                "trace": [],
            }

        def _is_direct_reduction_expr(expr_nd: ast.AST, bind_map: dict[str, int], depth: int = 0) -> bool:
            """Return True ONLY when `expr_nd` is a pure reduction (or loop-accumulated variable) with NO outer arithmetic (#83 #5, #84 #3)."""
            if depth > 20:
                return False
            if isinstance(expr_nd, ast.Name):
                vid = bind_map.get(expr_nd.id)
                if vid is None:
                    return False
                sd = ssa_defs.get(vid)
                if sd is None:
                    return False
                if sd.get("ambiguous"):
                    # Loop-accumulated reduction variable (no outer arithmetic on the stored name itself)
                    return True
                if sd.get("expr") is not None:
                    return _is_direct_reduction_expr(sd["expr"], sd["bindings"], depth + 1)
                return False
            if isinstance(expr_nd, ast.Call):
                return _ast_call_name(expr_nd) in ("sum", "max", "min")
            return False

        def _match_template(fl: dict[str, bool], *, expr_nd: ast.AST | None = None, bind_map: dict[str, int] | None = None) -> str | None:
            if fl.get("has_pow"):
                return None
            if fl["has_dot"] and fl["has_exp"] and fl["has_max"] and not fl["has_div"] and not fl["has_unknown_math"]:
                return "flash_attention"
            if fl["has_dot"] and not fl["has_div"] and not fl["has_unknown_math"]:
                return "gemm"
            if fl["has_exp"] and fl["has_max"] and not fl["has_div"] and not fl["has_unknown_math"]:
                return "online_softmax"
            if fl["has_rsqrt"] and fl["has_reduce"] and not fl["has_div"] and not fl["has_unknown_math"]:
                return "layernorm"
            if fl["has_reduce"] and not fl["has_div"] and not fl["has_unknown_math"]:
                # Never drop outer arithmetic (`tl.sum(x, 0) * c`) by falling back to a bare `"reduction"` template! (#83 #5, #84 #3)
                if expr_nd is not None and bind_map is not None and not _is_direct_reduction_expr(expr_nd, bind_map):
                    return None
                return "reduction"
            return None

        if store_records:
            store_results: list[dict[str, Any]] = []
            for srec in store_records:
                if srec.get("unresolved") or srec.get("expr") is None:
                    reason_u = f"Unresolved tl.store at line {srec['line']}: {srec.get('unresolved_reason') or 'missing value/pointer'}."
                    sr = _unavailable_fp_bound(reason_u)
                    sr["store_line"] = srec["line"]
                    store_results.append(sr)
                    findings.append({
                        "code": "TRITON-FP-UNPROVED",
                        "category": "fp_tolerance",
                        "severity": "high",
                        "kernel": kernel_name,
                        "line": int(srec["line"]),
                        "message": reason_u,
                        "counterexample": None,
                        "reference": "arXiv:2612.05654 §4.4",
                    })
                    continue

                dst_dt, dst_err = _resolve_ptr_elem_dtype(srec.get("ptr_expr"), srec["bindings"], ssa_defs, dt)
                if dst_err is not None or dst_dt is None:
                    op_list, ok_low, low_err = None, False, dst_err or "unresolved store pointer element dtype"
                else:
                    op_list, ok_low, low_err = _lower_triton_expr_to_fp_ops(
                        srec["expr"], srec["bindings"], ssa_defs, dt, in_bnd, meta_map=meta, dst_dtype=dst_dt,
                    )
                if ok_low and op_list:
                    sr = infer_fp_error_bound(
                        op_list,
                        dtype=dst_dt or dt,
                        accum_dtype=dst_dt or dt,
                        input_bound=in_bnd,
                        atomic_writers=n_atom,
                        spec_tol=norm_tol,
                    )
                    sr = dict(sr)
                    sr["status"] = "available"
                    sr["template_matched"] = True
                    sr["store_line"] = srec["line"]
                    store_results.append(sr)
                    if not sr["domain_valid"] or sr["may_overflow"]:
                        findings.append({
                            "code": "TRITON-FP-DOMAIN",
                            "category": "fp_domain_overflow",
                            "severity": "high",
                            "kernel": kernel_name,
                            "line": int(srec["line"]),
                            "message": f"Triton stored expression (line {srec['line']}) has invalid FP domain or overflow: {sr.get('domain_issue')}.",
                            "counterexample": None,
                            "reference": "arXiv:2612.05654 §4.4",
                        })
                    elif norm_tol is not None and sr.get("within_tol") is False:
                        findings.append({
                            "code": "TRITON-FP-TOL",
                            "category": "fp_tolerance",
                            "severity": "high",
                            "kernel": kernel_name,
                            "line": int(srec["line"]),
                            "message": f"Triton stored expression (line {srec['line']}) could not be proved within spec_tol ({norm_tol['mode']}; tol_status={sr['tol_status']}).",
                            "counterexample": None,
                            "reference": "arXiv:2612.05654 §4.4 Table 3",
                        })
                else:
                    # Explicit domain/semantic lowering blockers must NEVER fall back to a coarse template! (#83 #5/#7, #84 #3–#6)
                    err_txt = str(low_err or "")
                    block_tpl = any(tok in err_txt for tok in (
                        "non-finite", "other=", "bitcast", "fp_downcast_rounding", "pointer",
                        "padding_option", "unresolved reduction lane count", "unsupported keyword",
                    ))
                    conn_fl = _connected_ops_for_store(srec["expr"], srec["bindings"])
                    tpl = None if block_tpl else _match_template(conn_fl, expr_nd=srec["expr"], bind_map=srec["bindings"])
                    if tpl is not None and dst_dt == dt:
                        sr = infer_fp_error_bound(
                            tpl,
                            dtype=dt,
                            accum_dtype="fp32",
                            reduction_len=red_len,
                            input_bound=in_bnd,
                            approx_exp=bool(conn_fl["has_exp"]),
                            atomic_writers=n_atom,
                            spec_tol=norm_tol,
                        )
                        sr = dict(sr)
                        sr["status"] = "available"
                        sr["template_matched"] = True
                        sr["store_line"] = srec["line"]
                        store_results.append(sr)
                        if norm_tol is not None and sr.get("within_tol") is False:
                            findings.append({
                                "code": "TRITON-FP-TOL",
                                "category": "fp_tolerance",
                                "severity": "high",
                                "kernel": kernel_name,
                                "line": int(srec["line"]),
                                "message": f"Triton kernel store (line {srec['line']}) FP bound could not be proved within spec_tol ({norm_tol['mode']}; tol_status={sr['tol_status']}).",
                                "counterexample": None,
                                "reference": "arXiv:2612.05654 §4.4 Table 3",
                            })
                    else:
                        reason_u = f"Stored expression at line {srec['line']} could not be lowered to an exact FP op-DAG ({low_err or 'unmodeled'}) and does not match a verified template."
                        sr = _unavailable_fp_bound(reason_u)
                        sr["store_line"] = srec["line"]
                        store_results.append(sr)
                        if "non-finite" in err_txt:
                            findings.append({
                                "code": "TRITON-FP-DOMAIN",
                                "category": "fp_domain_overflow",
                                "severity": "high",
                                "kernel": kernel_name,
                                "line": int(srec["line"]),
                                "message": reason_u,
                                "counterexample": None,
                                "reference": "arXiv:2612.05654 §4.4",
                            })
                        elif norm_tol is not None:
                            findings.append({
                                "code": "TRITON-FP-UNPROVED",
                                "category": "fp_tolerance",
                                "severity": "high",
                                "kernel": kernel_name,
                                "line": int(srec["line"]),
                                "message": reason_u,
                                "counterexample": None,
                                "reference": "MATH-07 / arXiv:2612.05654 §4.4",
                            })

            # Pick worst store deterministically: invalid/overflow > unproved/failing > largest max_total_error
            def _store_rank(r: dict[str, Any]) -> tuple[int, float]:
                if r.get("within_tol") is False:
                    return (0, -float(r.get("max_total_error") or 0.0))
                if not r.get("domain_valid", False) or r.get("may_overflow", False):
                    return (1, 0.0)
                if r.get("status") == "unavailable":
                    return (2, 0.0)
                return (3, -float(r.get("max_total_error") or 0.0))

            store_results.sort(key=_store_rank)
            fp_bound = dict(store_results[0])
            fp_bound["n_stores_checked"] = len(store_results)
        else:
            # No `tl.store` in AST: match structured template ONLY if explicit structured FP ops exist, else unavailable!
            tpl_body = _match_template(ast_stats)
            if tpl_body is not None:
                fp_bound = dict(infer_fp_error_bound(
                    tpl_body,
                    dtype=dt,
                    accum_dtype="fp32",
                    reduction_len=red_len,
                    input_bound=in_bnd,
                    approx_exp=bool(ast_stats["has_exp"]),
                    atomic_writers=n_atom,
                    spec_tol=norm_tol,
                ))
                fp_bound["status"] = "available"
                fp_bound["template_matched"] = True
                if norm_tol is not None and fp_bound.get("within_tol") is False:
                    findings.append({
                        "code": "TRITON-FP-TOL",
                        "category": "fp_tolerance",
                        "severity": "high",
                        "kernel": kernel_name,
                        "line": getattr(fn_def, "lineno", 1),
                        "message": f"Triton kernel FP bound could not be proved within spec_tol ({norm_tol['mode']}; tol_status={fp_bound['tol_status']}).",
                        "counterexample": None,
                        "reference": "arXiv:2612.05654 §4.4 Table 3",
                    })
            else:
                reason_ns = "No observable FP `tl.store` or verified structured FP template found in Triton AST."
                fp_bound = _unavailable_fp_bound(reason_ns)
                if norm_tol is not None:
                    findings.append({
                        "code": "TRITON-FP-UNPROVED",
                        "category": "fp_tolerance",
                        "severity": "high",
                        "kernel": kernel_name,
                        "line": getattr(fn_def, "lineno", 1),
                        "message": reason_ns,
                        "counterexample": None,
                        "reference": "MATH-07 / arXiv:2612.05654 §4.4",
                    })

        # Any feasible `-inf - (-inf) = NaN` finding invalidates finite FP tolerance certificates! (#73 #7)
        if any(f["code"] == "TRITON-NAN-NEGINF" for f in findings):
            fp_bound["domain_valid"] = False
            fp_bound["domain_issue"] = "feasible -inf - (-inf) = NaN hazard in Triton kernel"
            fp_bound["lo"] = None
            fp_bound["hi"] = None
            fp_bound["atol"] = None
            fp_bound["rtol"] = None
            fp_bound["max_total_error"] = None
            if norm_tol is not None:
                fp_bound["within_tol"] = False
                fp_bound["tol_status"] = "unproved"
                fp_bound["tol_margin"] = None
    else:
        fp_bound = (
            ptx_audit["kernels"][0]["fp_error_bound"]
            if (ptx_audit and ptx_audit.get("kernels") and ptx_audit["kernels"][0].get("fp_error_bound"))
            else {"status": "unavailable", "reason": "no Python AST; only compiled PTX audited"}
        )

    n_high = sum(1 for f in findings if f["severity"] == "high")
    n_med = sum(1 for f in findings if f["severity"] == "medium")
    n_low = sum(1 for f in findings if f["severity"] == "low")
    has_z3_ce = any(
        isinstance(f.get("counterexample"), dict) and f["counterexample"].get("solver") == "z3"
        for f in findings
    )

    if ptx_audit is not None and ptx_audit["status"] == "parse_error":
        status = "parse_error"
        ok = False
    elif n_high > 0:
        status = "fail"
        ok = False
    elif n_med > 0:
        status = "warn"
        ok = True
    else:
        status = "pass"
        ok = True

    return _ensure_json_finite({
        "status": status,
        "ok": ok,
        "kernel": kernel_name,
        "device": device.name,
        "dtype": dt,
        "input_bound": in_bnd,
        "solver_backend": solver_backend,
        "lint_metrics": lint_rep,
        "fp_error_bound": fp_bound,
        "ptx_audit": ptx_audit,
        "findings": findings,
        "summary": {
            "n_high": n_high,
            "n_medium": n_med,
            "n_low": n_low,
            "has_z3_counterexample": has_z3_ce,
        },
        "scope_note": SCOPE_NOTE,
    })


# ---------------------------------------------------------------------------
# Lean 4 TensorLean Spec.KernelSpec Skeleton Emitter (MATH-18, MATH-21, #51 #14)
# ---------------------------------------------------------------------------

_LEAN_KEYWORDS = frozenset({
    "abbrev", "admit", "attribute", "axiom", "builtin_initialize", "by", "catch", "class",
    "coinductive", "constant", "declare_syntax_cat", "decreasing_by", "def", "deriving", "do",
    "elab", "elab_rules", "else", "end", "example", "export", "extends", "false", "finally",
    "for", "from", "fun", "have", "hiding", "if", "import", "in", "inductive", "infix", "infixl",
    "infixr", "initialize", "instance", "lemma", "let", "local", "macro", "macro_rules", "match",
    "meta", "module", "mut", "mutual", "namespace", "noncomputable", "notation", "opaque", "open",
    "partial", "postfix", "prefix", "private", "protected", "public", "rec", "return", "scoped",
    "section", "set_option", "show", "sorry", "structure", "syntax", "termination_by", "then",
    "theorem", "true", "try", "type", "Type", "Prop", "Sort", "universe", "universes", "unsafe",
    "variable", "variables", "where", "while", "with",
})


def _lean_safe_ident(text: str, prefix: str = "Spec_") -> str:
    """Convert arbitrary text to a guaranteed non-keyword Lean 4 identifier (MATH-21)."""
    clean = re.sub(r"[^A-Za-z0-9_]", "_", str(text or ""))
    # Prefix EVERY lowercase-initial identifier, digit-initial, underscore-initial, or keyword so NO Lean 4 command/tactic keyword can ever collide!
    if (
        not clean
        or clean[0].isdigit()
        or clean.startswith("_")
        or clean[0].islower()
        or clean in _LEAN_KEYWORDS
    ):
        clean = f"{prefix}{clean}"
    if clean in _LEAN_KEYWORDS:
        clean = f"{prefix}_{clean}"
    return clean


def _lean_comment_line(text: str) -> str:
    """Sanitize arbitrary metadata for a single-line `--` Lean comment (never terminates block comments!)."""
    s = str(text or "").replace("\r", " ").replace("\n", " ")
    s = s.replace("/-", "/ -").replace("-/", "- /")
    return s.strip()


def _lean_escape_str(text: str) -> str:
    s = str(text or "")
    s = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
    return s


def _lean_float_exact(val: float) -> str:
    """Serialize float without rounding away tolerance tightness (MATH-21)."""
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Cannot emit non-finite float in Lean spec: {val!r}")
    s = repr(fv)
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def _parse_tensor_descriptor(desc: Any, field_name: str, pos: int) -> tuple[str, str]:
    """Safely parse a tensor descriptor string/dict without crashing on empty/whitespace entries (MATH-18)."""
    if isinstance(desc, dict):
        name = str(desc.get("name", "")).strip() or f"{field_name}_{pos}"
        shape_d = str(desc.get("shape", desc.get("desc", ""))).strip()
        return name, (shape_d or name)
    raw = str(desc or "").strip()
    if not raw:
        return f"{field_name}_{pos}", f"unnamed_{field_name}_{pos}"
    # Preserve full descriptor string, extracting leading identifier safely if present
    toks = raw.split(None, 1)
    name = toks[0] if toks else f"{field_name}_{pos}"
    return name, raw


def emit_tensorlean_spec(
    blueprint_or_contract: dict[str, Any],
    *,
    module_name: str = "ProoflineSpec",
    sigma_range: float = 6.0,
    rtol: float = 1e-2,
    atol: float = 1e-2,
    tol_mode: str = "allclose",
) -> str:
    """Generate a self-contained, typecheckable Lean 4 `Spec.KernelSpec` skeleton from a blueprint or contract."""
    if not isinstance(blueprint_or_contract, dict):
        raise ValueError(f"blueprint_or_contract must be a dict, got {type(blueprint_or_contract).__name__}")
    sig = _validate_input_bound(sigma_range, "sigma_range", allow_zero=False)
    rt = _validate_input_bound(rtol, "rtol", allow_zero=True)
    at = _validate_input_bound(atol, "atol", allow_zero=True)
    t_mode = str(tol_mode).strip().lower()
    if t_mode not in ("allclose", "scaled", "equal"):
        raise ValueError(f"tol_mode must be 'allclose', 'scaled', or 'equal', got {tol_mode!r}")

    ns = _lean_safe_ident(module_name, prefix="Spec_")
    fwd_contracts: list[dict[str, Any]]
    bwd_contracts: list[dict[str, Any]] = []
    if "kernels" in blueprint_or_contract and isinstance(blueprint_or_contract["kernels"], list):
        fwd_contracts = [c for c in blueprint_or_contract["kernels"] if isinstance(c, dict)]
        raw_bwd = blueprint_or_contract.get("backward_kernels")
        if isinstance(raw_bwd, list) and raw_bwd:
            bwd_contracts = [c for c in raw_bwd if isinstance(c, dict)]
        contracts = [*fwd_contracts, *bwd_contracts]
        model_lbl = str(blueprint_or_contract.get("model", "model"))
        device_lbl = str(blueprint_or_contract.get("device", "gpu"))
        dtype_lbl = str(blueprint_or_contract.get("dtype", "bf16"))
    else:
        fwd_contracts = [blueprint_or_contract]
        contracts = fwd_contracts
        model_lbl = str(blueprint_or_contract.get("title", blueprint_or_contract.get("kernel_id", "kernel")))
        device_lbl = str(blueprint_or_contract.get("device", "gpu"))
        dtype_lbl = str(blueprint_or_contract.get("dtype", "bf16"))

    if t_mode == "equal":
        tol_expr = "Spec.TolSpec.equal"
    elif t_mode == "scaled":
        tol_expr = f"Spec.TolSpec.scaled {_lean_float_exact(rt)} {_lean_float_exact(at)}"
    else:
        tol_expr = f"Spec.TolSpec.allclose {_lean_float_exact(rt)} {_lean_float_exact(at)}"

    lines: list[str] = [
        f"-- Auto-generated TensorLean-style Spec.KernelSpec skeleton (arXiv:2612.05654 Section 3 & 5.2)",
        f"-- Model/Kernel : {_lean_comment_line(model_lbl)}",
        f"-- Target/DType : {_lean_comment_line(device_lbl)} / {_lean_comment_line(dtype_lbl)}",
        f"-- Scope Note   : Specification skeleton only; NOT a machine-checked PTX execution proof.",
        "",
        f"namespace {ns}",
        "",
        "namespace Spec",
        "",
        "inductive TolSpec where",
        "  | equal : TolSpec",
        "  | allclose (rtol atol : Float) : TolSpec",
        "  | scaled (tol floor : Float) : TolSpec",
        "  deriving Repr",
        "",
        "structure TensorLayout where",
        "  name : String",
        "  descriptor : String",
        "  deriving Repr",
        "",
        "structure KernelSpec where",
        "  kernelId : String",
        "  backend : String",
        "  precondition : String",
        "  fMath : String",
        "  fMachine : String",
        "  inputs : List TensorLayout",
        "  outputs : List TensorLayout",
        "  tol : TolSpec",
        "  tlaHints : List String",
        "  deriving Repr",
        "",
        "end Spec",
        "",
    ]

    bp_phase = str(blueprint_or_contract.get("phase", "")).lower()
    is_joint_bp = (
        bool(bwd_contracts)
        or isinstance(blueprint_or_contract.get("training_step_summary"), dict)
        or ("fwd_bwd" in bp_phase)
        or ("backward_kernels" in blueprint_or_contract and "phase" not in blueprint_or_contract)
    )
    used_names: set[str] = {"allSpecs", "forwardSpecs", "backwardSpecs"} if is_joint_bp else {"allSpecs"}
    spec_def_names: list[str] = []
    fwd_def_names: list[str] = []
    bwd_def_names: list[str] = []
    sig_str = _lean_float_exact(sig)

    for idx, kc in enumerate(contracts):
        is_bwd_kc = idx >= len(fwd_contracts) or str(kc.get("pass_type", "")).lower() == "backward"
        raw_kid = str(kc.get("kernel_id") or (f"B_K{idx - len(fwd_contracts) + 1}" if is_bwd_kc else f"K{idx + 1}"))
        base_def = _lean_safe_ident(f"spec_{raw_kid}", prefix="Spec_")
        def_name = base_def
        # Loop until genuinely unique (fixes MATH-21 & #51 #14: `a_2, a, a` collision!)
        suffix = 2
        while def_name in used_names:
            def_name = f"{base_def}_{suffix}"
            suffix += 1
        used_names.add(def_name)
        spec_def_names.append(def_name)
        if is_bwd_kc:
            bwd_def_names.append(def_name)
        else:
            fwd_def_names.append(def_name)

        backend = str(kc.get("backend", "triton"))
        title = str(kc.get("title", raw_kid))
        op_names = [str(o) for o in (kc.get("op_names") or [])]
        fp_b = kc.get("fp_error_bound") if isinstance(kc.get("fp_error_bound"), dict) else {}

        # Preserve ALL tensor entries without truncation and without crashing on empty strings (MATH-18, MATH-21)
        in_list = kc.get("inputs") if isinstance(kc.get("inputs"), list) else []
        out_list = kc.get("outputs") if isinstance(kc.get("outputs"), list) else []
        in_entries: list[str] = []
        for pos, td in enumerate(in_list):
            tn, tdesc = _parse_tensor_descriptor(td, "input", pos)
            in_entries.append(f'{{ name := "{_lean_escape_str(tn)}", descriptor := "{_lean_escape_str(tdesc)}" }}')
        out_entries: list[str] = []
        for pos, td in enumerate(out_list):
            tn, tdesc = _parse_tensor_descriptor(td, "output", pos)
            out_entries.append(f'{{ name := "{_lean_escape_str(tn)}", descriptor := "{_lean_escape_str(tdesc)}" }}')

        pre_str = (
            f"all finite inputs x in [-{sig_str}, {sig_str}] and "
            f"int64 index offsets (no signed 32-bit wraparound)"
        )
        if is_bwd_kc:
            bwd_role = str(kc.get("bwd_role", "dx"))
            fwd_kid = str(kc.get("fwd_kernel_id", ""))
            adj_tag = f"adjoint of {fwd_kid}, role={bwd_role}" if fwd_kid else f"role={bwd_role}"
            f_math_str = f"Exact backward real semantics ({adj_tag}) of {title} ({', '.join(op_names) if op_names else backend})"
        else:
            f_math_str = f"Exact real semantics of {title} ({', '.join(op_names) if op_names else backend})"
        # Reuse contract's inferred atol/rtol when sigma_range <= input_bound;
        # when sigma_range > input_bound, RECOMPUTE from retained `op_dag` or template parameters! (#64 #13, #73 P2)
        fp_eff: dict[str, Any] | None = None
        if fp_b and fp_b.get("status") != "unavailable" and fp_b.get("domain_valid", True) and not fp_b.get("may_overflow", False):
            fp_in_bnd = fp_b.get("input_bound")
            sig_covered = fp_in_bnd is not None and isinstance(fp_in_bnd, (int, float)) and sig <= float(fp_in_bnd)
            if sig_covered and fp_b.get("atol") is not None and fp_b.get("rtol") is not None:
                fp_eff = fp_b
            elif not sig_covered:
                try:
                    raw_dag = fp_b.get("op_dag")
                    re_b: dict[str, Any] | None = None
                    if isinstance(raw_dag, list) and raw_dag:
                        scaled_dag: list[dict[str, Any]] = []
                        old_bnd = float(fp_in_bnd) if isinstance(fp_in_bnd, (int, float)) else 6.0
                        for step in raw_dag:
                            sc = dict(step)
                            if sc.get("op") == "input" and (
                                sc.get("symbolic_input")
                                or (sc.get("lo") == -old_bnd and sc.get("hi") == old_bnd)
                            ):
                                sc["lo"] = -sig
                                sc["hi"] = sig
                            scaled_dag.append(sc)
                        re_b = infer_fp_error_bound(
                            scaled_dag,
                            dtype=str(fp_b.get("dtype", dtype_lbl)),
                            accum_dtype=str(fp_b.get("accum_dtype", "fp32")),
                            reduction_len=int(fp_b.get("reduction_len", 1) or 1),
                            input_bound=sig,
                            atomic_writers=int(fp_b.get("atomic_writers", 1) or 1),
                        )
                    elif str(fp_b.get("kind", "")) in (
                        "gemm", "conv2d", "flash_attention", "online_softmax", "layernorm",
                        "reduction", "rope", "elementwise", "lse_reduce",
                    ) and isinstance(fp_b.get("reduction_len"), int) and int(fp_b["reduction_len"]) >= 1:
                        re_b = infer_fp_error_bound(
                            str(fp_b["kind"]),
                            dtype=str(fp_b.get("dtype", dtype_lbl)),
                            accum_dtype=str(fp_b.get("accum_dtype", "fp32")),
                            reduction_len=int(fp_b["reduction_len"]),
                            head_dim=fp_b.get("head_dim"),
                            input_bound=sig,
                            approx_exp=bool(fp_b.get("approx_exp", False)),
                            atomic_writers=int(fp_b.get("atomic_writers", 1) or 1),
                            score_scale=fp_b.get("score_scale"),
                        )
                    if (
                        re_b is not None
                        and re_b.get("domain_valid")
                        and not re_b.get("may_overflow")
                        and re_b.get("atol") is not None
                        and re_b.get("rtol") is not None
                    ):
                        fp_eff = re_b
                except Exception:
                    fp_eff = None

        if fp_eff is not None and fp_eff.get("atol") is not None and fp_eff.get("rtol") is not None:
            f_mach_str = (
                f"GPU {backend} execution ({fp_eff.get('dtype', dtype_lbl)} accum={fp_eff.get('accum_dtype', 'fp32')}) "
                f"[inferred atol<={_lean_float_exact(float(fp_eff['atol']))}, "
                f"rtol<={_lean_float_exact(float(fp_eff['rtol']))}, "
                f"red_len={fp_eff.get('reduction_len')}]"
            )
        else:
            f_mach_str = f"GPU {backend} execution ({dtype_lbl}) [inferred FP bound unavailable]"

        hints = [
            "TENSORLEAN_ASSERT: widen grid*stride offsets to int64 before pointer arithmetic",
            "TENSORLEAN_ASSERT: fence.proxy.async.shared::cta between generic st.shared and async tensor engines",
            "TENSORLEAN_ASSERT: guard mbarrier.init with CTA-unique leader (tid==0 or warp-0 elect.sync)",
        ]
        if is_bwd_kc:
            bwd_role_h = str(kc.get("bwd_role", "dx"))
            bk_low = backend.lower()
            if bwd_role_h == "dw" and (bk_low == "triton_spatial_dw_reduce" or "spatial_dw" in bk_low):
                hints.append(
                    "TENSORLEAN_ASSERT: isolate backward dW reduction from 2D halo/dX kernels using deterministic non-atomic buffers"
                )
            elif "2d_tile" in bk_low:
                hints.append(
                    "TENSORLEAN_ASSERT: verify 2D transposed-halo bounds and per-tile SRAM staging for backward dX"
                )
            elif bwd_role_h == "remat":
                hints.append(
                    "TENSORLEAN_ASSERT: verify rematerialization replay reads saved anchors and weights deterministically without mutating forward state"
                )
            elif bwd_role_h in ("attn_preprocess", "attn_bwd") or "attn" in bk_low:
                hints.append(
                    "TENSORLEAN_ASSERT: verify FlashAttention backward LSE/D row alignment and deterministic partial-dQ merge"
                )
            elif bwd_role_h == "grad_accum":
                hints.append(
                    "TENSORLEAN_ASSERT: reduce uniquely indexed partial gradient buffers in deterministic order without cross-CTA races"
                )
            else:
                hints.append(
                    "TENSORLEAN_ASSERT: separate backward parameter-gradient writes from critical-path dX reads with deterministic accumulation"
                )
        hints_lean = ", ".join(f'"{_lean_escape_str(h)}"' for h in hints)
        in_lean = ", ".join(in_entries)
        out_lean = ", ".join(out_entries)

        lines.extend([
            f"def {def_name} : Spec.KernelSpec :=",
            "  {",
            f'    kernelId := "{_lean_escape_str(raw_kid)}",',
            f'    backend := "{_lean_escape_str(backend)}",',
            f'    precondition := "{_lean_escape_str(pre_str)}",',
            f'    fMath := "{_lean_escape_str(f_math_str)}",',
            f'    fMachine := "{_lean_escape_str(f_mach_str)}",',
            f"    inputs := [{in_lean}],",
            f"    outputs := [{out_lean}],",
            f"    tol := {tol_expr},",
            f"    tlaHints := [{hints_lean}]",
            "  }",
            "",
        ])

    if is_joint_bp:
        lines.append(f"def forwardSpecs : List Spec.KernelSpec := [{', '.join(fwd_def_names)}]")
        lines.append(f"def backwardSpecs : List Spec.KernelSpec := [{', '.join(bwd_def_names)}]")
    lines.append(f"def allSpecs : List Spec.KernelSpec := [{', '.join(spec_def_names)}]")
    lines.append("")
    lines.append(f"end {ns}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Hygiene-Gated Local TensorLean Repository Bridge (MATH-17, MATH-23, #51 #6/#13)
# ---------------------------------------------------------------------------

_FORBIDDEN_LEAN_IMPORT_PREFIXES = ("Lean.Elab", "Lean.Meta", "IO", "System", "Init.System")
_BRIDGE_SKIP_DIRS = frozenset({".lake", ".git", "__pycache__", "node_modules", ".venv", "venv"})
_BRIDGE_MAX_FILES = 5000


def _strip_lean_comments_and_strings(src: str) -> str:
    """Nested-comment (`/- ... -/`), line-comment (`-- ...`), and string-literal aware Lean 4 stripper (MATH-17)."""
    out: list[str] = []
    n = len(src)
    i = 0
    block_depth = 0
    while i < n:
        ch = src[i]
        if block_depth > 0:
            if ch == "/" and i + 1 < n and src[i + 1] == "-":
                block_depth += 1
                i += 2
                continue
            if ch == "-" and i + 1 < n and src[i + 1] == "/":
                block_depth -= 1
                i += 2
                out.append(" ")
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue

        if ch == "/" and i + 1 < n and src[i + 1] == "-":
            block_depth = 1
            i += 2
            continue
        if ch == "-" and i + 1 < n and src[i + 1] == "-":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            out.append(" ")
            continue
        if ch == '"':
            # Replace string literal contents with whitespace so `"sorry"` never triggers false hygiene failure!
            out.append(' ')
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == "\n":
                    out.append("\n")
                if src[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _is_within_root(cand: Path, root: Path) -> bool:
    try:
        resolved = cand.resolve(strict=False)
        return resolved.is_relative_to(root)
    except (OSError, ValueError):
        return False


def run_tensorlean_bridge(
    repo_path: str | Path,
    *,
    build: bool = False,
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Inspect a local Lean 4 / TensorLean repository with strict hygiene & path-boundary enforcement.

    Security note: setting `build=True` executes repository code (`verify.py` or `lake build`)
    with current user privileges and is ONLY permitted after all hygiene & symlink checks pass.
    Only pass `build=True` for trusted local repositories.
    """
    if not isinstance(build, bool):
        raise ValueError(f"build must be a bool, got {build!r}")
    t_out = _validate_positive_int(timeout_s, "timeout_s")

    raw_root = Path(repo_path)
    if not raw_root.exists() or not raw_root.is_dir():
        return _ensure_json_finite({
            "status": "absent",
            "ok": False,
            "repo_exists": False,
            "repo_path": str(raw_root),
            "lean_bin": find_lean_bin(),
            "lean_version": None,
            "toolchain": None,
            "build_executed": False,
            "hygiene": None,
            "build_result": None,
            "scope_note": "Repository path does not exist; no Lean inspection or build was run.",
        })

    root = raw_root.resolve()
    lean_bin = find_lean_bin()
    lean_version: str | None = None
    if lean_bin:
        try:
            vp = subprocess.run([lean_bin, "--version"], capture_output=True, text=True, timeout=15, check=False)
            if vp.returncode == 0:
                lean_version = (vp.stdout or vp.stderr).strip().splitlines()[0] if (vp.stdout or vp.stderr).strip() else None
        except Exception:
            lean_version = None

    toolchain: str | None = None
    symlink_escapes: list[str] = []
    tc_file = root / "lean-toolchain"
    if tc_file.exists():
        if tc_file.is_symlink() or not _is_within_root(tc_file, root):
            symlink_escapes.append("lean-toolchain")
        else:
            try:
                toolchain = tc_file.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeError):
                toolchain = None

    # Pruned, symlink-safe traversal across the repository with `onerror` capturing PermissionError! (#64 #7/#8, #61 P1)
    sorry_files: list[str] = []
    admit_files: list[str] = []
    axiom_files: list[str] = []
    forbidden_imports: list[dict[str, str]] = []
    unreadable_files: list[str] = []
    unreadable_dirs: list[str] = []
    axiom_count = 0
    n_lean_files = 0
    scan_truncated = False

    def _on_walk_error(exc: OSError) -> None:
        fn_str = str(getattr(exc, "filename", "") or exc)
        try:
            rel_d = str(Path(fn_str).resolve(strict=False).relative_to(root)).replace("\\", "/")
        except Exception:
            rel_d = fn_str
        unreadable_dirs.append(rel_d)

    # Match attributed and/or modifier-prefixed `axiom` declarations (incl. `@[inline] axiom`, `noncomputable axiom`)
    _axiom_re = re.compile(
        r"(?m)^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|unsafe|local|scoped)\s+)*axiom\b"
    )
    # Match modifier-prefixed imports (incl. `public import`, `meta import`, `public meta import`)
    _import_re = re.compile(
        r"(?m)^\s*(?:(?:public|private|meta|scoped|all)\s+)*import\s+([A-Za-z0-9_.]+)"
    )

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=_on_walk_error):
        dp = Path(dirpath)
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d in _BRIDGE_SKIP_DIRS:
                continue
            cand_d = dp / d
            if cand_d.is_symlink():
                rel = str(cand_d.relative_to(root)).replace("\\", "/")
                symlink_escapes.append(rel)
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fn in sorted(filenames):
            if not fn.endswith(".lean"):
                continue
            if n_lean_files >= _BRIDGE_MAX_FILES:
                scan_truncated = True
                break
            fpath = dp / fn
            rel = str(fpath.relative_to(root)).replace("\\", "/")
            if fpath.is_symlink() or not _is_within_root(fpath, root):
                symlink_escapes.append(rel)
                continue
            n_lean_files += 1
            try:
                raw_txt = fpath.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                unreadable_files.append(rel)
                continue

            code_txt = _strip_lean_comments_and_strings(raw_txt)
            if re.search(r"\bsorry\b", code_txt):
                sorry_files.append(rel)
            if re.search(r"\badmit\b", code_txt):
                admit_files.append(rel)
            ax_matches = _axiom_re.findall(code_txt)
            if ax_matches:
                axiom_count += len(ax_matches)
                axiom_files.append(rel)
            for m_imp in _import_re.finditer(code_txt):
                mod_name = m_imp.group(1)
                if any(mod_name == pref or mod_name.startswith(pref + ".") for pref in _FORBIDDEN_LEAN_IMPORT_PREFIXES):
                    forbidden_imports.append({"file": rel, "import": mod_name})
        if scan_truncated:
            break

    # Strict hygiene gate: also fails on unreadable_dirs! (#64 #7)
    hygiene_ok = bool(
        n_lean_files > 0
        and not sorry_files
        and not admit_files
        and axiom_count == 0
        and not forbidden_imports
        and not scan_truncated
        and not unreadable_files
        and not unreadable_dirs
        and not symlink_escapes
    )
    hygiene = {
        "n_lean_files": n_lean_files,
        "hygiene_ok": hygiene_ok,
        "sorry_files": sorry_files,
        "admit_files": admit_files,
        "axiom_files": axiom_files,
        "axiom_count": axiom_count,
        "forbidden_imports": forbidden_imports,
        "unreadable_files": unreadable_files,
        "unreadable_dirs": unreadable_dirs,
        "symlink_escapes": symlink_escapes,
        "scan_truncated": scan_truncated,
    }

    # Gate build execution STRICTLY on hygiene_ok (fixes #51 #6!)
    if not hygiene_ok:
        return _ensure_json_finite({
            "status": "hygiene_failed",
            "ok": False,
            "repo_exists": True,
            "repo_path": str(root),
            "lean_bin": lean_bin,
            "lean_version": lean_version,
            "toolchain": toolchain,
            "build_executed": False,
            "hygiene": hygiene,
            "build_result": None,
            "scope_note": "Hygiene check failed (missing Lean files, sorry/admit/axiom, forbidden import, unreadable file, truncation, or symlink escape); build/script execution was blocked.",
        })

    if not build:
        return _ensure_json_finite({
            "status": "inspected",
            "ok": True,
            "repo_exists": True,
            "repo_path": str(root),
            "lean_bin": lean_bin,
            "lean_version": lean_version,
            "toolchain": toolchain,
            "build_executed": False,
            "hygiene": hygiene,
            "build_result": None,
            "scope_note": "Static hygiene inspection passed; no build or theorem verification was executed (build=False).",
        })

    # Trusted build=True path: resolve scripts strictly within `root` and invoke with ABSOLUTE path (fixes MATH-23 & #51 #6!)
    verify_script: Path | None = None
    for rel_cand in (Path("proofs") / "tools" / "verify.py", Path("verify.py")):
        cand = root / rel_cand
        if cand.exists():
            if cand.is_symlink() or not _is_within_root(cand, root):
                hygiene["symlink_escapes"].append(str(rel_cand).replace("\\", "/"))
                hygiene["hygiene_ok"] = False
                return _ensure_json_finite({
                    "status": "hygiene_failed",
                    "ok": False,
                    "repo_exists": True,
                    "repo_path": str(root),
                    "lean_bin": lean_bin,
                    "lean_version": lean_version,
                    "toolchain": toolchain,
                    "build_executed": False,
                    "hygiene": hygiene,
                    "build_result": None,
                    "scope_note": "Verification script is a symlink or escapes repository root; execution blocked.",
                })
            if cand.is_file():
                verify_script = cand.resolve()
                break

    cmd: list[str]
    run_kind: str
    if verify_script is not None:
        cmd = [sys.executable, "-E", "-s", "-X", "utf8", "-B", str(verify_script)]
        run_kind = "script"
    else:
        lake_bin = shutil.which("lake")
        if not lake_bin:
            return _ensure_json_finite({
                "status": "build_failed",
                "ok": False,
                "repo_exists": True,
                "repo_path": str(root),
                "lean_bin": lean_bin,
                "lean_version": lean_version,
                "toolchain": toolchain,
                "build_executed": False,
                "hygiene": hygiene,
                "build_result": {"returncode": None, "stdout": "", "stderr": "lake binary not found in PATH"},
                "scope_note": "No verify.py script found and `lake` binary is not in PATH.",
            })
        cmd = [lake_bin, "build"]
        run_kind = "lake"

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=t_out,
            check=False,
        )
        passed = proc.returncode == 0
        # Honest status labels: NEVER claim "verified" from a script exit 0 or bare `lake build`! (MATH-17)
        status = ("script_passed" if run_kind == "script" else "build_passed") if passed else "build_failed"
        return _ensure_json_finite({
            "status": status,
            "ok": passed,
            "repo_exists": True,
            "repo_path": str(root),
            "lean_bin": lean_bin,
            "lean_version": lean_version,
            "toolchain": toolchain,
            "build_executed": True,
            "hygiene": hygiene,
            "build_result": {
                "kind": run_kind,
                "command": cmd,
                "returncode": int(proc.returncode),
                "stdout": proc.stdout[-4000:],
                "stderr": proc.stderr[-4000:],
            },
            "scope_note": (
                "Trusted repository script/build exited cleanly after hygiene checks. "
                "Note: `script_passed`/`build_passed` reflects command exit status, not a theorem-specific Lean axiom audit."
                if passed
                else "Repository build/verification command failed."
            ),
        })
    except subprocess.TimeoutExpired:
        return _ensure_json_finite({
            "status": "build_failed",
            "ok": False,
            "repo_exists": True,
            "repo_path": str(root),
            "lean_bin": lean_bin,
            "lean_version": lean_version,
            "toolchain": toolchain,
            "build_executed": True,
            "hygiene": hygiene,
            "build_result": {"kind": run_kind, "command": cmd, "returncode": None, "stdout": "", "stderr": f"Timed out after {t_out}s"},
            "scope_note": f"Build command timed out after {t_out}s.",
        })
