"""Error-bounded parallel scalar approximation synthesizer (SFU -> FMA & VarPro).

Synthesizes and certifies bounded-domain FP32 replacements for unary special
functions across three hardware-targeted parallel families:

1. ``estrin_poly`` (0 SFU, GPU FMA-only):
   1-piece or 2-piece discrete-VarPro-knot polynomial evaluated via Estrin's
   binary tree in simulated IEEE binary32 FMA (``_fma32``), offloading
   SFU work onto the FP32 FMA datapath while cutting dependency depth
   from O(d) to O(log2 d).
2. ``pade_1div`` (1 SFU, GPU single-division rational):
   Grid-checked rational ``P(t) / Q(t)`` (``min Q >= 0.05``) fitted via
   Sanathanan-Koerner / Lawson minimax reweighting with Estrin evaluation for
   both numerator and denominator plus one reciprocal/division.
3. ``partial_fraction_varpro`` (N parallel reciprocals, NPU / fixed-point):
   Parallel partial-fraction expansion ``C + sum_i A_i / (u + B_i)`` with
   O(1) division depth, fitted via Variable Projection (outer pole refinement
   strictly outside the input domain, inner regularized linear least squares).
   Directly reflects hardware tradeoffs: fast on parallel-divider / zero-exp2
   circuits, while explicitly penalized as N*SFU on CUDA GPUs.

Also retains ``HornerPiece``, ``SFUApproximation``, and ``synthesize_sfu_approx``
for low-level single/two-piece Horner FP32 synthesis with exact ULP seam probes.

Zero external core dependencies (pure Python stdlib at import time; optional
lazy ``torch`` only inside ``eval_approx_torch``). All errors are sampled on a
dense FP32 validation grid (``CERTIFIED_GRID_LINF_FP32``), not symbolic proofs
over the continuum.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any


def _sigmoid(x: float) -> float:
    z = math.exp(-abs(x))
    return (1.0 if x >= 0 else z) / (1.0 + z)


def _gelu(x: float) -> float:
    return 0.5 * x * math.erfc(-x / math.sqrt(2.0))


def _silu(x: float) -> float:
    return x * _sigmoid(x)


def _softplus(x: float) -> float:
    return max(x, 0.0) + math.log1p(math.exp(-abs(x)))


_FUNCTIONS: dict[str, Callable[[float], float]] = {
    "exp": math.exp,
    "exp2": lambda x: 2.0**x,
    "ln": math.log,
    "log": math.log,
    "log2": math.log2,
    "sqrt": math.sqrt,
    "rsqrt": lambda x: 1.0 / math.sqrt(x),
    "reciprocal": lambda x: 1.0 / x,
    "sin": math.sin,
    "cos": math.cos,
    "tanh": math.tanh,
    "atan": math.atan,
    "sigmoid": _sigmoid,
    "silu": _silu,
    "gelu": _gelu,
    "softplus": _softplus,
}

# Canonical defaults: (domain, symmetry, tail_clamp_kind)
# symmetry:
#   "none"            -> direct f(x) on [lo, hi]
#   "odd"             -> f(-x) = -f(x), fit f(x) on [0, hi] or x*g(x^2)
#   "even"            -> f(-x) =  f(x), fit g(x^2) on [0, hi]
#   "half_plus_odd"   -> f(x) = 0.5 + odd(x), fit odd(x) = f(x) - 0.5
#   "x_half_plus_odd" -> f(x) = 0.5*x + x * odd(x), fit odd(x) = f(x)/x - 0.5
# tail_clamp_kind:
#   "none"        -> no clamping outside domain
#   "unit_signed" -> -1 for x < lo, +1 for x > hi (tanh)
#   "unit_01"     ->  0 for x < lo,  1 for x > hi (sigmoid)
#   "relu_linear" ->  0 for x < lo,  x for x > hi (gelu, silu)
_DEFAULTS: dict[str, tuple[tuple[float, float], str, str]] = {
    "tanh": ((-5.0, 5.0), "odd", "unit_signed"),
    "sigmoid": ((-10.0, 10.0), "half_plus_odd", "unit_01"),
    "silu": ((-10.0, 10.0), "x_half_plus_odd", "relu_linear"),
    "gelu": ((-6.0, 6.0), "x_half_plus_odd", "relu_linear"),
    "exp": ((-8.0, 0.0), "none", "none"),
    "exp2": ((-10.0, 0.0), "none", "none"),
    "ln": ((0.5, 2.0), "none", "none"),
    "log": ((0.5, 2.0), "none", "none"),
    "log2": ((0.5, 2.0), "none", "none"),
    "atan": ((-4.0, 4.0), "odd", "none"),
    "rsqrt": ((0.25, 4.0), "none", "none"),
    "sqrt": ((0.25, 4.0), "none", "none"),
    "reciprocal": ((0.25, 4.0), "none", "none"),
    "sin": ((-math.pi, math.pi), "odd", "none"),
    "cos": ((-math.pi, math.pi), "even", "none"),
    "softplus": ((-6.0, 6.0), "none", "relu_linear"),
}

# Approximate baseline per-element instruction costs on NVIDIA/AMD GPUs:
# (libm_fma, libm_sfu, fast_sfu_fma, fast_sfu_sfu)
_BASELINE_COSTS: dict[str, tuple[int, int, int, int]] = {
    "gelu": (5, 3, 2, 2),       # libm tanh-GELU (~tanh+poly) vs fast exp2+rcp
    "silu": (2, 2, 2, 2),       # libm exp+div vs fast exp2+rcp
    "sigmoid": (1, 2, 1, 2),    # libm exp+div vs fast exp2+rcp
    "tanh": (2, 2, 2, 2),       # libm tanh vs fast exp2+rcp
    "exp": (1, 2, 1, 1),        # libm exp vs fast exp2
    "exp2": (0, 1, 0, 1),
    "ln": (2, 2, 1, 1),         # libm log vs fast log2*ln2
    "log": (2, 2, 1, 1),
    "log2": (0, 1, 0, 1),
    "atan": (6, 2, 5, 1),       # libm atan polynomial + div
    "rsqrt": (0, 2, 0, 1),      # IEEE rsqrt vs rsqrt.approx
    "sqrt": (0, 2, 0, 1),
    "reciprocal": (0, 2, 0, 1),
    "sin": (4, 2, 1, 1),
    "cos": (4, 2, 1, 1),
    "softplus": (2, 3, 2, 2),
}

TARGET_FUNCTIONS: tuple[str, ...] = tuple(_FUNCTIONS)
APPROX_FAMILIES: tuple[str, ...] = (
    "estrin_poly",
    "pade_1div",
    "partial_fraction_varpro",
)

_FLOAT = struct.Struct("=f")
_BITS = struct.Struct("=I")


def _f32(x: float) -> float:
    try:
        result = _FLOAT.unpack(_FLOAT.pack(x))[0]
    except OverflowError as exc:
        raise ValueError("FP32 overflow") from exc
    if not math.isfinite(result):
        raise ValueError("expected a finite FP32 value")
    return result


def _neighbor(x: float, direction: int) -> float:
    """Adjacent binary32 value in direction +1 or -1."""
    if x == 0:
        return direction * 2.0**-149
    bits = _BITS.unpack(_FLOAT.pack(x))[0]
    return _FLOAT.unpack(_BITS.pack(bits + (direction if x > 0 else -direction)))[0]


def _fma32(a: float, b: float, c: float) -> float:
    # Exact binary32 FMA with FastTwoSum tie-break to avoid double rounding.
    product = a * b
    total = product + c
    rounded = _f32(total)
    if total != rounded:
        half_ulp = 2.0 ** max(-150, math.frexp(total)[1] - 25)
        if abs(total - rounded) == half_ulp:
            large, small = (product, c) if abs(product) >= abs(c) else (c, product)
            residual = small - (total - large)
            if residual:
                return _f32(math.nextafter(total, math.copysign(math.inf, residual)))
    return rounded


def _div32(num: float, den: float) -> float:
    return _f32(_f32(num) / _f32(den))


def _eval_estrin_f32(coeffs: Sequence[float], t: float) -> float:
    """Evaluate ascending-order polynomial via Estrin's binary tree in FP32."""
    n = len(coeffs)
    if n == 0:
        return 0.0
    if n == 1:
        return _f32(coeffs[0])
    level = [_f32(c) for c in coeffs]
    tp = _f32(t)
    while len(level) > 1:
        nxt: list[float] = []
        i = 0
        while i < len(level):
            if i + 1 < len(level):
                nxt.append(_fma32(level[i + 1], tp, level[i]))
            else:
                nxt.append(level[i])
            i += 2
        level = nxt
        if len(level) > 1:
            tp = _f32(tp * tp)
    return level[0]


def _estrin_fma_and_depth(n_coeffs: int) -> tuple[int, int]:
    """Return (fma_ops, dependency_depth) for Estrin evaluation of n_coeffs terms."""
    if n_coeffs <= 1:
        return 0, 0
    degree = n_coeffs - 1
    depth = math.ceil(math.log2(n_coeffs))
    # Pairwise FMA count equals degree; power squarings t^2, t^4, ... add max(0, depth - 1) muls.
    squarings = max(0, depth - 1)
    return degree + squarings, depth


@dataclass(frozen=True, slots=True)
class HornerPiece:
    """Ascending FP32 coefficients in the local coordinate x - center."""

    center: float
    coefficients: tuple[float, ...]

    def evaluate(self, x: float) -> float:
        t = _f32(x - self.center)
        y = self.coefficients[-1]
        for c in reversed(self.coefficients[:-1]):
            y = _fma32(y, t, c)
        return y


@dataclass(frozen=True, slots=True)
class SFUApproximation:
    op: str
    domain: tuple[float, float]
    pieces: tuple[HornerPiece, ...]
    knot: float | None
    sample_count: int
    max_abs_error: float
    rms_error: float
    worst_x: float

    def evaluate(self, x: float) -> float:
        """Reject extrapolation. There is no native SFU fallback."""
        if not self.domain[0] <= x <= self.domain[1]:
            raise ValueError("input outside approximation domain")
        return _evaluate(self.pieces, self.knot, _f32(x))

    @property
    def instruction_counts(self) -> dict[str, int]:
        """Per element, selecting coefficients before one Horner chain."""
        degree = len(self.pieces[0].coefficients) - 1
        split = int(self.knot is not None)
        shift = int(any(piece.center != 0.0 for piece in self.pieces))
        return {
            "fma": degree,
            "add": shift,
            "compare": split,
            "select": split * (degree + 1 + shift),
            "sfu": 0,
        }


def _evaluate(pieces: tuple[HornerPiece, ...], knot: float | None, x: float) -> float:
    return pieces[int(knot is not None and x >= knot)].evaluate(x)


def _solve_linear(a_in: list[list[float]], b_in: list[float]) -> list[float] | None:
    """Gaussian elimination with partial pivoting (pure Python, zero NumPy)."""
    n = len(b_in)
    if n == 0:
        return []
    a = [row[:] for row in a_in]
    b = b_in[:]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-15:
            return None
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
            b[col], b[piv] = b[piv], b[col]
        diag = a[col][col]
        for r in range(col + 1, n):
            factor = a[r][col] / diag
            if factor == 0.0:
                continue
            for c in range(col + 1, n):
                a[r][c] -= factor * a[col][c]
            b[r] -= factor * b[col]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = b[r] - math.fsum(a[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / a[r][r]
    if not all(math.isfinite(v) for v in x):
        return None
    return x


def _weighted_lstsq(
    design: list[list[float]],
    y: list[float],
    weights: list[float] | None = None,
    ridge: float = 1e-12,
) -> list[float] | None:
    """Solve weighted normal equations (X^T W X + ridge I) c = X^T W y."""
    m = len(design)
    if m == 0:
        return None
    p = len(design[0])
    ata = [[0.0] * p for _ in range(p)]
    aty = [0.0] * p
    for i in range(m):
        w = 1.0 if weights is None else weights[i]
        row = design[i]
        yi = y[i]
        for j in range(p):
            wj = w * row[j]
            aty[j] += wj * yi
            for k in range(j, p):
                ata[j][k] += wj * row[k]
    for j in range(p):
        for k in range(j):
            ata[j][k] = ata[k][j]
    diag_max = max((abs(ata[j][j]) for j in range(p)), default=1.0)
    lam = ridge * max(1.0, diag_max)
    for attempt in range(4):
        mat = [row[:] for row in ata]
        for j in range(p):
            mat[j][j] += lam * (10.0**attempt)
        sol = _solve_linear(mat, aty)
        if sol is not None:
            return sol
    return None


def _project(
    xs: list[float], ys: list[float], degree: int
) -> tuple[float, HornerPiece]:
    """Solve discrete least squares in an orthogonal basis on [-1, 1]."""
    center = (xs[0] + xs[-1]) / 2
    radius = (xs[-1] - xs[0]) / 2
    ts = [(x - center) / radius for x in xs]
    prev = [0.0] * len(xs)
    basis = [1.0] * len(xs)
    prev_poly: list[float] = []
    poly = [1.0]
    coeffs = [0.0] * (degree + 1)
    residual = ys.copy()
    prev_norm = 1.0
    for k in range(degree + 1):
        norm = math.fsum(v * v for v in basis)
        weight = math.fsum(v * y for v, y in zip(basis, ys)) / norm
        for i, v in enumerate(poly):
            coeffs[i] += weight * v
        for i, v in enumerate(basis):
            residual[i] -= weight * v
        if k == degree:
            break
        beta = norm / prev_norm
        prev_norm = norm
        prev, basis = basis, [t * v - beta * u for t, v, u in zip(ts, basis, prev)]
        next_poly = [0.0, *poly]
        for i, v in enumerate(prev_poly):
            next_poly[i] -= beta * v
        prev_poly, poly = poly, next_poly

    packed = tuple(_f32(c / radius**i) for i, c in enumerate(coeffs))
    return math.fsum(r * r for r in residual), HornerPiece(_f32(center), packed)


def _fit(
    reference: Callable[[float], float],
    lo: float,
    hi: float,
    degree: int,
    segments: int,
) -> tuple[tuple[HornerPiece, ...], float | None]:
    xs = [lo + (hi - lo) * (i / 256) for i in range(257)]
    ys = [reference(x) for x in xs]
    if segments == 1:
        return (_project(xs, ys, degree)[1],), None

    best = math.inf
    result = None
    for i in range(16, 256, 8):
        knot = _f32((xs[i - 1] + xs[i]) / 2)
        if not xs[i - 1] < knot <= xs[i]:
            continue
        left_loss, left = _project(xs[:i], ys[:i], degree)
        right_loss, right = _project(xs[i:], ys[i:], degree)
        if left_loss + right_loss < best:
            best = left_loss + right_loss
            result = (left, right), knot
    if result is None:
        raise ValueError("no representable split on the fitting grid")
    return result


def synthesize_sfu_approx(
    op: str,
    domain: tuple[float, float],
    *,
    degree: int = 5,
    segments: int = 1,
    samples: int = 4096,
) -> SFUApproximation:
    """Fit one polynomial or optimize a two-piece knot and replay on CPU."""
    if op not in _FUNCTIONS:
        raise ValueError(f"unsupported unary operation: {op!r}")
    for name, value, low, high in (
        ("degree", degree, 1, 12),
        ("segments", segments, 1, 2),
        ("samples", samples, 256, 1_000_000),
    ):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    lo, hi = map(_f32, domain)
    if not lo < hi:
        raise ValueError("domain must increase in FP32")
    if op in {"ln", "log", "log2", "rsqrt"} and lo <= 0:
        raise ValueError(f"{op} requires positive inputs")
    if (op == "sqrt" and lo < 0) or (op == "reciprocal" and lo <= 0 <= hi):
        raise ValueError(f"invalid domain for {op}")
    reference = _FUNCTIONS[op]
    try:
        _f32(reference(lo))
        _f32(reference(hi))
        pieces, knot = _fit(reference, lo, hi, degree, segments)
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError("domain exceeds fitting range") from exc

    probes = {_f32(lo + (hi - lo) * ((i + 0.5) / samples)) for i in range(samples)}
    probes.update((lo, hi))
    if knot is not None:
        probes.update((_neighbor(knot, -1), knot, _neighbor(knot, 1)))
    errors = [(abs(_evaluate(pieces, knot, x) - reference(x)), x) for x in probes]
    maximum, worst_x = max(errors)
    rms = math.sqrt(math.fsum(e * e for e, _ in errors) / len(errors))
    return SFUApproximation(op, (lo, hi), pieces, knot, len(errors), maximum, rms, worst_x)


# ---------------------------------------------------------------------------
# Unified Parallel Approximation Families: Estrin Poly, 1-Div Pade, VarPro PF
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ApproxPlan:
    """Certified bounded-domain scalar approximation plan (JSON-serializable)."""

    function: str
    family: str
    domain: tuple[float, float]
    tail_clamp: str
    symmetry: str
    degree_p: int
    degree_q: int
    num_terms: int
    center: float
    scale: float
    knot: float | None
    coeffs_p: tuple[float, ...]
    coeffs_p2: tuple[float, ...]
    center2: float
    scale2: float
    coeffs_q: tuple[float, ...]
    poles: tuple[float, ...]
    residues: tuple[float, ...]
    constant: float
    max_abs_err: float
    max_rel_err: float
    rms_err: float
    worst_x: float
    pole_margin: float | None
    fma_ops: int
    sfu_ops: int
    dep_depth: int
    meets_eps: bool
    cert_grid_n: int
    provenance: str = "CERTIFIED_GRID_LINF_FP32"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _as_plan(plan: ApproxPlan | Mapping[str, Any]) -> ApproxPlan:
    if isinstance(plan, ApproxPlan):
        return plan
    d = dict(plan)
    return ApproxPlan(
        function=str(d["function"]),
        family=str(d["family"]),
        domain=(float(d["domain"][0]), float(d["domain"][1])),
        tail_clamp=str(d["tail_clamp"]),
        symmetry=str(d["symmetry"]),
        degree_p=int(d["degree_p"]),
        degree_q=int(d["degree_q"]),
        num_terms=int(d["num_terms"]),
        center=float(d["center"]),
        scale=float(d["scale"]),
        knot=None if d.get("knot") is None else float(d["knot"]),
        coeffs_p=tuple(float(v) for v in d["coeffs_p"]),
        coeffs_p2=tuple(float(v) for v in d.get("coeffs_p2", ())),
        center2=float(d.get("center2", 0.0)),
        scale2=float(d.get("scale2", 1.0)),
        coeffs_q=tuple(float(v) for v in d.get("coeffs_q", ())),
        poles=tuple(float(v) for v in d.get("poles", ())),
        residues=tuple(float(v) for v in d.get("residues", ())),
        constant=float(d.get("constant", 0.0)),
        max_abs_err=float(d["max_abs_err"]),
        max_rel_err=float(d["max_rel_err"]),
        rms_err=float(d["rms_err"]),
        worst_x=float(d["worst_x"]),
        pole_margin=None if d["pole_margin"] is None else float(d["pole_margin"]),
        fma_ops=int(d["fma_ops"]),
        sfu_ops=int(d["sfu_ops"]),
        dep_depth=int(d["dep_depth"]),
        meets_eps=bool(d["meets_eps"]),
        cert_grid_n=int(d.get("cert_grid_n", 4096)),
        provenance=str(d.get("provenance", "CERTIFIED_GRID_LINF_FP32")),
    )


def _resolve_target(
    fn: str | Callable[[float], float],
    domain: tuple[float, float] | None,
) -> tuple[str, Callable[[float], float], tuple[float, float], str, str]:
    if isinstance(fn, str):
        name = fn.strip().lower()
        if name not in _FUNCTIONS:
            raise ValueError(f"Unknown target function {fn!r}; supported: {TARGET_FUNCTIONS}")
        ref = _FUNCTIONS[name]
        default, sym, clamp = _DEFAULTS[name]
        if domain is None:
            domain = default
    elif callable(fn):
        if domain is None:
            raise ValueError("Custom callable requires an explicit domain=(lo, hi)")
        name = str(getattr(fn, "__name__", "custom_fn"))
        ref, sym, clamp = fn, "none", "none"
    else:
        raise TypeError("fn must be a built-in function name or Python callable")

    lo, hi = map(_f32, domain)
    if not lo < hi:
        raise ValueError("domain must increase in FP32")
    if isinstance(fn, str) and name == "reciprocal" and lo <= 0 <= hi:
        raise ValueError("reciprocal domain must exclude zero")
    if lo != -hi:
        sym = "none"

    def checked(x: float) -> float:
        try:
            value = float(ref(x))
            _f32(value)
        except (ValueError, OverflowError, ZeroDivisionError) as exc:
            raise ValueError(f"{name} has no finite FP32 target at x={x}") from exc
        return value  # Preserve the reference precision when measuring error.

    checked(lo)
    checked(hi)
    return name, checked, (lo, hi), sym, clamp


def _cheb_nodes(lo: float, hi: float, n: int) -> list[float]:
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    pts = [mid - half * math.cos(math.pi * (k + 0.5) / n) for k in range(n)]
    pts[0] = lo
    pts[-1] = hi
    return pts


def _cert_grid(lo: float, hi: float, n: int, knot: float | None = None) -> list[float]:
    n_u = max(64, n // 2)
    n_c = max(64, n - n_u)
    pts: set[float] = {_f32(lo), _f32(hi)}
    if lo <= 0.0 <= hi:
        pts.add(0.0)
        pts.add(_neighbor(0.0, 1))
        pts.add(_neighbor(0.0, -1))
    for i in range(n_u):
        pts.add(_f32(lo + (hi - lo) * ((i + 0.5) / n_u)))
    for x in _cheb_nodes(lo, hi, n_c):
        pts.add(_f32(x))
    if knot is not None:
        for s in (1.0, -1.0):
            k = _f32(s * knot)
            if lo <= k <= hi:
                pts.update((_neighbor(k, -1), k, _neighbor(k, 1)))
    return sorted(x for x in pts if lo <= x <= hi)


def _tree_sum(terms: list[Any], add: Callable[[Any, Any], Any]) -> Any:
    """Reduce constant and independent quotients in ceil(log2(N+1)) stages."""
    while len(terms) > 1:
        pairs = [add(terms[i], terms[i + 1]) for i in range(0, len(terms) - 1, 2)]
        if len(terms) % 2:
            pairs.append(terms[-1])
        terms = pairs
    return terms[0]


def _coordinate(plan: ApproxPlan, x: float) -> float:
    if plan.symmetry == "none":
        return x
    if plan.family == "estrin_poly" and plan.symmetry != "even":
        return abs(x)
    return _f32(x * x)


def _normalize(u: float, center: float, scale: float) -> float:
    return _fma32(u, scale, -_f32(center * scale))


def _eval_core_f32(plan: ApproxPlan, x: float) -> float:
    """Evaluate exactly the selected tree, rounding after each FP32 operation."""
    u = _coordinate(plan, x)
    if plan.family == "estrin_poly":
        if plan.knot is not None and u >= plan.knot:
            v = _eval_estrin_f32(plan.coeffs_p2, _normalize(u, plan.center2, plan.scale2))
        else:
            v = _eval_estrin_f32(plan.coeffs_p, _normalize(u, plan.center, plan.scale))
    elif plan.family == "pade_1div":
        t = _normalize(u, plan.center, plan.scale)
        v = _div32(_eval_estrin_f32(plan.coeffs_p, t), _eval_estrin_f32(plan.coeffs_q, t))
    elif plan.family == "partial_fraction_varpro":
        terms = [plan.constant] + [
            _div32(a, _f32(u + b)) for a, b in zip(plan.residues, plan.poles, strict=True)
        ]
        v = _tree_sum(terms, lambda a, b: _f32(a + b))
    else:
        raise ValueError(f"Unknown approximation family {plan.family!r}")

    if plan.symmetry == "odd":
        return _f32(x * v)
    if plan.symmetry == "half_plus_odd":
        return _fma32(x, v, 0.5)
    if plan.symmetry == "x_half_plus_odd":
        return _fma32(x, _f32(x * v), _f32(0.5 * x))
    return v


def eval_approx_scalar(plan: ApproxPlan | Mapping[str, Any], x: float) -> float:
    """Evaluate a synthesized approximation plan on a single FP32 scalar."""
    p = _as_plan(plan)
    lo, hi = p.domain
    xf = _f32(x)
    if not lo <= xf <= hi:
        if p.tail_clamp == "unit_signed":
            return -1.0 if xf < lo else 1.0
        if p.tail_clamp == "unit_01":
            return 0.0 if xf < lo else 1.0
        if p.tail_clamp == "relu_linear":
            return 0.0 if xf < lo else xf
        raise ValueError("input outside approximation domain")
    return _eval_core_f32(p, xf)


def eval_approx_torch(plan: ApproxPlan | Mapping[str, Any], x: Any) -> Any:
    """Replay in FP32 and return the input dtype. Backend rounding can vary.

    Out-of-domain lanes without an explicit tail produce NaN.
    """
    import torch

    p = _as_plan(plan)
    if not x.is_floating_point():
        raise TypeError("expected a floating-point tensor")
    xf = x.to(torch.float32)
    lo, hi = p.domain
    xc = torch.clamp(xf, min=lo, max=hi) if p.tail_clamp != "none" else xf
    if p.symmetry == "none":
        u = xc
    elif p.family == "estrin_poly" and p.symmetry != "even":
        u = xc.abs()
    else:
        u = xc * xc

    def constant(c: float) -> Any:
        return u.new_tensor(c)

    def normalize(center: float, scale: float) -> Any:
        return torch.addcmul(constant(-_f32(center * scale)), u, constant(scale))

    def estrin(coeffs: Sequence[float], t: Any) -> Any:
        level = [constant(c) for c in coeffs]
        while len(level) > 1:
            level = [
                torch.addcmul(level[i], level[i + 1], t) if i + 1 < len(level) else level[i]
                for i in range(0, len(level), 2)
            ]
            if len(level) > 1:
                t = t * t
        return level[0]

    if p.family == "estrin_poly":
        v = estrin(p.coeffs_p, normalize(p.center, p.scale))
        if p.knot is not None:
            right = estrin(p.coeffs_p2, normalize(p.center2, p.scale2))
            v = torch.where(u >= p.knot, right, v)
    elif p.family == "pade_1div":
        t = normalize(p.center, p.scale)
        v = estrin(p.coeffs_p, t) / estrin(p.coeffs_q, t)
    elif p.family == "partial_fraction_varpro":
        terms = [constant(p.constant)] + [
            constant(a) / (u + b) for a, b in zip(p.residues, p.poles, strict=True)
        ]
        v = _tree_sum(terms, lambda a, b: a + b)
    else:
        raise ValueError(f"Unknown approximation family {p.family!r}")

    if p.symmetry == "odd":
        y = xc * v
    elif p.symmetry == "half_plus_odd":
        y = torch.addcmul(constant(0.5), xc, v)
    elif p.symmetry == "x_half_plus_odd":
        y = torch.addcmul(0.5 * xc, xc, xc * v)
    else:
        y = v

    if p.tail_clamp == "unit_signed":
        y = torch.where(xf < lo, -1.0, torch.where(xf > hi, 1.0, y))
    elif p.tail_clamp == "unit_01":
        y = torch.where(xf < lo, 0.0, torch.where(xf > hi, 1.0, y))
    elif p.tail_clamp == "relu_linear":
        y = torch.where(xf < lo, 0.0, torch.where(xf > hi, xf, y))
    else:
        y = torch.where((xf >= lo) & (xf <= hi), y, float("nan"))
    return y.to(x.dtype)


def _certify_plan(
    plan: ApproxPlan,
    ref: Callable[[float], float],
    max_abs_budget: float,
    cert_grid_n: int,
) -> ApproxPlan:
    lo, hi = plan.domain
    grid = _cert_grid(lo, hi, cert_grid_n, plan.knot)
    max_abs = 0.0
    max_rel = 0.0
    sq_sum = 0.0
    worst_x = grid[0]
    for x in grid:
        y_ref = ref(x)
        y_hat = eval_approx_scalar(plan, x)
        err = abs(y_hat - y_ref)
        if err > max_abs:
            max_abs = err
            worst_x = x
        rel = err / max(abs(y_ref), 1e-6)
        if rel > max_rel:
            max_rel = rel
        sq_sum += err * err
    rms = math.sqrt(sq_sum / len(grid))
    return replace(
        plan, max_abs_err=max_abs, max_rel_err=max_rel, rms_err=rms, worst_x=worst_x,
        meets_eps=max_abs <= max_abs_budget, cert_grid_n=len(grid),
    )


def _fit_poly_minimax_on_interval(
    xs: list[float],
    ys: list[float],
    degree: int,
    lo: float,
    hi: float,
    iters: int = 7,
) -> tuple[float, float, tuple[float, ...], float]:
    """Fit ascending polynomial in normalized t = (x - center) * scale via Lawson IRLS."""
    center = 0.5 * (lo + hi)
    radius = max(0.5 * (hi - lo), 1e-9)
    scale = 1.0 / radius
    ts = [(x - center) * scale for x in xs]
    design = [[t**k for k in range(degree + 1)] for t in ts]
    weights = [1.0] * len(xs)
    best_coeffs: list[float] | None = None
    best_max = math.inf
    for _ in range(iters):
        sol = _weighted_lstsq(design, ys, weights, ridge=1e-13)
        if sol is None:
            break
        res = [abs(math.fsum(sol[k] * row[k] for k in range(degree + 1)) - y) for row, y in zip(design, ys)]
        cur_max = max(res)
        if cur_max < best_max:
            best_max = cur_max
            best_coeffs = sol
        mean_r = max(math.fsum(res) / len(res), 1e-12)
        weights = [min(1e4, max(1e-3, w * ((r + 0.05 * mean_r) / mean_r) ** 0.65)) for w, r in zip(weights, res)]
    if best_coeffs is None:
        raise ValueError("polynomial fit has no finite solution")
    return _f32(center), _f32(scale), tuple(_f32(c) for c in best_coeffs), best_max


def _odd_quotient(ref: Callable[[float], float], sym: str, x: float) -> float:
    """Compute odd(x) / x safely at x -> 0 using analytic limit or finite diff."""
    if abs(x) < 1e-5:
        h = 1e-4
        if sym == "odd":
            return (ref(h) - ref(-h)) / (2.0 * h)
        if sym == "half_plus_odd":
            return ((ref(h) - 0.5) - (ref(-h) - 0.5)) / (2.0 * h)
        # x_half_plus_odd: f(x) = 0.5*x + x^2 * g(x) => g(0) = (f(h) + f(-h)) / (2 h^2)
        return (ref(h) + ref(-h)) / (2.0 * h * h)
    if sym == "odd":
        return ref(x) / x
    if sym == "half_plus_odd":
        return (ref(x) - 0.5) / x
    return (ref(x) - 0.5 * x) / (x * x)


def _synthesize_estrin_poly(
    name: str,
    ref: Callable[[float], float],
    domain: tuple[float, float],
    sym: str,
    clamp: str,
    max_abs_err: float,
    max_degree: int,
    cert_grid_n: int,
) -> ApproxPlan:
    lo, hi = domain
    folded = sym in ("odd", "half_plus_odd", "x_half_plus_odd")
    if folded:
        lo = 0.0
    elif sym == "even":
        lo, hi = 0.0, _f32(hi * hi)

    def target(u: float) -> float:
        if folded:
            return _odd_quotient(ref, sym, u)
        return ref(math.sqrt(u) if sym == "even" else u)

    def fit(left: float, right: float, degree: int, n: int) -> tuple[float, float, tuple[float, ...]]:
        us = _cheb_nodes(left, right, n)
        center, scale, coeffs, _ = _fit_poly_minimax_on_interval(
            us, [target(u) for u in us], degree, left, right
        )
        return center, scale, coeffs

    def candidate(degree: int, knot: float | None) -> ApproxPlan:
        c2, s2, cp2 = 0.0, 1.0, ()
        if knot is None:
            c1, s1, cp1 = fit(lo, hi, degree, 180 if sym == "none" else 160)
        else:
            c1, s1, cp1 = fit(lo, knot, degree, 96)
            c2, s2, cp2 = fit(knot, hi, degree, 96)
        ops, depth = _estrin_fma_and_depth(len(cp1))
        # Split expressions select coefficients and normalization constants
        # before a single tree. Compare/select are not FP32 arithmetic.
        extra = 1 + int(sym == "even") + int(folded) + 2 * int(sym == "x_half_plus_odd")
        plan = ApproxPlan(
            function=name, family="estrin_poly", domain=domain, tail_clamp=clamp,
            symmetry=sym, degree_p=degree, degree_q=0, num_terms=len(cp1),
            center=c1, scale=s1, knot=knot, coeffs_p=cp1, coeffs_p2=cp2,
            center2=c2, scale2=s2, coeffs_q=(), poles=(), residues=(), constant=0.0,
            max_abs_err=math.inf, max_rel_err=math.inf, rms_err=math.inf, worst_x=0.0,
            pole_margin=None, fma_ops=ops + extra, sfu_ops=0,
            dep_depth=depth + extra - int(sym == "x_half_plus_odd") + 2 * int(knot is not None),
            meets_eps=False, cert_grid_n=cert_grid_n,
        )
        return _certify_plan(plan, ref, max_abs_err, cert_grid_n)

    best = candidate(2, None)
    for degree in range(3, min(max_degree, 9) + 1):
        if best.meets_eps:
            return best
        best = min(best, candidate(degree, None), key=lambda p: p.max_abs_err)
    if best.meets_eps or sym == "even":
        return best

    fractions = (0.28, 0.36, 0.44, 0.52, 0.62) if folded else (0.30, 0.42, 0.50, 0.58, 0.70)
    knots = [_f32(lo + (hi - lo) * frac) for frac in fractions]
    for degree in range(3, min(max_degree, 7) + 1):
        for knot in knots:
            if lo < knot < hi:
                best = min(best, candidate(degree, knot), key=lambda p: p.max_abs_err)
        if best.meets_eps:
            break
    return best


def _fit_pade_sk(
    ts: list[float],
    ys: list[float],
    dp: int,
    dq: int,
    iters: int = 8,
) -> tuple[tuple[float, ...], tuple[float, ...], float] | None:
    """Sanathanan-Koerner + Lawson minimax rational fit P(t)/Q(t) with Q(0)=1."""
    m = len(ts)
    q_vals = [1.0] * m
    lawson_w = [1.0] * m
    best_p: list[float] | None = None
    best_q: list[float] | None = None
    best_err = math.inf

    for _ in range(iters):
        design: list[list[float]] = []
        rhs: list[float] = []
        weights: list[float] = []
        for i in range(m):
            t = ts[i]
            yi = ys[i]
            row = [t**k for k in range(dp + 1)] + [-(yi * (t**k)) for k in range(1, dq + 1)]
            design.append(row)
            rhs.append(yi)
            inv_q = 1.0 / max(abs(q_vals[i]), 0.05)
            weights.append(lawson_w[i] * inv_q * inv_q)
        sol = _weighted_lstsq(design, rhs, weights, ridge=1e-12)
        if sol is None:
            break
        cp = sol[: dp + 1]
        cq = [1.0, *sol[dp + 1 :]]
        q_new = [math.fsum(cq[k] * (t**k) for k in range(dq + 1)) for t in ts]
        min_q = min(q_new)
        if min_q < 0.05:
            continue
        p_new = [math.fsum(cp[k] * (t**k) for k in range(dp + 1)) for t in ts]
        errs = [abs(pv / qv - yv) for pv, qv, yv in zip(p_new, q_new, ys)]
        cur_max = max(errs)
        if cur_max < best_err:
            best_err = cur_max
            best_p, best_q = cp, cq
        q_vals = q_new
        mean_e = max(math.fsum(errs) / m, 1e-12)
        lawson_w = [min(1e3, max(1e-3, w * ((e + 0.05 * mean_e) / mean_e) ** 0.5)) for w, e in zip(lawson_w, errs)]

    if best_p is None or best_q is None:
        return None
    cp32 = tuple(_f32(c) for c in best_p)
    cq32 = tuple(_f32(c) for c in best_q)
    # Re-verify denominator margin in FP32 across dense t grid in [-1, 1]
    min_q32 = min(_eval_estrin_f32(cq32, -1.0 + 2.0 * i / 512) for i in range(513))
    if min_q32 < 0.05:
        return None
    return cp32, cq32, float(min_q32)


def _synthesize_pade_1div(
    name: str,
    ref: Callable[[float], float],
    domain: tuple[float, float],
    sym: str,
    clamp: str,
    max_abs_err: float,
    max_degree: int,
    cert_grid_n: int,
) -> ApproxPlan | None:
    lo, hi = domain
    if sym in ("odd", "half_plus_odd", "x_half_plus_odd"):
        u_lo, u_hi = 0.0, _f32(hi * hi)
        us = _cheb_nodes(u_lo, u_hi, 160)
        ys = [_odd_quotient(ref, sym, math.sqrt(max(0.0, u))) for u in us]
        center, scale = _f32(0.5 * (u_lo + u_hi)), _f32(2.0 / max(u_hi - u_lo, 1e-9))
        ts = [(u - center) * scale for u in us]
        extra_fma = 5 if sym == "x_half_plus_odd" else 3
        extra_depth = 4 if sym == "x_half_plus_odd" else 3
    elif sym == "even":
        u_lo, u_hi = 0.0, _f32(hi * hi)
        us = _cheb_nodes(u_lo, u_hi, 160)
        ys = [ref(math.sqrt(max(0.0, u))) for u in us]
        center, scale = _f32(0.5 * (u_lo + u_hi)), _f32(2.0 / max(u_hi - u_lo, 1e-9))
        ts = [(u - center) * scale for u in us]
        extra_fma, extra_depth = 2, 2
    else:
        xs = _cheb_nodes(lo, hi, 180)
        ys = [ref(x) for x in xs]
        center, scale = _f32(0.5 * (lo + hi)), _f32(2.0 / max(hi - lo, 1e-9))
        ts = [(x - center) * scale for x in xs]
        extra_fma, extra_depth = 1, 1

    # Check the actual normalized FP32 grid too. The affine map can round
    # outside [-1, 1], especially for narrow domains away from the origin.
    grid = _cert_grid(lo, hi, cert_grid_n)
    cert_ts = [_normalize(x if sym == "none" else _f32(x * x), center, scale) for x in grid]
    best_plan: ApproxPlan | None = None
    cap_total = min(max_degree, 8)
    for total_deg in range(2, cap_total + 1):
        for dq in range(1, min(total_deg, 4) + 1):
            dp = total_deg - dq
            if dp < 1:
                continue
            fit = _fit_pade_sk(ts, ys, dp, dq)
            if fit is None:
                continue
            cp, cq, margin = fit
            margin = min(margin, min(_eval_estrin_f32(cq, t) for t in cert_ts))
            if margin < 0.05:
                continue
            fp, dep_p = _estrin_fma_and_depth(len(cp))
            fq, dep_q = _estrin_fma_and_depth(len(cq))
            cand = ApproxPlan(
                function=name, family="pade_1div", domain=domain, tail_clamp=clamp,
                symmetry=sym, degree_p=dp, degree_q=dq, num_terms=len(cp) + len(cq),
                center=center, scale=scale, knot=None, coeffs_p=cp, coeffs_p2=(),
                center2=0.0, scale2=1.0, coeffs_q=cq, poles=(), residues=(), constant=0.0,
                max_abs_err=math.inf, max_rel_err=math.inf, rms_err=math.inf, worst_x=0.0,
                pole_margin=margin, fma_ops=fp + fq + extra_fma, sfu_ops=1,
                dep_depth=max(dep_p, dep_q) + 1 + extra_depth, meets_eps=False,
                cert_grid_n=cert_grid_n,
            )
            cert = _certify_plan(cand, ref, max_abs_err, cert_grid_n)
            if best_plan is None or cert.max_abs_err < best_plan.max_abs_err:
                best_plan = cert
            if cert.meets_eps:
                return cert
    return best_plan


def _varpro_pf_solve(
    us: list[float],
    ys: list[float],
    poles: list[float],
    min_b: float,
    *,
    allow_right: bool = False,
    min_margin: float | None = None,
) -> tuple[float, float, list[float], float] | None:
    """Inner regularized linear least squares for C + sum_i A_i / (u + B_i).

    When ``allow_right`` is False (default), enforces left-side poles
    ``B_i >= min_b`` with ``u + B_i > 0``. When True, allows poles on either
    side strictly outside ``[min(us), max(us)]`` with ``|u + B_i| >= min_margin``
    and no zero-crossing on the interval.
    """
    n = len(poles)
    if not poles or not us or len(us) != len(ys):
        return None
    u_min = min(us)
    u_max = max(us)
    if allow_right:
        pad = 0.05 if min_margin is None else min_margin
        for b in poles:
            if not math.isfinite(b):
                return None
            lo_d, hi_d = u_min + b, u_max + b
            if (lo_d <= 0.0 <= hi_d) or min(abs(lo_d), abs(hi_d)) < pad:
                return None
        margin = min(min(abs(u_min + b), abs(u_max + b)) for b in poles)
    else:
        if any(not math.isfinite(b) or b < min_b or u_min + b <= 0 for b in poles):
            return None
        margin = u_min + min(poles)
    # Keep distinct poles to prevent singular Cauchy columns.
    sp = sorted(poles)
    for i in range(n - 1):
        if abs(sp[i + 1] - sp[i]) < 1e-3 * max(1.0, abs(sp[i])):
            return None
    design = [[1.0, *(1.0 / (u + b) for b in poles)] for u in us]
    sol = _weighted_lstsq(design, ys, ridge=1e-11)
    if sol is None:
        return None
    c0 = sol[0]
    residues = sol[1:]
    max_err = max(
        abs(c0 + math.fsum(a / (u + b) for a, b in zip(residues, poles)) - y)
        for u, y in zip(us, ys)
    )
    return max_err, c0, residues, margin


def _synthesize_partial_fraction_varpro(
    name: str,
    ref: Callable[[float], float],
    domain: tuple[float, float],
    sym: str,
    clamp: str,
    max_abs_err: float,
    cert_grid_n: int,
    max_degree: int = 6,
) -> ApproxPlan | None:
    """Variable Projection (VarPro) parallel partial-fraction C + sum A_i / (u + B_i)."""
    lo, hi = domain
    if sym in ("odd", "half_plus_odd", "x_half_plus_odd"):
        u_lo, u_hi = 0.0, _f32(hi * hi)
        us = _cheb_nodes(u_lo, u_hi, 128)
        ys = [_odd_quotient(ref, sym, math.sqrt(max(0.0, u))) for u in us]
        extra_fma = 4 if sym == "x_half_plus_odd" else 2
    elif sym == "even":
        u_lo, u_hi = 0.0, _f32(hi * hi)
        us = _cheb_nodes(u_lo, u_hi, 128)
        ys = [ref(math.sqrt(max(0.0, u))) for u in us]
        extra_fma = 1
    else:
        u_lo, u_hi = lo, hi
        us = _cheb_nodes(u_lo, u_hi, 128)
        ys = [ref(u) for u in us]
        extra_fma = 0

    span = max(u_hi - u_lo, 1e-3)
    pole_pad = max(0.15, 0.08 * span)
    min_b = -u_lo + pole_pad  # left poles: u + B_i >= pole_pad > 0
    max_b = -u_hi - pole_pad  # right poles: u + B_i <= -pole_pad < 0
    best_plan: ApproxPlan | None = None

    def _decode(zs: list[float], signs: list[int]) -> list[float]:
        return [
            (min_b + math.exp(z)) if s > 0 else (max_b - math.exp(z))
            for z, s in zip(zs, signs)
        ]

    for n_terms in range(2, min(max_degree, 6) + 1):
        side_configs: list[list[int]] = [[1] * n_terms]
        if sym == "none":
            side_configs.append([-1] * n_terms)
            if n_terms >= 3:
                n_left = n_terms // 2
                side_configs.append([1] * n_left + [-1] * (n_terms - n_left))

        # Multi-start geometric pole spacing strictly outside the domain.
        for signs in side_configs:
            allow_right = any(s < 0 for s in signs)
            for scale_mult in (0.35, 1.0, 2.5):
                left_k, right_k = 0, 0
                n_left = sum(1 for s in signs if s > 0)
                n_right = n_terms - n_left
                zs: list[float] = []
                for s in signs:
                    if s > 0:
                        k, tot = left_k, max(1, n_left)
                        left_k += 1
                    else:
                        k, tot = right_k, max(1, n_right)
                        right_k += 1
                    off = scale_mult * span * ((2.6**k - 1.0) / max(1.0, 2.6**tot - 1.0) + 0.05 * k)
                    zs.append(math.log(max(off, 1e-3)))
                cur = _varpro_pf_solve(
                    us, ys, _decode(zs, signs), min_b,
                    allow_right=allow_right, min_margin=0.05,
                )
                if cur is None:
                    continue
                step = 0.6
                for _ in range(18):
                    improved = False
                    for idx in range(n_terms):
                        for delta in (-step, step):
                            cand_z = zs[:]
                            cand_z[idx] += delta
                            trial = _varpro_pf_solve(
                                us, ys, _decode(cand_z, signs), min_b,
                                allow_right=allow_right, min_margin=0.05,
                            )
                            if trial is not None and trial[0] < cur[0] * 0.999:
                                zs = cand_z
                                cur = trial
                                improved = True
                                break
                    if not improved:
                        step *= 0.55
                        if step < 0.03:
                            break
                cur_poles = _decode(zs, signs)
                # Cancellation can reverse the ranking after FP32 quantization.
                # Replay every refined start before choosing a winner.
                _, c0, residues, _ = cur
                p32 = tuple(_f32(b) for b in cur_poles)
                r32 = tuple(_f32(a) for a in residues)
                c32 = _f32(c0)
                # Re-check FP32 denominator strictly singularity-free across [u_lo, u_hi].
                if len(set(p32)) != n_terms:
                    continue
                if any(_f32(u_lo + b) <= 0.0 <= _f32(u_hi + b) for b in p32):
                    continue
                margin32 = min(
                    min(abs(_f32(u_lo + b)), abs(_f32(u_hi + b))) for b in p32
                )
                if margin32 < 0.05:
                    continue
                # The half-x product can run in parallel with the division tree.
                extra_depth = extra_fma - int(sym == "x_half_plus_odd")
                cand = ApproxPlan(
                    function=name, family="partial_fraction_varpro", domain=domain, tail_clamp=clamp,
                    symmetry=sym, degree_p=0, degree_q=n_terms, num_terms=n_terms,
                    center=0.0, scale=1.0, knot=None, coeffs_p=(), coeffs_p2=(),
                    center2=0.0, scale2=1.0, coeffs_q=(), poles=p32, residues=r32, constant=c32,
                    max_abs_err=math.inf, max_rel_err=math.inf, rms_err=math.inf, worst_x=0.0,
                    pole_margin=float(margin32), fma_ops=2 * n_terms + extra_fma, sfu_ops=n_terms,
                    dep_depth=2 + math.ceil(math.log2(n_terms + 1)) + extra_depth,
                    meets_eps=False, cert_grid_n=cert_grid_n,
                )
                cert = _certify_plan(cand, ref, max_abs_err, cert_grid_n)
                if best_plan is None or cert.max_abs_err < best_plan.max_abs_err:
                    best_plan = cert
            if best_plan is not None and best_plan.meets_eps:
                return best_plan
    return best_plan


def synthesize_scalar_approx(
    fn: str | Callable[[float], float],
    *,
    domain: tuple[float, float] | None = None,
    max_abs_err: float = 1e-3,
    families: Sequence[str] = APPROX_FAMILIES,
    max_degree: int = 11,
    cert_grid_n: int = 4096,
) -> dict[str, Any]:
    """Return the sampled FP32 error and cost of each feasible family.

    max_degree bounds polynomial degree, total Padé degree or pole count.
    Search caps are 9 (7 per split piece), 8 and 6 respectively. If no
    plan meets the budget, return the closest miss with meets_eps=False.
    """
    if isinstance(max_abs_err, bool) or not (math.isfinite(max_abs_err) and max_abs_err > 0):
        raise ValueError("max_abs_err must be finite and positive")
    if type(max_degree) is not int or max_degree < 2:
        raise ValueError("max_degree must be an integer >= 2")
    if type(cert_grid_n) is not int or not 1 <= cert_grid_n <= 1_000_000:
        raise ValueError("cert_grid_n must be an integer in [1, 1000000]")
    if not families or isinstance(families, str) or any(f not in APPROX_FAMILIES for f in families):
        raise ValueError(f"expected a nonempty sequence of families from {APPROX_FAMILIES}")
    name, ref, dom, sym, clamp = _resolve_target(fn, domain)
    plans: list[ApproxPlan] = []
    best_by_family: dict[str, dict[str, Any]] = {}

    for fam in dict.fromkeys(families):
        if fam == "estrin_poly":
            p = _synthesize_estrin_poly(name, ref, dom, sym, clamp, max_abs_err, max_degree, cert_grid_n)
        elif fam == "pade_1div":
            p = _synthesize_pade_1div(name, ref, dom, sym, clamp, max_abs_err, max_degree, cert_grid_n)
        else:
            p = _synthesize_partial_fraction_varpro(
                name, ref, dom, sym, clamp, max_abs_err, cert_grid_n, max_degree
            )
        if p is not None:
            plans.append(p)
            best_by_family[fam] = p.to_dict()

    if not plans:
        raise RuntimeError(f"No valid approximation synthesized for {name!r} on {dom}")

    def _gpu_rank(p: ApproxPlan) -> tuple[int, float, float]:
        # On GPU, 1 SFU costs ~8x an FMA; prefer meeting eps, then lowest SFU+FMA proxy.
        cost = p.sfu_ops * 8.0 + p.fma_ops
        return (0, cost, p.max_abs_err) if p.meets_eps else (1, p.max_abs_err, cost)

    def _npu_rank(p: ApproxPlan) -> tuple[int, float, float]:
        # On parallel-divider / systolic NPU without fast exp2, prefer low depth and error.
        return (0, p.dep_depth, p.max_abs_err) if p.meets_eps else (1, p.max_abs_err, p.dep_depth)

    best_gpu = min(plans, key=_gpu_rank)
    best_npu = min(plans, key=_npu_rank)
    feasible = [p for p in plans if p.meets_eps]
    recommended_gpu = min(feasible, key=_gpu_rank).to_dict() if feasible else None
    recommended_npu = min(feasible, key=_npu_rank).to_dict() if feasible else None
    return {
        "kind": "scalar_approx_synthesis",
        "function": name,
        "domain": list(dom),
        "target_max_abs_err": float(max_abs_err),
        "plans": [p.to_dict() for p in sorted(plans, key=_gpu_rank)],
        "best_by_family": best_by_family,
        "best_gpu": best_gpu.to_dict(),
        "best_npu": best_npu.to_dict(),
        "recommended_gpu": recommended_gpu,
        "recommended_npu": recommended_npu,
    }


def compare_scalar_approx_on_gpu(
    fn: str | Callable[[float], float],
    gpu: Any = "rtx5090_measured",
    *,
    domain: tuple[float, float] | None = None,
    max_abs_err: float = 1e-3,
    n_elements: int = 1_048_576,
    ops_per_elem: int = 1,
    bytes_per_elem: int = 4,
    families: Sequence[str] = APPROX_FAMILIES,
    max_degree: int = 11,
) -> dict[str, Any]:
    """Model idealized throughput, not measured GPU latency.

    Each FP32 add, multiply or FMA consumes one arithmetic slot. One division
    costs one SFU slot here, without the fast-math multiplier. Actual lowering
    may require more instructions. Baseline errors are illustrative assumptions.
    """
    from proofline.hardware.devices import GPU, parse_device_spec

    for key, value, minimum in (
        ("n_elements", n_elements, 1), ("ops_per_elem", ops_per_elem, 1),
        ("bytes_per_elem", bytes_per_elem, 0),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    dev: GPU = gpu if isinstance(gpu, GPU) else parse_device_spec(str(gpu))[0]
    synth = synthesize_scalar_approx(
        fn, domain=domain, max_abs_err=max_abs_err, families=families, max_degree=max_degree
    )
    fn_name = synth["function"]
    f_alu = max(float(dev.peak_flops("fp32")), 1.0)
    f_sfu = max(float(dev.sfu_flops()), 1.0)
    bw = max(float(dev.BW), 1.0)
    n_el, k_ops = n_elements, ops_per_elem
    # 1 read + 1 write of bytes_per_elem
    hbm_bytes = float(n_el * 2 * bytes_per_elem)
    t_mem_us = (hbm_bytes / bw) * 1e6

    libm_fma, libm_sfu, fast_fma, fast_sfu = _BASELINE_COSTS.get(fn_name, (4, 2, 2, 1))
    sfu_fast_mult = max(1.0, float(getattr(dev, "sfu_approx_multiplier", 1.5)))

    def _row(
        label: str,
        fma_ops: int,
        sfu_ops: int,
        *,
        sfu_mult: float = 1.0,
        max_err: float = 0.0,
        provenance: str = "ASSUMED_BASELINE_ERROR",
        dep_depth: int = 0,
    ) -> dict[str, Any]:
        # Each FP32 FMA performs 2 FLOPs on the FP32 ALU.
        t_alu_us = (float(n_el * k_ops * fma_ops * 2) / f_alu) * 1e6
        t_sfu_us = (float(n_el * k_ops * sfu_ops) / (f_sfu * sfu_mult)) * 1e6
        t_tot_us = max(t_alu_us, t_sfu_us, t_mem_us)
        binding = (
            "memory"
            if t_mem_us >= max(t_alu_us, t_sfu_us)
            else ("sfu" if t_sfu_us >= t_alu_us else "alu_fma")
        )
        return {
            "method": label,
            "fma_ops": fma_ops,
            "sfu_ops": sfu_ops,
            "dep_depth": dep_depth,
            "max_abs_err": max_err,
            "meets_eps": max_err <= max_abs_err,
            "provenance": provenance,
            "t_alu_us": t_alu_us,
            "t_sfu_us": t_sfu_us,
            "t_mem_us": t_mem_us,
            "t_total_us": t_tot_us,
            "binding": binding,
        }

    base_libm = _row("baseline_libm", libm_fma, libm_sfu, sfu_mult=1.0, max_err=1e-7)
    base_fast = _row(
        "fast_exp2_sfu", fast_fma, fast_sfu, sfu_mult=sfu_fast_mult, max_err=2e-6
    )
    rows: list[dict[str, Any]] = [base_libm, base_fast]
    for plan_dict in synth["plans"]:
        rows.append(
            _row(
                str(plan_dict["family"]),
                int(plan_dict["fma_ops"]),
                int(plan_dict["sfu_ops"]),
                # div_rn has no fast-math throughput credit.
                max_err=float(plan_dict["max_abs_err"]),
                provenance=str(plan_dict["provenance"]),
                dep_depth=int(plan_dict["dep_depth"]),
            )
        )

    for r in rows:
        r["speedup_vs_libm"] = round(base_libm["t_total_us"] / r["t_total_us"], 4)
        r["speedup_vs_fast_sfu"] = round(base_fast["t_total_us"] / r["t_total_us"], 4)

    admissible = [r for r in rows if r["meets_eps"]]
    rec_row = min(admissible, key=lambda r: (r["t_total_us"], r["max_abs_err"])) if admissible else None
    rec_speedup_fast = (
        round(base_fast["t_total_us"] / rec_row["t_total_us"], 4)
        if rec_row is not None and rec_row["t_total_us"] < base_fast["t_total_us"]
        else 1.0
    )

    estrin_row = next((r for r in rows if r["method"] == "estrin_poly"), None)
    pf_row = next((r for r in rows if r["method"] == "partial_fraction_varpro"), None)
    notes: list[str] = []
    if rec_row is None:
        notes.append(
            "No candidate satisfies target_max_abs_err; keep original execution path."
        )
    elif base_libm["binding"] == "memory":
        notes.append(
            "HBM memory-bound baseline. Removing SFU work cannot lower the memory floor."
        )
    elif (
        base_fast["binding"] == "sfu" and estrin_row is not None
        and estrin_row["meets_eps"] and estrin_row["t_total_us"] < base_fast["t_total_us"]
    ):
        notes.append(
            f"SFU-bound regime: estrin_poly removes {base_fast['sfu_ops']} SFU op(s) -> {estrin_row['speedup_vs_fast_sfu']:.2f}x vs fast_exp2_sfu."
        )
    if pf_row is not None:
        notes.append(
            f"partial_fraction_varpro charges {pf_row['sfu_ops']} reciprocal(s) per evaluation. "
            "The model assumes independent dividers and omits instruction lowering overhead."
        )

    return {
        "kind": "scalar_approx_gpu_comparison",
        "cost_model": "idealized_roofline",
        "function": fn_name,
        "device": dev.name,
        "arch": dev.arch,
        "alu_to_sfu_ratio": round(f_alu / f_sfu, 2),
        "n_elements": n_el,
        "ops_per_elem": k_ops,
        "bytes_per_elem": int(bytes_per_elem),
        "target_max_abs_err": float(max_abs_err),
        "admissible_methods": [r["method"] for r in admissible],
        "recommended_method": rec_row["method"] if rec_row is not None else None,
        "recommended_speedup_vs_fast_sfu": rec_speedup_fast,
        "rows": rows,
        "regime_note": " ".join(notes),
        "synthesis": synth,
    }


def _accelerator_class(vendor: str) -> str:
    v = vendor.lower().strip()
    if v == "nvidia":
        return "cuda_gpu"
    if v == "amd":
        return "rocm_gpu"
    if v in ("huawei", "habana"):
        return "npu"
    if v == "google":
        return "tpu"
    if v == "apple":
        return "apple_gpu"
    if v == "intel":
        return "xpu_gpu"
    if v == "cpu":
        return "cpu"
    return "accelerator"


def compare_scalar_approx_on_accelerator(
    fn: str | Callable[[float], float],
    device: Any = "ascend_910b",
    *,
    domain: tuple[float, float] | None = None,
    max_abs_err: float = 1e-3,
    n_elements: int = 1_048_576,
    ops_per_elem: int = 1,
    bytes_per_elem: int = 4,
    families: Sequence[str] = APPROX_FAMILIES,
    max_degree: int = 11,
    has_fast_exp2: bool | None = None,
    parallel_dividers: int = 1,
    latency_sensitive: bool = False,
    div_rn_sfu_weight: float | None = None,
) -> dict[str, Any]:
    """Compare scalar approximation families across CUDA, ROCm, NPU, TPU, XPU, Apple & CPU.

    Honors each architecture's `approximate_exp` flag (not assuming NVIDIA fast `ex2.approx`
    on NPUs/TPUs/CPUs unless present or requested) and optionally models parallel reciprocal
    lanes (`parallel_dividers > 1`) for systolic/vector NPU pipelines where independent
    partial-fraction poles can issue concurrently. On NVIDIA CUDA GPUs, IEEE `div.rn.f32`
    is an iterative sequence (~2.3x slower than `ex2.approx` on calibrated SM75 silicon);
    `div_rn_sfu_weight` defaults to 2.3 on `cuda_gpu` and 1.0 elsewhere unless overridden.
    """
    from proofline.hardware.arch_specs import get_arch_capability
    from proofline.hardware.devices import GPU, parse_device_spec

    for key, value, minimum in (
        ("n_elements", n_elements, 1),
        ("ops_per_elem", ops_per_elem, 1),
        ("bytes_per_elem", bytes_per_elem, 0),
        ("parallel_dividers", parallel_dividers, 1),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if div_rn_sfu_weight is not None and (
        isinstance(div_rn_sfu_weight, bool)
        or not isinstance(div_rn_sfu_weight, (int, float))
        or not math.isfinite(float(div_rn_sfu_weight))
        or float(div_rn_sfu_weight) <= 0.0
    ):
        raise ValueError("div_rn_sfu_weight must be a positive finite number")
    dev: GPU = device if isinstance(device, GPU) else parse_device_spec(str(device))[0]
    cap = get_arch_capability(dev)
    accel_class = _accelerator_class(cap.vendor)
    fast_exp2_available = bool(cap.approximate_exp) if has_fast_exp2 is None else bool(has_fast_exp2)
    div_weight = (
        float(div_rn_sfu_weight)
        if div_rn_sfu_weight is not None
        else (2.3 if accel_class == "cuda_gpu" else 1.0)
    )

    synth = synthesize_scalar_approx(
        fn, domain=domain, max_abs_err=max_abs_err, families=families, max_degree=max_degree
    )
    fn_name = synth["function"]
    f_alu = max(float(dev.peak_flops("fp32")), 1.0)
    f_sfu = max(float(dev.sfu_flops()), 1.0)
    bw = max(float(dev.BW), 1.0)
    n_el, k_ops = n_elements, ops_per_elem
    hbm_bytes = float(n_el * 2 * bytes_per_elem)
    t_mem_us = (hbm_bytes / bw) * 1e6

    libm_fma, libm_sfu, fast_fma, fast_sfu = _BASELINE_COSTS.get(fn_name, (4, 2, 2, 1))
    sfu_fast_mult = max(1.0, float(getattr(dev, "sfu_approx_multiplier", 1.5)))

    def _row(
        label: str,
        fma_ops: int,
        sfu_ops: int,
        *,
        effective_sfu_ops: float | None = None,
        sfu_mult: float = 1.0,
        max_err: float = 0.0,
        provenance: str = "ASSUMED_BASELINE_ERROR",
        dep_depth: int = 0,
    ) -> dict[str, Any]:
        eff_sfu = float(sfu_ops if effective_sfu_ops is None else effective_sfu_ops)
        t_alu_us = (float(n_el * k_ops * fma_ops * 2) / f_alu) * 1e6
        t_sfu_us = (float(n_el * k_ops) * eff_sfu / (f_sfu * sfu_mult)) * 1e6
        t_tot_us = max(t_alu_us, t_sfu_us, t_mem_us)
        binding = (
            "memory"
            if t_mem_us >= max(t_alu_us, t_sfu_us)
            else ("sfu" if t_sfu_us >= t_alu_us else "alu_fma")
        )
        return {
            "method": label,
            "fma_ops": fma_ops,
            "sfu_ops": sfu_ops,
            "effective_sfu_slots": round(eff_sfu, 4),
            "dep_depth": dep_depth,
            "max_abs_err": max_err,
            "meets_eps": max_err <= max_abs_err,
            "provenance": provenance,
            "t_alu_us": t_alu_us,
            "t_sfu_us": t_sfu_us,
            "t_mem_us": t_mem_us,
            "t_total_us": t_tot_us,
            "binding": binding,
        }

    base_libm = _row("baseline_libm", libm_fma, libm_sfu, sfu_mult=1.0, max_err=1e-7, dep_depth=6)
    rows: list[dict[str, Any]] = [base_libm]
    base_fast: dict[str, Any] | None = None
    if fast_exp2_available:
        base_fast = _row(
            "fast_exp2_sfu", fast_fma, fast_sfu, sfu_mult=sfu_fast_mult, max_err=2e-6, dep_depth=4
        )
        rows.append(base_fast)

    for plan_dict in synth["plans"]:
        fam = str(plan_dict["family"])
        sfu_n = int(plan_dict["sfu_ops"])
        # Only independent partial-fraction poles can issue concurrently across parallel dividers.
        base_sfu = (
            float(math.ceil(sfu_n / parallel_dividers))
            if fam == "partial_fraction_varpro" and parallel_dividers > 1 and sfu_n > 0
            else float(sfu_n)
        )
        eff_sfu = base_sfu * (div_weight if fam in ("pade_1div", "partial_fraction_varpro") else 1.0)
        rows.append(
            _row(
                fam,
                int(plan_dict["fma_ops"]),
                sfu_n,
                effective_sfu_ops=eff_sfu,
                max_err=float(plan_dict["max_abs_err"]),
                provenance=str(plan_dict["provenance"]),
                dep_depth=int(plan_dict["dep_depth"]),
            )
        )

    ref_row = base_fast if base_fast is not None else base_libm
    for r in rows:
        r["speedup_vs_libm"] = round(base_libm["t_total_us"] / r["t_total_us"], 4)
        r["speedup_vs_reference"] = round(ref_row["t_total_us"] / r["t_total_us"], 4)

    admissible = [r for r in rows if r["meets_eps"]]

    def _rank_row(r: dict[str, Any]) -> tuple[float, int, float]:
        # When latency_sensitive, break near-tied throughput walls by shorter serial depth.
        t_key = round(r["t_total_us"], 9)
        depth_key = int(r["dep_depth"]) if latency_sensitive else 0
        return (t_key, depth_key, float(r["max_abs_err"]))

    rec_row = min(admissible, key=_rank_row) if admissible else None
    rec_speedup = (
        round(ref_row["t_total_us"] / rec_row["t_total_us"], 4)
        if rec_row is not None and rec_row["t_total_us"] < ref_row["t_total_us"]
        else 1.0
    )

    notes: list[str] = [
        f"Target {dev.name} ({accel_class}, vendor={cap.vendor}, arch={cap.arch}, "
        f"fast_exp2={fast_exp2_available}, parallel_dividers={parallel_dividers})."
    ]
    if rec_row is None:
        notes.append("No candidate satisfies target_max_abs_err; keep original execution path.")
    elif ref_row["binding"] == "memory":
        notes.append("Memory-bound baseline. Removing SFU work cannot lower the memory floor.")
    elif rec_row["method"] == "estrin_poly":
        notes.append(
            f"SFU-bound regime: 0-SFU estrin_poly achieves {rec_row['speedup_vs_reference']:.2f}x "
            f"vs {ref_row['method']}."
        )
    elif rec_row["method"] == "partial_fraction_varpro":
        notes.append(
            f"Parallel-divider regime ({parallel_dividers} lanes): partial_fraction_varpro "
            f"achieves {rec_row['speedup_vs_reference']:.2f}x vs {ref_row['method']} "
            f"with depth {rec_row['dep_depth']}."
        )

    return {
        "kind": "scalar_approx_accelerator_comparison",
        "cost_model": "idealized_roofline",
        "function": fn_name,
        "device": dev.name,
        "vendor": cap.vendor,
        "arch": cap.arch,
        "accelerator_class": accel_class,
        "has_fast_exp2": fast_exp2_available,
        "parallel_dividers": parallel_dividers,
        "latency_sensitive": bool(latency_sensitive),
        "alu_to_sfu_ratio": round(f_alu / f_sfu, 2),
        "reference_baseline": ref_row["method"],
        "n_elements": n_el,
        "ops_per_elem": k_ops,
        "bytes_per_elem": int(bytes_per_elem),
        "target_max_abs_err": float(max_abs_err),
        "admissible_methods": [r["method"] for r in admissible],
        "recommended_method": rec_row["method"] if rec_row is not None else None,
        "recommended_speedup_vs_reference": rec_speedup,
        "rows": rows,
        "regime_note": " ".join(notes),
        "synthesis": synth,
    }


def _triton_estrin_expr(level: list[str], t: str) -> str:
    """Mirror the scalar Estrin tree with explicit single-rounding FMA."""
    while len(level) > 1:
        level = [
            f"tl.fma({level[i + 1]}, {t}, {level[i]})" if i + 1 < len(level) else level[i]
            for i in range(0, len(level), 2)
        ]
        if len(level) > 1:
            t = f"({t} * {t})"
    return level[0]


def emit_triton_approx_expr(
    plan: ApproxPlan | Mapping[str, Any], var: str = "x"
) -> str:
    """Emit a Triton expression for an FP32 tensor. The caller supplies an in-domain
    input for functions without tails. The grid certificate covers CPU replay only.
    """
    p = _as_plan(plan)
    lo, hi = p.domain
    x = f"({var})"
    xc = f"tl.minimum(tl.maximum({x}, {lo!r}), {hi!r})" if p.tail_clamp != "none" else x
    if p.symmetry == "none":
        u = xc
    elif p.family == "estrin_poly" and p.symmetry != "even":
        u = f"tl.abs({xc})"
    else:
        u = f"({xc} * {xc})"

    if p.family == "estrin_poly":
        # tl.where evaluates both arms. Select constants, not polynomial
        # outputs, so a two-piece plan still emits only one arithmetic tree.
        def select(a: float, b: float) -> str:
            if p.knot is None:
                return repr(a)
            return f"tl.where({u} >= {p.knot!r}, {b!r}, {a!r})"

        scale = select(p.scale, p.scale2)
        bias = select(-_f32(p.center * p.scale), -_f32(p.center2 * p.scale2))
        t = f"tl.fma({u}, {scale}, {bias})"
        coeffs = [select(a, b) for a, b in zip(p.coeffs_p, p.coeffs_p2 or p.coeffs_p, strict=True)]
        v = _triton_estrin_expr(coeffs, t)
    elif p.family == "pade_1div":
        t = f"tl.fma({u}, {p.scale!r}, {-_f32(p.center * p.scale)!r})"
        num = _triton_estrin_expr(list(map(repr, p.coeffs_p)), t)
        den = _triton_estrin_expr(list(map(repr, p.coeffs_q)), t)
        v = f"tl.div_rn({num}, {den})"
    elif p.family == "partial_fraction_varpro":
        terms = [repr(p.constant)] + [
            f"tl.div_rn({a!r}, ({u} + {b!r}))"
            for a, b in zip(p.residues, p.poles, strict=True)
        ]
        v = _tree_sum(terms, lambda a, b: f"({a} + {b})")
    else:
        raise ValueError(f"Unknown approximation family {p.family!r}")

    if p.symmetry == "odd":
        core = f"({xc} * {v})"
    elif p.symmetry == "half_plus_odd":
        core = f"tl.fma({xc}, {v}, 0.5)"
    elif p.symmetry == "x_half_plus_odd":
        core = f"tl.fma({xc}, ({xc} * {v}), (0.5 * {xc}))"
    else:
        core = v

    if p.tail_clamp == "unit_signed":
        return f"tl.where({x} < {lo!r}, -1.0, tl.where({x} > {hi!r}, 1.0, {core}))"
    if p.tail_clamp == "unit_01":
        return f"tl.where({x} < {lo!r}, 0.0, tl.where({x} > {hi!r}, 1.0, {core}))"
    if p.tail_clamp == "relu_linear":
        return f"tl.where({x} < {lo!r}, 0.0, tl.where({x} > {hi!r}, {x}, {core}))"
    return core
