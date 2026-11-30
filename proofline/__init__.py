"""Proofline: Zero-GPU, formally verified hardware latency lower bounds for PyTorch."""

from __future__ import annotations

from .autodiff_bounds import (
    ComputeDAG,
    OpNode,
    dag_from_op,
    dag_from_torch_module,
    evaluate_dag_bounds,
)
from .canonical import (
    canonical_report,
    canonicalize_dag,
    evaluate_canonical_bounds,
    optimize_fx_module,
    trace_canonical_dag,
)
from .custom_ops import (
    CustomModuleSpec,
    CustomOpCost,
    CustomOpSpec,
    intercept_custom_ops,
    list_custom_ops,
    register_custom_module,
    register_custom_op,
    unregister_custom_module,
    unregister_custom_op,
)
from .devices import GPU, GPU_PRESETS, Cost, DeviceSpec, bound_by, dtype_bytes, score
from .graph_rewrites import RewriteGroup, RewriteVariant, enumerate_rewrite_candidates
from .latency_bounds import phase_report, print_phase_report, trace_stages
from .meter import analyze, compare_models, print_compare
from .microarch import (
    compare_hardware,
    evaluate_microarch_dag,
    fuse_stage_dag,
    microarch_report,
    print_hardware_compare,
)
from .precision import PrecisionSpec, precision_sweep, print_precision_sweep

__version__ = "0.7.0"

__all__ = [
    "__version__",
    "GPU",
    "DeviceSpec",
    "GPU_PRESETS",
    "Cost",
    "trace_canonical_dag",
    "canonicalize_dag",
    "evaluate_canonical_bounds",
    "canonical_report",
    "optimize_fx_module",
    "CustomOpCost",
    "CustomOpSpec",
    "CustomModuleSpec",
    "register_custom_op",
    "unregister_custom_op",
    "list_custom_ops",
    "register_custom_module",
    "unregister_custom_module",
    "intercept_custom_ops",
    "score",
    "bound_by",
    "dtype_bytes",
    "PrecisionSpec",
    "precision_sweep",
    "print_precision_sweep",
    "RewriteGroup",
    "RewriteVariant",
    "enumerate_rewrite_candidates",
    "analyze",
    "compare_models",
    "print_compare",
    "fuse_stage_dag",
    "evaluate_microarch_dag",
    "microarch_report",
    "compare_hardware",
    "print_hardware_compare",
    "phase_report",
    "print_phase_report",
    "trace_stages",
    "ComputeDAG",
    "OpNode",
    "dag_from_op",
    "dag_from_torch_module",
    "evaluate_dag_bounds",
]

try:
    from .formal_prover import (
        derive_symbolic_bounds,
        emit_canonical_lean4_certificate,
        emit_lean4_certificate,
        emit_rewrite_lean4_certificate,
        prove_canonical_bound_z3,
        prove_lower_bound_z3,
        prove_microarch_bound_z3,
        prove_rewrite_family_z3,
    )

    __all__.extend(
        [
            "prove_lower_bound_z3",
            "prove_canonical_bound_z3",
            "prove_microarch_bound_z3",
            "prove_rewrite_family_z3",
            "derive_symbolic_bounds",
            "emit_lean4_certificate",
            "emit_canonical_lean4_certificate",
            "emit_rewrite_lean4_certificate",
        ]
    )
except ImportError:
    pass
