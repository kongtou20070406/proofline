"""Proofline: Zero-GPU, formally verified hardware latency lower bounds for PyTorch."""

from __future__ import annotations

__version__ = "1.5.0"

from .advisor import (
    GraphPrescription,
    advise_gguf_graph,
    advise_torch_graph,
    diagnose,
    print_graph_advice,
)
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
    DynamicTracePolicy,
    dynamic_trace_context,
    intercept_custom_ops,
    list_custom_ops,
    register_custom_module,
    register_custom_op,
    unregister_custom_module,
    unregister_custom_op,
)
from .devices import GPU, GPU_PRESETS, Cost, DeviceSpec, bound_by, dtype_bytes, score
from .distributed import (
    INTERCONNECT_PRESETS,
    InterconnectSpec,
    ParallelStrategy,
    analyze_collective,
    analyze_distributed_llm,
    analyze_distributed_module,
    emit_distributed_lean4_certificate,
    infer_interconnect,
    prove_distributed_step_z3,
    recommend_optimal_parallelism,
)
from .graph_rewrites import RewriteGroup, RewriteVariant, enumerate_rewrite_candidates
from .latency_bounds import phase_report, print_phase_report, trace_stages
from .llm_moe import (
    LLMConfig,
    LLMQuantSpec,
    MoELayerConfig,
    analyze_gguf_generation,
    analyze_llm_generation,
    analyze_moe_offload_placement,
    analyze_moe_routing_bounds,
    emit_llm_trajectory_lean4_certificate,
    inspect_gguf_header,
    llm_config_from_module,
    llm_quantization_sweep,
    prove_hybrid_moe_offload_bound_z3,
    prove_llm_trajectory_z3,
    prove_moe_routing_bounds_z3,
    qwen3_5_122b_a10b_config,
    qwen3_8_flash_next_config,
    scan_gguf_file,
    trace_dynamic_module_bounds,
)
from .meter import analyze, compare_models, print_compare
from .microarch import (
    compare_hardware,
    evaluate_microarch_dag,
    fuse_stage_dag,
    microarch_report,
    print_hardware_compare,
)
from .precision import PrecisionSpec, precision_sweep, print_precision_sweep
from .recurrent_and_gap import (
    analyze_recurrent_rollout,
    attribute_from_profiler_trace,
    profile_live_gap,
    sweep_2d_phase_surface,
)
from .training_and_concurrency import (
    ConcurrentWorkloadSpec,
    analyze_concurrent_workloads,
    analyze_training_saturation,
    emit_concurrent_lean4_certificate,
    prove_concurrent_makespan_z3,
    residual_gpu_envelope,
    sweep_optimal_job_packing,
    workload_from_llm,
    workload_from_module,
)

__version__ = "1.4.0"

__all__ = [
    "__version__",
    "GPU",
    "DeviceSpec",
    "GPU_PRESETS",
    "Cost",
    "InterconnectSpec",
    "INTERCONNECT_PRESETS",
    "ParallelStrategy",
    "infer_interconnect",
    "analyze_collective",
    "analyze_distributed_module",
    "analyze_distributed_llm",
    "recommend_optimal_parallelism",
    "prove_distributed_step_z3",
    "emit_distributed_lean4_certificate",
    "GraphPrescription",
    "advise_torch_graph",
    "advise_gguf_graph",
    "diagnose",
    "print_graph_advice",
    "analyze_recurrent_rollout",
    "sweep_2d_phase_surface",
    "attribute_from_profiler_trace",
    "profile_live_gap",
    "ConcurrentWorkloadSpec",
    "workload_from_module",
    "workload_from_llm",
    "residual_gpu_envelope",
    "analyze_concurrent_workloads",
    "sweep_optimal_job_packing",
    "analyze_training_saturation",
    "prove_concurrent_makespan_z3",
    "emit_concurrent_lean4_certificate",
    "trace_canonical_dag",
    "canonicalize_dag",
    "evaluate_canonical_bounds",
    "canonical_report",
    "optimize_fx_module",
    "CustomOpCost",
    "CustomOpSpec",
    "CustomModuleSpec",
    "DynamicTracePolicy",
    "dynamic_trace_context",
    "register_custom_op",
    "unregister_custom_op",
    "list_custom_ops",
    "register_custom_module",
    "unregister_custom_module",
    "intercept_custom_ops",
    "LLMConfig",
    "LLMQuantSpec",
    "MoELayerConfig",
    "inspect_gguf_header",
    "scan_gguf_file",
    "analyze_gguf_generation",
    "analyze_moe_offload_placement",
    "prove_hybrid_moe_offload_bound_z3",
    "qwen3_8_flash_next_config",
    "qwen3_5_122b_a10b_config",
    "llm_config_from_module",
    "analyze_llm_generation",
    "llm_quantization_sweep",
    "analyze_moe_routing_bounds",
    "trace_dynamic_module_bounds",
    "prove_llm_trajectory_z3",
    "prove_moe_routing_bounds_z3",
    "emit_llm_trajectory_lean4_certificate",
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
