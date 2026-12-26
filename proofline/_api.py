"""Canonical API locations shared by the root and per-domain lazy facades."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module

EXPORTS: dict[str, tuple[str, ...]] = {
    "config": (
        "Configuration",
        "ConfigError",
        "Catalog",
        "catalog",
        "settings",
        "load_config",
        "current_config",
        "use_config",
        "validate_config",
        "effective_settings",
    ),
    "sdk": ("Engine", "CapturedProgram", "capture"),
    "export.api": (
        "SourceExport",
        "SourcePlan",
        "compile",
        "export_source",
        "plan_source",
    ),
    "engine": (
        "Expression",
        "compile_expression",
        "compile_program",
        "CompiledProgram",
        "program_schema",
        "solve",
    ),
    "graph.ir": ("ComputeDAG", "OpNode"),
    "graph.phase": ("Phase",),
    "graph.trace": ("CompleteTrace", "PartialTrace", "IncompleteTraceError"),
    "graph.bounds": ("CompiledDAG", "compile_dag", "evaluate_dag_bounds"),
    "graph.analytical": ("dag_from_op",),
    "hardware.formats": ("NumericFormat", "FORMATS", "format_spec"),
    "hardware.calibrate": ("load_profile", "save_profile"),
    "evidence.timeline": ("attribute_from_profiler_trace",),
    "discovery.loop_ir": (
        "parse_index_expr",
        "find_hbm_bottleneck_tensors",
        "eval_loop_ir_cpu",
        "format_ir",
        "free_indices",
        "output_index_order",
        "node_hash",
        "canonicalize_cse",
        "sweep_hbm_bottlenecks",
    ),
    "discovery.monoid_synth": (
        "discover_online_algorithm",
        "verify_monoid_z3",
        "solve_remat_min_cut",
        "discover_approximate_fallback",
        "format_monoid_report",
    ),
    "discovery.monoid_triton_emit": (
        "emit_monoid_triton_kernel",
        "verify_tiled_monoid_cpu",
        "format_monoid_emit_report",
    ),
    "discovery.accuracy_pareto": (
        "AccuracyRecipe",
        "PARETO_OP_FAMILIES",
        "analyze_operator_pareto",
        "format_pareto_report",
        "solve_mixed_precision_pareto",
    ),
    "discovery.sfu_approx": (
        "APPROX_FAMILIES",
        "ApproxPlan",
        "HornerPiece",
        "SFUApproximation",
        "TARGET_FUNCTIONS",
        "compare_scalar_approx_on_accelerator",
        "compare_scalar_approx_on_gpu",
        "emit_triton_approx_expr",
        "eval_approx_scalar",
        "eval_approx_torch",
        "synthesize_scalar_approx",
        "synthesize_sfu_approx",
    ),
    "compiler.advisor": (
        "GraphPrescription",
        "advise_gguf_graph",
        "advise_torch_graph",
        "diagnose",
        "print_graph_advice",
    ),
    "discovery.alg_discover": (
        "EGRAPH_PRESETS",
        "ONLINE_MONOID_OPS",
        "SEMIRING_KINDS",
        "TensorEGraph",
        "analyze_semiring_and_recurrence",
        "check_algebraic_stability",
        "detect_recurrence_semiring_in_module",
        "discover_egraph_from_expr",
        "discover_egraph_rewrites",
        "discover_fx_rewrites",
        "format_discover_report",
        "solve_einsum_and_hbl_io",
        "solve_hbl_io_bound",
        "synthesize_einsum_kernel",
    ),
    "compiler.op_autoopt": (
        "AUTOOPT_MODES",
        "MultiFactorCalibrator",
        "OperatorOptSession",
        "auto_optimize_operator",
        "compile_and_extract_ptx_evidence",
        "emit_operator_bench_harness",
        "format_autoopt_report",
        "mutate_kernel_from_evidence",
    ),
    "hardware.arch_specs": (
        "ArchCapability",
        "ARCHITECTURES",
        "allocated_regs_per_warp",
        "compute_littles_law_hiding",
        "compute_sm_occupancy",
        "get_arch_capability",
        "quantize_regs_per_thread",
        "recommend_async_pipeline_note",
    ),
    "graph.autodiff_bounds": ("dag_from_torch_module", "trace_torch_module"),
    "compiler.canonical": (
        "canonical_report",
        "canonicalize_dag",
        "evaluate_canonical_bounds",
        "optimize_fx_module",
        "trace_canonical_dag",
    ),
    "fleet.cluster_scale": (
        "CLUSTER_STORAGE_PRESETS",
        "CLUSTER_TOPOLOGY_PRESETS",
        "CLUSTER_RELIABILITY_PRESETS",
        "ClusterReliabilitySpec",
        "default_reliability",
        "ClusterStorageSpec",
        "ClusterTopologySpec",
        "analyze_adaptive_depth_batching",
        "analyze_cluster_collective",
        "analyze_cluster_inference",
        "analyze_cluster_training",
        "cluster_latency_numbers",
        "format_cluster_latency_numbers",
        "format_cluster_report",
        "infer_cluster_storage",
        "infer_cluster_topology",
        "parse_cluster_training_log",
        "parse_flight_recorder",
        "parse_nccl_trace",
        "parse_serving_latency_log",
        "prove_cluster_training_z3",
        "recommend_cluster_training",
        "reconcile_cluster_evidence",
    ),
    "graph.custom_ops": (
        "CustomModuleSpec",
        "CustomOpCost",
        "CustomOpSpec",
        "DynamicTracePolicy",
        "dynamic_trace_context",
        "intercept_custom_ops",
        "list_custom_ops",
        "register_custom_module",
        "register_custom_op",
        "unregister_custom_module",
        "unregister_custom_op",
    ),
    "hardware.devices": (
        "GPU",
        "GPU_PRESETS",
        "Cost",
        "DeviceSpec",
        "bound_by",
        "dtype_bytes",
        "parse_device_spec",
        "score",
    ),
    "presentation.ecosystem": (
        "analyze_inductor_gap",
        "analyze_onnx_file",
        "emit_launch_configs",
        "format_profile_submission",
        "get_validation_scorecard",
        "inspect_onnx_file",
        "lint_triton_kernel",
        "parse_inductor_code",
    ),
    "fleet.distributed": (
        "INTERCONNECT_PRESETS",
        "InterconnectSpec",
        "ParallelStrategy",
        "analyze_collective",
        "analyze_distributed_llm",
        "analyze_distributed_module",
        "emit_distributed_lean4_certificate",
        "infer_interconnect",
        "prove_distributed_step_z3",
        "recommend_optimal_parallelism",
    ),
    "compiler.fusion_blueprint": ("KernelContract", "plan_fusion_blueprint"),
    "compiler.fx_rewrites": ("RewriteDecision", "plan_fx_rewrites"),
    "compiler.fx_triton_codegen": (
        "format_fx_codegen_report",
        "lower_fx_module_to_triton",
    ),
    "compiler.graph_rewrites": (
        "RewriteGroup",
        "RewriteVariant",
        "enumerate_rewrite_candidates",
        "ChainPlan",
        "plan_matrix_chain",
    ),
    "evidence.hw_evidence": (
        "format_reconciliation_report",
        "inspect_inductor_cache",
        "parse_ncu_csv",
        "parse_sass_dump",
        "reconcile_hardware_evidence",
    ),
    "experiments.bench": (
        "attach_bench_to_plan",
        "benchmark_pair",
        "format_bench_report",
        "validate_bench_report",
    ),
    "experiments.optimization.residuals": (
        "OnlineResidualCalibrator",
        "calibrate_for_autoloop",
    ),
    "experiments.autoloop": (
        "OptimizationSession",
        "diagnose_optimization_gap",
        "format_autoloop_report",
        "prune_and_rank_candidates",
    ),
    "experiments.error_locator": (
        "format_error_localization_report",
        "locate_operator_error",
    ),
    "compiler.kernel_forge": (
        "forge_iterate",
        "format_forge_report",
        "plan_launch_strategy",
        "synthesize_kernel_scaffold",
        "HOST_LANGS",
        "DEVICE_BACKENDS",
        "compare_host_device_stacks",
        "format_host_device_report",
    ),
    "graph.latency_bounds": ("phase_report", "print_phase_report", "trace_stages"),
    "scheduling.layout_analyzer": (
        "analyze_dag_layouts",
        "analyze_smem_bank_conflicts",
        "analyze_warp_coalescing",
        "classify_tensor_layout",
        "max_legal_vector_width",
    ),
    "serving.llm_moe": (
        "LLMConfig",
        "LLMQuantSpec",
        "MoELayerConfig",
        "analyze_gguf_generation",
        "MODEL_PRESETS",
        "resolve_llm_config",
        "quantization_formats",
        "analyze_llm_generation",
        "analyze_moe_offload_placement",
        "analyze_moe_routing_bounds",
        "analyze_serving_slo",
        "compare_serving_economics",
        "deepseek_v3_config",
        "emit_llm_trajectory_lean4_certificate",
        "inspect_gguf_header",
        "inspect_safetensors_header",
        "llm_config_from_module",
        "llm_quantization_sweep",
        "load_hf_config",
        "prove_hybrid_moe_offload_bound_z3",
        "prove_llm_trajectory_z3",
        "prove_moe_routing_bounds_z3",
        "qwen3_5_122b_a10b_config",
        "qwen3_8_flash_next_config",
        "scan_gguf_file",
        "trace_dynamic_module_bounds",
    ),
    "compiler.megakernel": ("analyze_inter_kernel_boundaries",),
    "graph.meter": (
        "analyze",
        "compare_models",
        "print_compare",
        "report_from_dag",
        "reports_from_dag",
    ),
    "hardware.microarch": (
        "compare_hardware",
        "evaluate_microarch_dag",
        "fuse_stage_dag",
        "compile_microarch",
        "CompiledMicroarch",
        "microarch_report",
        "print_hardware_compare",
    ),
    "scheduling.non_gemm_solvers": (
        "solve_attention_schedule",
        "solve_fused_reduction_schedule",
        "solve_moe_grouped_gemm_schedule",
    ),
    "compiler.optimizer": ("format_optimization_plan", "optimize_module"),
    "discovery.precision": (
        "PrecisionSpec",
        "precision_pareto_sweep",
        "precision_sweep",
        "print_precision_sweep",
    ),
    "evidence.ptx_perf": (
        "audit_ptx_performance",
        "inspect_inductor_kernels",
        "parse_ptxas_log",
    ),
    "evidence._fp_bounds": ("infer_fp_error_bound",),
    "evidence.ptx_verify": (
        "emit_tensorlean_spec",
        "parse_ptx_kernels",
        "run_tensorlean_bridge",
        "verify_ptx_kernel",
        "verify_triton_kernel",
    ),
    "evidence.recurrent_and_gap": (
        "analyze_recurrent_rollout",
        "profile_live_gap",
        "sweep_2d_phase_surface",
    ),
    "presentation.reporting": (
        "diff_reports",
        "format_diff_markdown",
        "render_blueprint_html_report",
        "render_cluster_html_report",
        "render_html_report",
        "render_optimize_html_report",
    ),
    "scheduling.schedule_solver": (
        "prove_schedule_z3",
        "solve_2d_tile_pareto",
        "solve_gemm_schedule",
    ),
    "fleet.training_and_concurrency": (
        "ConcurrentWorkloadSpec",
        "analyze_concurrent_workloads",
        "analyze_diffusion_generation",
        "analyze_grpo_step",
        "analyze_lora_training",
        "analyze_training_saturation",
        "emit_concurrent_lean4_certificate",
        "prove_concurrent_makespan_z3",
        "residual_gpu_envelope",
        "sweep_optimal_job_packing",
        "workload_from_llm",
        "workload_from_module",
    ),
    "graph.formal_prover": (
        "derive_symbolic_bounds",
        "emit_canonical_lean4_certificate",
        "emit_lean4_certificate",
        "emit_rewrite_lean4_certificate",
        "prove_canonical_bound_z3",
        "prove_lower_bound_z3",
        "prove_microarch_bound_z3",
        "prove_rewrite_family_z3",
    ),
}

# These are tuple-valued views over the active configuration. Import caches
# may keep their defining module, but cannot keep one particular snapshot.
_DYNAMIC: frozenset[str] = frozenset({"PARETO_OP_FAMILIES", "EGRAPH_PRESETS"})


def expose(
    namespace: dict[str, object],
) -> tuple[list[str], Callable[[str], object], Callable[[], list[str]]]:
    package: str = str(namespace["__name__"])
    root: bool = package == "proofline"
    prefix: str = "" if root else package.removeprefix("proofline.") + "."
    exports: dict[str, str] = {
        symbol: module
        for module, names in EXPORTS.items()
        if module.startswith(prefix)
        for symbol in names
    }
    modules: dict[str, str] = {}
    if root:
        for path in EXPORTS:
            domain: str = path.partition(".")[0]
            modules[domain] = domain
            modules[path.rsplit(".", 1)[-1]] = path

    def resolve(name: str) -> object:
        origin: str | None = exports.get(name)
        if origin is not None:
            value: object = getattr(import_module("." + origin, "proofline"), name)
            if name not in _DYNAMIC:
                namespace[name] = value
            return value
        if name in modules:
            return import_module("." + modules[name], "proofline")
        raise AttributeError(f"module {package!r} has no attribute {name!r}")

    def listing() -> list[str]:
        return sorted(set(namespace) | set(exports) | modules.keys())

    return list(exports), resolve, listing
