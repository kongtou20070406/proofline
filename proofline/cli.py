#!/usr/bin/env python3
"""CLI: compute hardware latency bounds of PyTorch models without GPU memory."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .distributed import ParallelStrategy


def load_target(spec: str):
    """'pkg.module:factory' or 'path/to/file.py:factory'"""
    target, _, fn = spec.rpartition(":")  # rpartition preserves Windows drive colon
    if not fn:
        raise SystemExit("model spec must be 'module:factory' or 'file.py:factory'")
    if target.endswith(".py"):
        name = os.path.splitext(os.path.basename(target))[0]
        s = importlib.util.spec_from_file_location(name, target)
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
    else:
        m = importlib.import_module(target)
    return getattr(m, fn)


def _parse_parallel_strategy(spec: str) -> ParallelStrategy:
    from .distributed import ParallelStrategy

    aliases = {"zero": "zero_stage", "sp": "sequence_parallel", "protocol": "comm_protocol",
               "microbatches": "num_microbatches"}
    integers = {"dp", "tp", "pp", "cp", "ep", "zero_stage", "num_microbatches"}
    booleans = {"sequence_parallel", "async_tp_overlap"}
    truth = {"0": False, "1": True, "false": False, "true": True}
    values = {}
    for entry in spec.split(","):
        key, sep, value = entry.partition("=")
        key, value = key.strip(), value.strip()
        key = aliases.get(key, key)
        if not sep or not value or key in values:
            raise argparse.ArgumentTypeError(f"expected a unique key=value assignment, got {entry!r}")
        try:
            if key in integers:
                values[key] = int(value)
            elif key in booleans:
                values[key] = truth[value.lower()]
            elif key == "moe_skew_factor":
                values[key] = float(value)
            elif key == "comm_protocol":
                values[key] = value
            else:
                raise argparse.ArgumentTypeError(f"unknown distributed option {key!r}")
        except (KeyError, ValueError) as exc:
            raise argparse.ArgumentTypeError(f"invalid value for {key}: {value!r}") from exc
    try:
        return ParallelStrategy(**values)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", nargs="+", default=None, help="one or more 'module:factory' specs")
    p.add_argument("--input", default=None, help="comma-separated shape, e.g. 1,32,256,256")
    p.add_argument("--gpu", default="rtx5090_measured")
    p.add_argument("--dtype", choices=("fp32", "bf16", "fp16"), default="fp32")
    p.add_argument("--phase", choices=("forward", "train", "both"), default="both")
    p.add_argument("--use", choices=("stage_fwd", "stage_train", "abs_floor", "eager"), default="stage_fwd")
    p.add_argument("--profile", default=None, help="calibrated profile json")
    p.add_argument("--list-gpus", action="store_true")
    p.add_argument("--formal-z3", action="store_true", help="run Z3 SMT lower-bound certificate check")
    p.add_argument("--emit-lean", default=None, help="emit and check Lean 4 idealized-model lower-bound certificate file")
    p.add_argument("--symbolic", default=None, help="print SymPy symbolic bounds for op (gemm|sdpa|recurrent_wm)")
    p.add_argument("--precision-sweep", action="store_true", help="sweep FP32/TF32/BF16/FP8/INT8/INT4 and 2:4 sparsity bounds")
    p.add_argument("--rewrite-opt", action="store_true", help="run exact algebraic rewrite family (R_exact) Z3 optimization & prescriptions")
    p.add_argument("--compare-gpus", default=None, help="comma-separated list of GPU/TPU/Apple presets to compare")
    p.add_argument("--microarch", action="store_true", help="include 5-wall microarchitecture breakdown and advice")
    p.add_argument("--kv-cache-gb", type=float, default=0.0, help="KV cache size in GB for VRAM capacity / offload check")
    p.add_argument(
        "--custom-ops",
        nargs="*",
        default=None,
        help="optional 'module_or_file.py[:setup_fn]' hooks registering custom CUDA/Triton op handlers",
    )
    p.add_argument(
        "--canonical",
        action="store_true",
        help="build optimal canonical ComputeDAG G* (zero/identity + CSE + assoc DP + sibling fusion) and report invariant floor",
    )
    p.add_argument(
        "--emit-canonical-lean",
        default=None,
        help="emit and verify implementation-invariant Lean 4 lower-bound certificate for canonical G* under the explicit roofline model",
    )
    p.add_argument(
        "--advise",
        action="store_true",
        help="emit ranked Computation-Graph Optimization Waterfall (saved us & concrete graph actions)",
    )
    p.add_argument(
        "--advise-gguf",
        default=None,
        help="inspect a .gguf model file directly (0 MB weight load) and print ranked graph & speculative optimizations",
    )
    p.add_argument("--draft-gguf", default=None, help="optional speculative draft .gguf file for --advise-gguf")
    p.add_argument("--spec-tokens", type=int, default=0, help="speculative draft token count K_spec for --advise-gguf")
    p.add_argument(
        "--recurrent-rollout",
        action="store_true",
        help="analyze weight-shared recurrent L2 residency, CUDAGraph gain, and free planning batch size B_free",
    )
    p.add_argument(
        "--from-trace",
        default=None,
        help="path to offline torch.profiler Chrome trace JSON for 4-bucket Measured-vs-Roofline attribution",
    )
    p.add_argument(
        "--profile-gap",
        action="store_true",
        help="run idle-gated live Eager vs CUDAGraph timing and decompose gap into 4 Roofline buckets",
    )
    p.add_argument(
        "--train-saturate",
        action="store_true",
        help="run full 6-stage training saturation planner (B_max, B_sat, remat test, AdamW fused, and multi-job P*)",
    )
    p.add_argument(
        "--lock-batch",
        action="store_true",
        help="treat input batch_size as scientifically locked during --train-saturate and focus on multi-seed packing",
    )
    p.add_argument(
        "--pack-jobs",
        type=int,
        default=0,
        help="evaluate concurrent co-scheduling makespan & throughput across P jobs (or all --model specs if P=1)",
    )
    p.add_argument("--bg-vram-gb", type=float, default=0.0, help="background occupied VRAM in GB for residual envelope")
    p.add_argument("--bg-tc-util-pct", type=float, default=0.0, help="background Tensor/ALU utilization %% (0..98)")
    p.add_argument("--bg-bw-util-pct", type=float, default=0.0, help="background HBM bandwidth utilization %% (0..98)")
    dist = p.add_mutually_exclusive_group()
    dist.add_argument("--dist", type=_parse_parallel_strategy, help="parallel layout, e.g. tp=2,dp=2,zero=1,sp=1")
    dist.add_argument("--recommend-parallel", type=int, default=0, metavar="WORLD_SIZE",
                      help="search parallel layouts using --input's leading dimension as global batch size")
    p.add_argument("--interconnect", default=None, help="fabric preset for distributed analysis")
    a = p.parse_args()
    if a.recommend_parallel < 0:
        p.error("--recommend-parallel requires a positive world size")

    from .calibrate import load_profile
    from .devices import GPU_PRESETS
    from .meter import print_compare

    if a.symbolic:
        from . import formal_prover
        import json as _json
        print(_json.dumps(formal_prover.derive_symbolic_bounds(a.symbolic), indent=2, ensure_ascii=False))
        return

    if a.list_gpus:
        for k, v in GPU_PRESETS.items():
            print("%-18s -> %s" % (k, v))
        return

    gpu = GPU_PRESETS.get(a.gpu)
    if gpu is None and (a.gpu.endswith(".json") or os.path.isfile(a.gpu)):
        gpu, a0_gpu, _ = load_profile(a.gpu)
        print(
            "using calibrated profile: %s  a0=%.3fms" % (gpu, a0_gpu * 1e3),
            file=sys.stderr if a.dist or a.recommend_parallel else sys.stdout,
        )
    if gpu is None:
        raise SystemExit("unknown gpu %r; pass a preset (--list-gpus) or path to a profile .json" % a.gpu)
    if a.profile:
        gpu, a0, _ = load_profile(a.profile)
        print("using calibrated profile: %s  a0=%.3fms" % (gpu, a0 * 1e3),
              file=sys.stderr if a.dist or a.recommend_parallel else sys.stdout)
    if a.bg_vram_gb > 0.0 or a.bg_tc_util_pct > 0.0 or a.bg_bw_util_pct > 0.0:
        from .training_and_concurrency import residual_gpu_envelope

        gpu = residual_gpu_envelope(
            gpu,
            used_vram_gb=a.bg_vram_gb,
            tc_util_pct=a.bg_tc_util_pct,
            bw_util_pct=a.bg_bw_util_pct,
        )
        print("using residual GPU envelope: %s" % gpu,
              file=sys.stderr if a.dist or a.recommend_parallel else sys.stdout)

    if a.advise_gguf:
        from .advisor import advise_gguf_graph, print_graph_advice

        rep_g = advise_gguf_graph(
            a.advise_gguf,
            gpu,
            draft_gguf_path=a.draft_gguf,
            spec_tokens=a.spec_tokens,
        )
        print_graph_advice(rep_g)
        return
    if a.from_trace and not a.model and not a.input:
        import json as _json
        from .recurrent_and_gap import attribute_from_profiler_trace

        print(_json.dumps(attribute_from_profiler_trace(a.from_trace, gpu=gpu, dtype=a.dtype), indent=2, ensure_ascii=False))
        return
    if a.from_trace and bool(a.model) != bool(a.input):
        raise SystemExit("--from-trace requires BOTH --model and --input when providing a model baseline, or NEITHER for trace-only mode")
    if not a.model or not a.input:
        raise SystemExit("--model and --input are required (or use --list-gpus / --symbolic / --advise-gguf / --from-trace)")

    if a.custom_ops:
        for hook_spec in a.custom_ops:
            if ":" in os.path.basename(hook_spec) or (not hook_spec.endswith(".py") and ":" in hook_spec):
                hook_fn = load_target(hook_spec)
                hook_fn()
            elif hook_spec.endswith(".py"):
                name = os.path.splitext(os.path.basename(hook_spec))[0]
                s = importlib.util.spec_from_file_location(name, hook_spec)
                m = importlib.util.module_from_spec(s)
                s.loader.exec_module(m)
            else:
                importlib.import_module(hook_spec)

    shape = tuple(int(x) for x in a.input.split(","))
    models = {}
    for spec in a.model:
        factory = load_target(spec)
        name = spec.split(":")[-1]
        models[name] = factory()

    if a.dist or a.recommend_parallel:
        import json

        from .distributed import (
            analyze_distributed_module,
            emit_distributed_lean4_certificate,
            infer_interconnect,
            prove_distributed_step_z3,
            recommend_optimal_parallelism,
        )

        try:
            fabric = infer_interconnect(gpu, a.interconnect)
        except ValueError as exc:
            p.error(str(exc))
        phase = "forward" if a.phase == "forward" else "train"
        options = {"interconnect": fabric, "phase": phase, "dtype": a.dtype}
        reports = {}
        for name, model in models.items():
            if a.recommend_parallel:
                report = recommend_optimal_parallelism(
                    world_size=a.recommend_parallel, gpu=gpu, model=model, example_input=shape,
                    global_batch_size=max(1, shape[0]) if shape else 1, **options,
                )
            else:
                report = analyze_distributed_module(model, shape, gpu, a.dist, **options)
                if a.formal_z3:
                    report["z3"] = prove_distributed_step_z3(model, shape, gpu, a.dist, **options)
                if a.emit_lean:
                    output = a.emit_lean if len(models) == 1 else f"{a.emit_lean}.{name}.lean"
                    report["lean"] = emit_distributed_lean4_certificate(
                        model, shape, gpu, a.dist, output, verify=True, **options,
                    )
            reports[name] = report
        print(json.dumps(next(iter(reports.values())) if len(reports) == 1 else reports, indent=2))
        return

    if a.compare_gpus:
        from .microarch import compare_hardware, print_hardware_compare

        gpu_keys = [k.strip() for k in a.compare_gpus.split(",") if k.strip()]
        target_phase = "fwd" if a.phase in ("forward", "both") else "train"
        for mname, mod in models.items():
            rows = compare_hardware(mod, shape, gpus=gpu_keys, dtype=a.dtype, phase=target_phase, kv_cache_gb=a.kv_cache_gb)
            print_hardware_compare(
                rows,
                title=f"\n[Microarch Hardware Compare] {mname} (input={shape}, dtype={a.dtype}, phase={target_phase})",
                show_advice=a.microarch,
            )
    else:
        print_compare(models, shape, gpu, use=a.use, dtype=a.dtype, phase=a.phase)

    if a.microarch:
        from .microarch import microarch_report

        target_phase = "fwd" if a.phase in ("forward", "both") else "train"
        for mname, mod in models.items():
            rep = microarch_report(mod, shape, gpu=gpu, dtype=a.dtype, phase=target_phase, kv_cache_gb=a.kv_cache_gb)
            print(
                "\n[Microarch] %-16s T_uArch=%.2fus dominant=%s wave_eff=%.1f%% "
                "(TC=%.2fus ALU=%.2fus SFU=%.2fus Mem=%.2fus Sync=%.2fus grid_sync=%d l2=%s)"
                % (
                    mname,
                    rep["T_microarch_floor_us"],
                    rep["dominant_wall"],
                    rep["wave_efficiency"] * 100.0,
                    rep["T_tc_us"],
                    rep["T_alu_us"],
                    rep["T_sfu_us"],
                    rep["T_mem_us"],
                    rep["T_sync_and_serial_us"],
                    rep["grid_sync_stages"],
                    rep["l2_resident"],
                )
            )
            for adv in rep["advice"]:
                print("  -> %s" % adv)

    if a.formal_z3 or a.emit_lean:
        from . import autodiff_bounds
        from . import formal_prover
        target_phase = "forward" if a.phase == "forward" else "train_store"
        for mname, mod in models.items():
            dag = autodiff_bounds.dag_from_torch_module(mod, shape, dtype=a.dtype, gpu=gpu)
            if a.formal_z3:
                cert = formal_prover.prove_lower_bound_z3(dag, gpu, phase=target_phase)
                print(
                    "[Z3] %-16s T_abs=%.2fus binding=%s proven=%s core=%s"
                    % (mname, cert["T_abs_floor_us"], cert["binding"], cert["proven"], cert["unsat_core"])
                )
            if a.emit_lean:
                out_p = a.emit_lean if len(models) == 1 else f"{a.emit_lean}.{mname}.lean"
                lres = formal_prover.emit_lean4_certificate(dag, gpu, out_p, phase=target_phase, verify=True)
                print("[Lean4] %-14s certified=%dns exit=%s" % (mname, lres["certified_ns"], lres["exit_code"]))

    if a.precision_sweep:
        from .precision import precision_sweep, print_precision_sweep
        for mname, mod in models.items():
            res_sw = precision_sweep(mod, shape, gpu)
            print_precision_sweep(res_sw, title=f"\n[Precision Sweep] {mname} on {gpu.name} (shape={shape})")

    if a.rewrite_opt:
        from . import autodiff_bounds
        from . import formal_prover
        target_phase = "fwd" if a.phase == "forward" else "train"
        for mname, mod in models.items():
            dag = autodiff_bounds.dag_from_torch_module(mod, shape, dtype=a.dtype, gpu=gpu)
            rcert = formal_prover.prove_rewrite_family_z3(dag, gpu, phase=target_phase)
            print(
                "\n[RewriteOpt] %-14s T_base=%.2fus -> T_rewrite=%.2fus (%.2fx) proven=%s groups=%d"
                % (
                    mname,
                    rcert["T_baseline_us"],
                    rcert["T_rewrite_floor_us"],
                    rcert["speedup_vs_baseline"],
                    rcert["proven"],
                    rcert["n_rewrite_groups"],
                )
            )
            for pr in rcert["prescriptions"]:
                print("  - [%s] %s -> %s (save %.2fus): %s" % (pr["rule"], pr["op"], pr["variant"], pr["delta_us"], pr["reason"]))

    if a.canonical or a.emit_canonical_lean:
        from .canonical import canonical_report

        target_phase = "forward" if a.phase in ("forward", "both") else "train"
        for mname, mod in models.items():
            crep = canonical_report(mod, shape, gpu=gpu, dtype=a.dtype, phase=target_phase)
            print(
                "\n[Canonical G*] %-14s W_raw=%.3fGF -> W*=%.3fGF (elim=%.3fGF) | "
                "stages: %d -> %d | T_stage*: %.2fus | T_abs*(invariant): %.2fus (%s)"
                % (
                    mname,
                    crep["W_raw_GFLOP"],
                    crep["W_canonical_GFLOP"],
                    crep["W_eliminated_GFLOP"],
                    crep["raw_stages"],
                    crep["n_canonical_stages"],
                    crep["T_canonical_stage_us"],
                    crep["T_canonical_abs_us"],
                    crep["binding"],
                )
            )
            if a.formal_z3:
                from . import formal_prover

                cz3 = formal_prover.prove_canonical_bound_z3(crep["canonical_dag"], gpu, phase=target_phase)
                print(
                    "  [Canonical Z3] T_abs*=%.2fus proven=%s core=%s"
                    % (cz3["T_canonical_abs_us"], cz3["proven"], cz3["unsat_core"])
                )
            if a.emit_canonical_lean:
                from . import formal_prover

                out_p = a.emit_canonical_lean if len(models) == 1 else f"{a.emit_canonical_lean}.{mname}.lean"
                clres = formal_prover.emit_canonical_lean4_certificate(
                    crep["canonical_dag"], gpu, out_p, phase=target_phase, verify=True
                )
                print(
                    "  [Canonical Lean4] certified=%dns work=%d io=%d exit=%s"
                    % (clres["certified_ns"], clres["work_flops"], clres["compulsory_bytes"], clres["exit_code"])
                )


    if a.advise:
        from .advisor import advise_torch_graph, print_graph_advice

        for mname, mod in models.items():
            adv_rep = advise_torch_graph(mod, shape, gpu=gpu, dtype=a.dtype)
            print_graph_advice(adv_rep)

    if a.recurrent_rollout:
        import json as _json
        from .recurrent_and_gap import analyze_recurrent_rollout

        for mname, mod in models.items():
            rrep = analyze_recurrent_rollout(mod, shape, gpu=gpu, dtype=a.dtype)
            print(
                "\n[Recurrent Rollout & Planning] %-14s reuse_steps=%d L2_resident=%s CUDAGraph_ok=%s "
                "T_eager=%.1fus -> T_graph_L2=%.1fus (%.2fx) | B_free=%d"
                % (
                    mname,
                    rrep["max_param_reuse_steps"],
                    rrep["l2_recurrent_resident_b1"],
                    rrep["cudagraph_compatible"],
                    rrep["T_eager_b1_us"],
                    rrep["T_cudagraph_l2_b1_us"],
                    rrep["cudagraph_speedup_vs_eager_x"],
                    rrep["free_planning_batch_size"],
                )
            )

    if a.from_trace:
        import json as _json
        from .recurrent_and_gap import attribute_from_profiler_trace

        for mname, mod in models.items():
            trep = attribute_from_profiler_trace(a.from_trace, model=mod, example_input=shape, gpu=gpu, dtype=a.dtype)
            print(f"\n[Offline Trace Attribution] {mname}:")
            print(_json.dumps(trep, indent=2, ensure_ascii=False))

    if a.profile_gap:
        import json as _json
        from .recurrent_and_gap import profile_live_gap

        for mname, mod in models.items():
            grep = profile_live_gap(mod, shape, gpu=gpu, dtype=a.dtype)
            print(f"\n[Live Gap Attribution] {mname}:")
            print(_json.dumps(grep, indent=2, ensure_ascii=False))

    if a.train_saturate:
        import json as _json
        from .training_and_concurrency import analyze_training_saturation

        for mname, mod in models.items():
            srep = analyze_training_saturation(
                mod, shape, gpu=gpu, dtype=a.dtype, lock_batch_size=a.lock_batch
            )
            print(f"\n[Training Saturation & Packing] {mname}:")
            print(_json.dumps(srep, indent=2, ensure_ascii=False))

    if a.pack_jobs > 0:
        import json as _json
        from .training_and_concurrency import analyze_concurrent_workloads, workload_from_module

        t_phase = "forward" if a.phase == "forward" else "train"
        wls = []
        for mname, mod in models.items():
            w = workload_from_module(mod, shape, gpu=gpu, name=mname, dtype=a.dtype, phase=t_phase)
            wls.extend([w] * (a.pack_jobs if len(models) == 1 else 1))
        mp_c = analyze_concurrent_workloads(wls, gpu=gpu, mode="multiprocess")
        pk_c = analyze_concurrent_workloads(wls, gpu=gpu, mode="shared_process_packed")
        print("\n[Concurrent Multi-Program Bounds]")
        print(_json.dumps({"multiprocess": mp_c, "shared_process_packed": pk_c}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
