English · [简体中文](README.zh-CN.md)

# Proofline

**Zero-GPU Roofline performance profiler with machine-checked latency-bound certificates (Z3 + Lean 4) under an explicit idealized roofline/scheduling model.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/kongtou20070406/proofline/actions/workflows/ci.yml/badge.svg)](https://github.com/kongtou20070406/proofline/actions/workflows/ci.yml)

Before spending days writing Triton/CUDA kernels or running GPU sweeps, **Proofline** traces any `torch.nn.Module` strictly on CPU (`FakeTensorMode` on `meta` tensors — zero VRAM, zero mutation of caller weights) and computes three idealized-model latency lower bounds backed by Z3 SMT UNSAT certificates and optional Lean 4 proofs.

## Quickstart

Compare candidate architectures and verify the DAG lower bound with Z3 without touching a GPU:

```bash
python -m proofline.cli \
  --model examples/quickstart_models.py:mlp_block examples/quickstart_models.py:transformer_block \
  --input 1,256,512 \
  --gpu rtx5090_measured \
  --dtype bf16 \
  --formal-z3
```

Actual output:

```text
RTX5090-measured: 195.7 TF(bf16) / 95.0 TF(fp32), 1508 GB/s, L2 96 MB, 0.93 us graph / 10.32 us eager
input (1, 256, 512) | dtype=bfloat16 | ranked by T_stage_fwd (lower = faster floor)

model              T_fwd(us)  T_trn(us)  T_eag(us)  vsBest  stages    W(GF)   Q_f(MB)  binding
-------------------------------------------------------------------------------------------------
mlp_block                6.4       18.4       58.0   1.00x       3    1.077      7.60  compute
transformer_block       21.2       58.0      289.5   3.30x      13    1.752     23.86   memory
[Z3] mlp_block        T_abs=33.43us binding=memory proven=True core=['global_hbm_and_sram_io_ceiling', 'claim_beating_lower_bound']
[Z3] transformer_block T_abs=86.13us binding=memory proven=True core=['claim_beating_lower_bound', 'global_hbm_and_sram_io_ceiling']
```

CLI supports parameterized zero-RAM model specs (`--model "torch.nn:Linear(512, 2048)"`), multi-tensor/integer inputs (`--input "1,512:long"` or `--input "obs=1,40;act=1,24,6"`), analytical LLM/MoE presets (`--llm qwen3.8-flash-next --moe-offload`), and a global `--json` flag for scripting. For a single-call Python summary, use `proofline.diagnose(model, example_input, gpu="auto")`.

Python API:

```python
from proofline import (
    GPU_PRESETS,
    analyze,
    dag_from_torch_module,
    emit_lean4_certificate,
    prove_lower_bound_z3,
)
from examples.quickstart_models import transformer_block

gpu = GPU_PRESETS["rtx5090_measured"]
model = transformer_block()

# 1. Stage-fused and persistent-kernel latency floors (zero VRAM)
report = analyze(model, (1, 256, 512), gpu, dtype="bf16")
print(report["T_stage_fwd_us"], report["T_stage_train_us"], report["binding"])

# 2. Z3 UNSAT+SAT idealized-model lower-bound certificate & standalone Lean 4 proof
dag = dag_from_torch_module(model, (1, 256, 512), dtype="bf16", gpu=gpu)
z3_cert = prove_lower_bound_z3(dag, gpu, phase="train_store")
lean_cert = emit_lean4_certificate(dag, gpu, "TransformerCert.lean", phase="train_store", verify=False)
```

## What Proofline Computes

Proofline reports three hardware lower bounds assuming unchanged mathematics and numerical precision:

| Bound | Formula / Model | Optimization Target It Represents |
| --- | --- | --- |
| `T_abs_floor` | $\max(W_{\text{tot}}/F_{\text{eff}},\, Q_{\min}/B,\, S_{\text{crit}}\tau_{\text{graph}})$ | Cross-layer persistent kernel / SRAM-resident lower bound (Hong–Kung I/O + critical path) under the explicit `(F_eff, B, tau)` roofline/scheduling axioms and fixed `(W, Q)` (for algebraic rewrites, see `--canonical` and `--rewrite-opt`). |
| `T_stage_fwd` / `T_stage_train` | $\sum_{\ell} \max(W_\ell/F_{\text{eff}},\, Q_\ell/B,\, \tau_{\text{graph}})$ | Well-tuned Triton / `torch.compile` + CUDA Graph execution fusing pointwise/residual chains while respecting tensor dependencies. |
| `T_eager` | Stage time $+ N_{\text{kernels}} \cdot \tau_{\text{eager}}$ | Unfused eager PyTorch dispatch reference line; the gap to `T_stage` shows how much kernel fusion headroom remains. |

Pure metadata view ops (`view`, `reshape`, `permute`, `transpose`, `slice`, `unfold`, `chunk`) contribute `0 FLOP`, `0 B`, and `0` kernel launches, while non-contiguous copy-triggering reshapes are detected automatically.

Each bottleneck tag maps directly to an actionable engineering knob:
- **`compute`**: Reduce FLOPs or raise arithmetic intensity; faster Tensor Cores / FP8 directly help.
- **`memory`**: Fuse operators and tile activations in SRAM; reducing MACs alone helps little.
- **`serial`**: Shorten sequential depth or fuse across recurrent steps; upgrading raw TFLOP/s barely moves runtime.

## Installation

Core PyTorch analyzer (CPU-only compatible, zero GPU needed):

```bash
pip install git+https://github.com/kongtou20070406/proofline.git
```

Include Z3 SMT + SymPy symbolic certification:

```bash
pip install "proofline[formal] @ git+https://github.com/kongtou20070406/proofline.git"
```

For local Lean 4 verification, install [Lean 4](https://leanprover.github.io/) (`>= v4.34.1`, `lean` in `PATH` or `PROOFLINE_LEAN_BIN`).

## Built-in Hardware Presets & Calibration

| Preset | Vendor / Arch | SMs/CUs/MXUs | VRAM | L2 / Cache | BF16 / FP32 Peak | HBM / Mem BW | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `rtx5090_measured` | NVIDIA `sm120` | 170 | 32 GB | 96 MB | 195.7 / 95.0 TF | 1,508 GB/s | **Measured** |
| `rtx5090` | NVIDIA `sm120` | 170 | 32 GB | 96 MB | 209.5\* / 104.8 TF | 1,792 GB/s | Spec (datasheet) |
| `apple_m4_pro_measured` | Apple `apple_m4` | 16 | 24 GiB | 24 MB | 5.99 / 5.26 TF | 213.5 GB/s | **Measured** ([`profiles/apple-m4-pro.json`](profiles/apple-m4-pro.json)) |
| `apple_m3_measured` | Apple `apple_m3` | 10 | 16 GiB | 8 MB | 2.53 / 2.32 TF | 85.8 GB/s | **Measured** ([`profiles/apple-m3.json`](profiles/apple-m3.json)) |
| `b200` | NVIDIA `sm100` | 148 | 192 GB | 128 MB | 2,250.0 / 80.0 TF | 8,000 GB/s | Spec (uncalibrated) |
| `h100` | NVIDIA `sm90` | 132 | 80 GB | 50 MB | 989.4 / 67.0 TF | 3,350 GB/s | Spec (uncalibrated) |
| `a100` | NVIDIA `sm80` | 108 | 80 GB | 40 MB | 312.0 / 19.5 TF | 2,039 GB/s | Spec (uncalibrated) |
| `l4` / `t4` | NVIDIA `sm89` / `sm75` | 58 / 40 | 24 / 16 GB | 48 / 4 MB | 121 / 65 TF (BF16/FP16) | 300 / 320 GB/s | Spec (uncalibrated) |
| `mi300x` / `mi325x` | AMD `cdna3` | 304 | 192 / 256 GB | 256 MB | 1,307.4 / 163.4 TF | 5,300 / 6,000 GB/s | Spec (uncalibrated) |
| `tpu_v6e` / `tpu_v5p` | Google TPU | 2 / 8 MXUs | 31.25 / 95 GB | 64 / 128 MB | 918 / 459 TF (BF16) | 1,638 / 2,765 GB/s | Spec (uncalibrated) |
| `m3_ultra` / `m4_max` | Apple Silicon | 80 / 40 | 512 / 128 GB | 96 / 48 MB | 28.3 / 16.6 TF (1:1 BF16/FP32) | 819 / 546 GB/s | Spec (uncalibrated) |

> *\*RTX 5090 theoretical datasheet peaks (`sm120`, 170 SMs @ 2.41 GHz, 512-bit 28 Gbps GDDR7 = 1,792 GB/s): dense BF16/FP16 Tensor Core is **209.5 TF** with FP32 accumulation (PyTorch/cuBLAS default; `rtx5090_measured` reaches 195.7 TF = 93.4%, FP32 95.0/104.8 TF = 90.6%, GDDR7 1,508/1,792 GB/s = 84.2%) and **419.0 TF** with FP16 accumulation or dense FP8 (`838.0 TF` dense NVFP4 / 2:4 sparse FP8).*
>
> **Calibration status:** `rtx5090_measured`, `apple_m4_pro_measured` ([`profiles/apple-m4-pro.json`](profiles/apple-m4-pro.json)), and `apple_m3_measured` ([`profiles/apple-m3.json`](profiles/apple-m3.json)) have been empirically calibrated on hardware; all other presets use published vendor specifications and await hardware verification. If you have access to H100, B200, MI300X, or Apple Silicon, run the 15-second `--json` calibration and share the output:

```bash
python -m proofline.measure_machine --json --out profiles/your-device.json
```

## v4 Microarchitecture Walls & Cross-Hardware Comparison (`--compare-gpus --microarch`)

Proofline v4 extends the formal Roofline + Z3 + Lean 4 engine with **five hardware physical walls**:
1. **SM Wave Quantization / TPU MXU Padding**: Models idle SMs when CTA count is below $N_{\text{SM}}$ or not a multiple of $N_{\text{SM}}$ (and systolic $128\times 128$ / $256\times 256$ padding on TPUs).
2. **Three-Unit Execution Roofs**: Splits FLOPs across **Tensor Core**, **FP32 ALU**, and **SFU** (`exp`/`rsqrt`/`softmax`/`gelu`).
3. **Three-Level Memory Hierarchy**: Models on-chip `SMEM + TMEM` tiling, L2 / Infinity Cache / SLC residency, and HBM traffic.
4. **Grid Sync vs. Cluster DSM Ceiling**: Charges inter-SM barriers when working sets exceed CTA/Cluster DSM capacity.
5. **VRAM Overflow & PCIe Offload (`--kv-cache-gb`)**: For large models (even on zero-RAM `meta` tensors), proves the pigeonhole host-bus offload floor when `required_mem > usable_vram` alongside multi-chip `min_chips_no_offload`.

Actual `--compare-gpus` output on `transformer_block` (`(1, 256, 512)`, `bf16`):

```text
[Microarch Hardware Compare] transformer_block (input=(1, 256, 512), dtype=bf16, phase=fwd)
Device            Arch     SMs   VRAM Fit? Offload(ms) T_uArch(us) T_wave(us)  T_mem(us) WaveEff  L2? Chips DominantWall 
------------------------------------------------------------------------------------------------------------------------
B200              sm100    148   192G yes         0.00       7.75       7.75       0.85   13.5% yes      1 wave_compute 
H100              sm90     132    80G yes         0.00      15.74      15.74       2.04   15.2% yes      1 wave_compute 
RTX5090-measured  sm120    170    32G yes         0.00     102.36     102.36       4.52   11.8% yes      1 wave_compute 
MI300X            cdna3    304   192G yes         0.00      27.36      27.36       1.29    6.6% yes      1 wave_compute 
TPU-v6e           tpu_v6e    2    31G yes         0.00       4.16       1.83       4.16  100.0% yes      1 memory       
M3-Ultra          apple_m3   80   512G yes         0.00     109.08     109.08       8.33   58.3% yes      1 wave_compute 
```

## Caveats & v3 Extensions (Precision, L2 Residency & Exact Rewrites)

`T_abs_floor` is a hard lower bound **only under fixed math and precision**. Proofline v3 models three ways real code can move below a naive baseline floor:
1. **Precision & 2:4 structured sparsity (`--precision-sweep`)**: Quantizing to `FP8`/`INT8`/`INT4` or enabling 2:4 sparsity updates `F_eff` and byte width `b` (including group-quant scale metadata) while keeping sensitive ops (`LayerNorm`, `RMSNorm`, `Softmax`, residual adds) at high precision (`>= bf16/fp32`).
2. **L2 Cache resident steady state**: When weights + active activations fit inside chip L2 (e.g., 96 MB on RTX 5090), `phase_report` also emits `T_l2_resident_us` alongside cold-start HBM bounds.
3. **Exact equivalence rewrite family (`--rewrite-opt`)**: Uses Z3 `Optimize` + `UNSAT` over exact algebraic rewrites $\mathcal{R}_{\text{exact}}$ (MatMul chain associativity, shared-input GEMM fusion like QKV/SwiGLU, `Conv3x3` Direct vs. Winograd/FFT, and activation rematerialization) to prove the optimal rewrite-family floor and emit concrete prescriptions. Approximate algorithmic changes (e.g., sparse/linear attention) alter function outputs and stay outside $\mathcal{R}_{\text{exact}}$.

Actual `--precision-sweep --rewrite-opt` output on `transformer_block` (`RTX5090-measured`, `(1, 256, 512)`):

```text
[Precision Sweep] transformer_block on RTX5090-measured (shape=(1, 256, 512))
Format         2:4      T_fwd(us)  T_abs(us)     Q(MB)  vs_FP32 Binding  HighPrecOps
----------------------------------------------------------------------------------
FP32           no           41.03      19.53    49.033    1.00x memory   6 (norm=fp32)
BF16           no           25.98      19.53    24.517    1.58x serial   6 (norm=bf16)
FP8(g128)+2:4  yes          20.54      19.53    14.604    2.00x serial   6 (norm=bf16)

[RewriteOpt] transformer_block T_base=30.69us -> T_rewrite=30.69us (1.00x) proven=True groups=16
```

## Complex/Spectral Ops & Zero-Config Custom CUDA/Triton Synthesis

Proofline v0.9 traces complex/spectral models and arbitrary unseen third-party `@triton.jit`, `torch.autograd.Function`, and `TORCH_LIBRARY` C++/CUDA extensions on CPU **without requiring manual registration**:
- **Zero-registration automatic custom-op inference (`proofline/auto_custom.py`)**:
  1. **`@triton.jit` / `@triton.autotune`**: Automatically intercepts `KernelInterface.__getitem__`, parses the kernel's Python AST (`tl.load`, `tl.store`, `tl.dot`, loops) and `grid(META)` launch dimensions, binds pre-allocated `meta` output tensors, and computes compulsory HBM traffic plus Tensor Core / ALU / SFU FLOPs.
  2. **Unseen `torch.autograd.Function` & leaf CUDA wrappers**: Tries native execution first; when an uncompiled or CUDA-only extension fails on `meta`, automatically discovers any sibling pure-PyTorch reference (`*_ref`, `*_pytorch`, `*_core_pytorch`, `*_naive`) for exact shapes and FLOPs with 1-kernel fused HBM I/O, or synthesizes spatial/contraction/attention shapes and costs from `forward`'s signature.
  3. **Unseen `torch.ops.<ns>.<op>` (`TORCH_LIBRARY`)**: Automatically synthesizes `meta` outputs and fused Roofline costs from `func._schema` when a `Meta` kernel is absent.
- **Built-in exact handlers & `meta` guards**: Pre-calibrated analytical models for `DCNv4Function`, `DCNv3Function`, `MSDeformAttnFunction` / `FlashDeformAttnFunction`, `torchvision.ops.deform_conv2d`, `selective_scan_fn`, `mamba_chunk_scan_combined`, `cross_scan_fn`, `cross_merge_fn`, `flash_attn_func`, and `F.scaled_dot_product_attention`, plus `meta` guards for `torch.autocast`, `torch.cuda.device`, `.item()`, `torch.nonzero`, and boolean mask indexing. Optional manual overrides remain available via `register_custom_op`:

```python
import torch
from proofline import CustomOpCost, register_custom_op

register_custom_op(
    "my_fused_cuda_op",
    meta_fn=lambda x, w: torch.empty_like(x),
    cost_fn=lambda x, w, out=None: CustomOpCost(
        name="my_fused_cuda_op",
        kind="conv",
        flops_fwd=float(36 * x.numel()),
        kernels=1,
    ),
)
```

## Implementation-Invariant Canonical Optimal Graph (`--canonical`)

Unoptimized PyTorch code often inflates raw FLOPs, kernel launches, and intermediate HBM traffic via zero-initialized accumulators (`0 + x`, `Linear(0, W)`), redundant loop-invariant subexpressions, split sibling projections (`[W_q(x), W_k(x), W_v(x)]`), unfused manual attention (`softmax(Q @ K^T * scale) @ V`), unfolded inference `Conv/Linear + BatchNorm`, or suboptimal `(X @ W1) @ W2` parenthesization. Proofline v0.8 normalizes any model—including multi-input / `dict`-kwarg Diffusion/DiT/World Models, sparse `nn.Embedding` token lookups, and `ConvTranspose` decoders—into its **canonical optimal `ComputeDAG` $G^*$** (`trace_canonical_dag`, `canonical_report`, `--canonical`) and emits an **implementation-invariant Z3 + Lean 4 certificate** (`prove_canonical_bound_z3`, `emit_canonical_lean4_certificate`, [`proofs/CanonicalEquiv.lean`](proofs/CanonicalEquiv.lean)) so both the naive implementation and the extremely fused/reassociated implementation certify the **exact same canonical model lower bound** — plus `optimize_fx_module(model, example_input)` to materialize an executable `torch.fx.GraphModule`.

## Autoregressive LLM Decode Trajectory & Parametric MoE Skew Bounds

Static single-forward profiling misses the two dominant serving dynamics of modern LLMs and Mixture-of-Experts models. Proofline v0.9 (`proofline/llm_moe.py` & [`proofs/MoEAndDecodeBounds.lean`](proofs/MoEAndDecodeBounds.lean)) models and certifies both:
- **Two-phase `Prefill + Multi-Step KV-Cache Decode` (`analyze_llm_generation`, `llm_quantization_sweep`, `prove_llm_trajectory_z3`, `emit_llm_trajectory_lean4_certificate`)**: Models compute-bound Prefill `(B, L_0, D)` followed by $T_{\text{gen}}$ memory-bound Decode steps reading model weights plus linearly growing GQA/MQA/MHA KV cache $2 L B H_{kv} (L_0 + t) D_h b_{\text{kv}}$, along with `W4A16` / `W8A16` weight-only quantization (`0.5` / `1.0` B/weight in HBM dequantized onto `bf16` Tensor Cores, shifting the GEMV arithmetic intensity ridge point by `4x` / `2x`).
- **Data-dependent control flow, ultra-sparse hybrid MoE (`Qwen3.8-Flash-Next` / `Qwen3.5-122B-A10B`), & tiered VRAM + Host-DDR5 offload (`analyze_moe_routing_bounds`, `analyze_moe_offload_placement`, `prove_moe_routing_bounds_z3`, `prove_hybrid_moe_offload_bound_z3`)**: Proves the universal active-expert envelope $K \le A(\mathbf{n}) \le \min(E, K N)$ and per-rank EP Pigeonhole bounds across all valid token assignments $\sum_{e=1}^E n_e = K N$, $0 \le n_e \le N$, models 3:1 Gated-DeltaNet + QSA sparse-attention KV budgets (`qwen3_8_flash_next_config`, `qwen3_5_122b_a10b_config`) and host-offloaded N-gram lookup tables (`51.2B`), and certifies tiered GPU-VRAM + Host-DDR5 active-expert execution ceilings (`-ot "exps=CPU"` vs PCIe streaming vs naive layer swap).

## Computation-Graph Bottleneck & Rewrite Waterfall Advisor (`--advise` / `--advise-gguf`)

Knowing the theoretical latency floor still leaves open *how* to modify the computation graph to close the gap. Proofline v1.0 (`proofline/advisor.py`, `advise_torch_graph`, `advise_gguf_graph`, `--advise`, `--advise-gguf`) inspects every operator and tensor in a PyTorch `nn.Module` or quantized `.gguf` file and outputs a **ranked optimization waterfall** sorted by `saved_us`:
- **Horizontal sibling projection fusion & mixed-quantization blocker detection**: Spots sibling projections sharing an input (`Q+K+V`, `gate+up`, `SSM gate+alpha+beta`), quantifies SM wave tail savings across `N_SM` SMs, and flags mixed GGML quant types (e.g., `Q5_K` vs. `IQ4_XS`) blocking horizontal concatenation.
- **Skinny-matrix SM wave starvation & speculative batch-M (`MMVQ` vs. `MMQ`) dispatch**: Identifies narrow projections (`CTAs < 0.5 * N_SM`), evaluates small-batch `M = 1 + K_spec` lookup-table quantization overhead, and sweeps `spec_tokens` within `MMVQ_MAX_BATCH_SIZE` alongside confidence gating.
- **Epilogue, FlashAttention, recurrent SSM state, and canonical algebraic cleanup**: Quantifies exact HBM spill and launch reductions from fusing pointwise/norm chains, collapsing manual `O(N^2)` attention, and eliminating redundant subgraphs.
- **Weight-shared recurrent L2 reuse (`--recurrent-rollout`), `linalg` / scatter-atomic bottlenecks, and Chrome-trace 4-bucket attribution (`--from-trace` / `--profile-gap`)**: Proofline v1.1 detects shared parameters across unrolled recurrent steps to compute L2-resident rollout latency and the **free planning candidate batch size $B_{\text{free}}$**, models sequential panel steps and host-sync barriers in `torch.linalg.{qr,svd,cholesky,solve_triangular}` plus high-fan-in `cdist` / `index_add` / `scatter_reduce` atomic contention (`sweep_2d_phase_surface`), and decomposes offline `torch.profiler` Chrome traces into host launch bubbles, unfused spills, kernel suboptimality, and canonical model floors.

## Training Saturation & Multi-Program Concurrent Bounds (`--train-saturate` / `--pack-jobs`)

Single-model forward/backward tracing omits optimizer state traffic, gradient clipping syncs, and co-scheduled multi-job contention. Proofline v1.3 (`proofline/training_and_concurrency.py` & [`proofs/ConcurrencyAndTrainingBounds.lean`](proofs/ConcurrencyAndTrainingBounds.lean)) closes both gaps:
- **Full 6-stage training saturation planner (`analyze_training_saturation`, `--train-saturate`)**: Accounts for `Fwd + Bwd + Saved-Activation/Remat + GradClip + Optimizer(AdamW fused vs unfused) + Pinned H2D`, deriving safe `B_max_vram_store` / `B_max_vram_remat` (preventing WDDM shared-memory PCIe paging), compute-saturating `B_saturation`, net throughput tests for activation checkpointing, `grad_accum_steps` amortization, and minimum DataLoader throughput.
- **Multi-program & multi-seed concurrent lower bounds (`analyze_concurrent_workloads`, `sweep_optimal_job_packing`, `residual_gpu_envelope`, `prove_concurrent_makespan_z3`, `emit_concurrent_lean4_certificate`)**: Models $P$ homogeneous or heterogeneous workloads sharing Tensor Cores, FP32 ALUs, SFUs, HBM bandwidth, L2 capacity, VRAM capacity, and PCIe, proving when orthogonal compute+memory jobs overlap ($T_{\text{conc}} < \sum T_p$), when L2 thrashing or VRAM overflow makes concurrent execution slower than sequential queueing, and finding the optimal concurrency degree $P^*$ (`multiprocess` vs single-process `vmap` packing) when `batch_size` is scientifically locked.

## v1.4 Multi-GPU Collectives and Parallelism

Proofline v1.4 models per-rank link traffic and latency for all-reduce, reduce-scatter, all-gather, all-to-all, and point-to-point transfers. The standard Ring/Tree model charges per-step synchronization. The symmetric-memory model uses fabric latency and hardware multicast where the topology supports them. NCCL 2.27 introduced symmetric memory registration and specialized kernels. NCCL 2.28 exposed device-side LSA and Multimem primitives. Crossing node boundaries adds an uplink bandwidth and latency term. [Every Microsecond Matters (arXiv:2607.16100)](https://arxiv.org/abs/2607.16100) · [NCCL 2.28 Device API](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2287/user-guide/docs/usage/deviceapi.html)

`analyze_distributed_module` traces on meta tensors and reports per-GPU memory, exposed and overlapped communication, and the 1F1B step bound for DP/ZeRO/FSDP, TP+SP, CP, and PP. For dense and MoE LLM serving, use `analyze_distributed_llm` to model prefill, decode, KV-cache sharding, and EP routing skew. EP shares ranks with the other axes. Fit and throughput estimates depend on the supplied device, topology, and scheduling assumptions.

```bash
python -m proofline.cli --model examples/quickstart_models.py:transformer_block \
  --input 8,256,512 --dtype bf16 --phase train --gpu b200 \
  --dist tp=2,dp=2,zero=1,sp=1,protocol=symmetric_sol --formal-z3

python -m proofline.cli --model examples/quickstart_models.py:transformer_block \
  --input 64,256,512 --dtype bf16 --phase train \
  --recommend-parallel 4 --interconnect pcie5_p2p
```

With `--dist`, the leading input dimension is the per-replica microbatch. With `--recommend-parallel`, it is the fixed global batch. The advisor reports the best fitting layout, its modeled protocol upgrade gain where supported, and the Pareto frontier for latency, throughput, and memory. Z3 checks the modeled step bound. The Lean proofs cover multicast traffic, barrier overhead, overlap, SM allocation, and pipeline timing. [proofs/DistributedCollectivesBounds.lean](proofs/DistributedCollectivesBounds.lean)

## Machine-Checked Certificates & Explicit Assumptions (Z3 + SymPy + Lean 4)

Proofline couples empirical CPU tracing with machine-checked certificates inside an **explicit idealized roofline and scheduling model**. These certificates verify arithmetic and logical consistency under the model's axioms—they do not independently verify real silicon microcode, driver behavior, or compiler passes. Every bound rests on three explicit assumption layers:
1. **DAG trace fidelity**: `FakeTensorMode` / FX tracing faithfully captures all runtime ops, tensor shapes, and data dependencies (untraced Python side effects or dynamic data-dependent control flow fall outside the trace).
2. **Compulsory work & I/O ($W, Q$)**: the accounted FLOPs and memory traffic are genuinely unavoidable under the fixed algorithm, precision, or declared exact rewrite family $\mathcal{R}_{\text{exact}}$.
3. **Idealized hardware model**: abstract machine constants ($F_{\text{eff}}, B, \text{L2}, N_{\text{SM}}, \tau$) and scheduling/cache/fusion axioms match the target hardware and compiler regime.

> **Scope note on FlashAttention, compiler rewrites, and sparse/approximate methods:** Proofline never claims an unconditional physical bound over real silicon outside its declared model. Online-softmax `FlashAttention` fusion and algebraic rewrites (`(AB)C -> A(BC)`, sibling GEMM fusion, `Conv+BN` folding, `Conv3x3` Winograd/FFT, rematerialization) are handled explicitly inside `--canonical` ($G^*$) and `--rewrite-opt` ($\mathcal{R}_{\text{exact}}$); algorithmic approximations (sparse/linear attention), lower precision (`FP8`/`W4A16`), or speculative multi-token decoding alter $f(x)$, precision, or step semantics and are evaluated under their own explicit models (`--precision-sweep`, `analyze_llm_generation`, `analyze_gguf_generation`).

Within that explicit model:
- **Z3 SMT (`prove_lower_bound_z3`, `prove_microarch_bound_z3`, `prove_rewrite_family_z3`)**: Encodes per-node / per-unit resource conservation ($w_i \ge W_i$, $\sum w_i \le F_{\text{eff}} T$), DAG precedence, and pigeonhole VRAM spill constraints, checking `UNSAT` (with minimal `unsat_core`) below the floor alongside a `SAT` feasibility witness.
- **SymPy (`derive_symbolic_bounds`)**: Emits exact closed-form `W_fwd`, `W_train`, Hong–Kung tiled `Q_hk`, and compute-bound critical arithmetic intensity (`F / BW`).
- **Lean 4 (pure `import Std`, zero `sorry`, `lean -DwarningAsError=true`)**:
  - [`proofs/OperationalBounds.lean`](proofs/OperationalBounds.lean): Derives compute, memory, three-unit (`TC`/`ALU`/`SFU`), and critical-path lower bounds from local per-tick hardware capacity traces via Fubini double-summation swap (`OpTrace`, without assuming global `compute`/`memory` inequality fields).
  - [`proofs/PebbleIOBounds.lean`](proofs/PebbleIOBounds.lean): Proves cold-miss, pigeonhole VRAM spill (`|req| - V <= loadCount`), and Hong–Kung epoch access bounds (`<= M + loadCount`) by structural induction over an explicit cache state machine (`CacheState` + `ValidRun`).
  - [`proofs/PerfRulerBounds.lean`](proofs/PerfRulerBounds.lean) & [`proofs/MoEAndDecodeBounds.lean`](proofs/MoEAndDecodeBounds.lean): Universal DAG makespan theorems, quadratic KV-cache decode trajectory bounds, Top-$K$ MoE active-expert HBM envelope theorems, and auto-generated per-model certificates (sample in [`proofs/examples/RecurrentWM_RTX5090_Cert.lean`](proofs/examples/RecurrentWM_RTX5090_Cert.lean)).
  - [`proofs/ConcurrencyAndTrainingBounds.lean`](proofs/ConcurrencyAndTrainingBounds.lean) & [`proofs/DistributedCollectivesBounds.lean`](proofs/DistributedCollectivesBounds.lean): Multi-stream shared-unit conservation, complementary overlap witnesses, VRAM-spill slowdown criteria, NVLS multicast vs. Ring traffic bounds, barrier-free collective savings, compute–communication overlap, SM stealing, and `1F1B` pipeline makespan theorems.

## Contributing & License

Contributions, custom device presets, and new operator handlers are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md).

Released under the [MIT License](LICENSE).
