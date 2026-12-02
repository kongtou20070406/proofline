[English](README.md) · 简体中文

# Proofline

**零 GPU PyTorch 性能预算器：在显式理想化 Roofline / 调度模型下输出 Z3 + Lean 4 机器核验时延下界证书。**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/kongtou20070406/proofline/actions/workflows/ci.yml/badge.svg)](https://github.com/kongtou20070406/proofline/actions/workflows/ci.yml)

在花几天重写 Triton/CUDA kernel 或上卡反复压测之前，**Proofline** 只在纯 CPU 上通过 `FakeTensorMode` 与 `meta` 张量追踪任意 `torch.nn.Module`（**零显存占用、绝不修改原模型设备与权重**），算清三档硬件速度下限，并输出 **Z3 SMT 不可满足证明** 与 **Lean 4 机器证明证书**，先帮你摸清还剩多少优化空间、瓶颈在算力、显存带宽还是串行深度。

## 快速上手

不用占用任何 GPU，直接对比多个模型并输出 Z3 下界证明：

```bash
python -m proofline.cli \
  --model examples/quickstart_models.py:mlp_block examples/quickstart_models.py:transformer_block \
  --input 1,256,512 \
  --gpu rtx5090_measured \
  --dtype bf16 \
  --formal-z3
```

实测输出：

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

命令行同时支持带参零内存模型实例化（`--model "torch.nn:Linear(512, 2048)"`）、多输入与整数索引张量（`--input "1,512:long"` 或 `--input "obs=1,40;act=1,24,6"`）、大模型与 MoE 分层卸载预设（`--llm qwen3.8-flash-next --moe-offload`）以及全局 `--json` 机器输出；Python 侧也提供了一键诊断入口 `proofline.diagnose(model, example_input, gpu="auto")`。

Python 调用：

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

# 1. 计算阶段融合与持久核理论下界（零显存占用）
report = analyze(model, (1, 256, 512), gpu, dtype="bf16")
print(report["T_stage_fwd_us"], report["T_stage_train_us"], report["binding"])

# 2. 生成 Z3 UNSAT+SAT 证明与独立 Lean 4 证书
dag = dag_from_torch_module(model, (1, 256, 512), dtype="bf16", gpu=gpu)
z3_cert = prove_lower_bound_z3(dag, gpu, phase="train_store")
lean_cert = emit_lean4_certificate(dag, gpu, "TransformerCert.lean", phase="train_store", verify=False)
```

## 三档下界与瓶颈诊断

在不改数学定义、不降数值精度的前提下，Proofline 同时给出三档时延地板：

| 指标 | 定义公式 | 对应的工程优化极限 |
| --- | --- | --- |
| `T_abs_floor` | $\max(W_{\text{tot}}/F_{\text{eff}},\, Q_{\min}/B,\, S_{\text{crit}}\tau_{\text{graph}})$ | **跨层持久核下界**：在显式 `(F_eff, B, tau)` 屋顶/调度公理与固定 `(W, Q)` 下，假设全网片上 SRAM 融合（含 Hong–Kung 缓存下界）的一致性时延下界（代数等价改写见 `--canonical` 与 `--rewrite-opt`）。 |
| `T_stage_fwd` / `T_stage_train` | $\sum_{\ell} \max(W_\ell/F_{\text{eff}},\, Q_\ell/B,\, \tau_{\text{graph}})$ | **阶段融合优化极限**：对应高质量 Triton / `torch.compile` + CUDA Graph 融合逐元素与残差链路后的真实工程上限。 |
| `T_eager` | 阶段时延 $+ N_{\text{kernels}} \cdot \tau_{\text{eager}}$ | **未融合 Eager 参考线**：和前两档对比即可直接看出继续卷算子融合最多还能快几倍。 |

零拷贝视图算子（`view`、`reshape`、`permute`、`transpose`、`slice`、`unfold`、`chunk`）一律计为 `0 FLOP`、`0 B`、`0` 次 kernel 发射；会触发物理重排的非连续形状变换则会被自动识别计入。

三种瓶颈标签直接对应优化方向：
- **`compute`（算力受限）**：需砍 FLOPs 或换用更高算力卡/张量核；
- **`memory`（显存带宽受限）**：优先做算子融合与 SRAM 分块复用，单纯减 MACs 收益极小；
- **`serial`（串行深度受限）**：需缩短串行步数或跨步融合，盲目升级算力几乎不提速。

## 安装方式

安装核心 PyTorch 分析器（支持纯 CPU 环境，无需 GPU）：

```bash
pip install git+https://github.com/kongtou20070406/proofline.git
```

安装 Z3 SMT 与 SymPy 形式化验证扩展：

```bash
pip install "proofline[formal] @ git+https://github.com/kongtou20070406/proofline.git"
```

如需在本地用 Lean 4 编译证书，请安装 [Lean 4](https://leanprover.github.io/)（`>= v4.34.1`，并确保 `lean` 在 `PATH` 中或设置 `PROOFLINE_LEAN_BIN`）。

## 内置硬件预设与实机标定

| 预设名 | 厂商 / 架构 | 核心单元数 | 显存 / 统一内存 | L2 / 缓存 | BF16 / FP32 峰值 | 显存带宽 | 校准状态 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `rtx5090_measured` | NVIDIA `sm120` | 170 | 32 GB | 96 MB | 195.7 / 95.0 TF | 1,508 GB/s | **已实测** |
| `rtx5090` | NVIDIA `sm120` | 170 | 32 GB | 96 MB | 209.5\* / 104.8 TF | 1,792 GB/s | 官方理论峰值 |
| `apple_m4_pro_measured` | Apple `apple_m4` | 16 | 24 GiB | 24 MB | 5.99 / 5.26 TF | 213.5 GB/s | **已实测**（[`profiles/apple-m4-pro.json`](profiles/apple-m4-pro.json)） |
| `apple_m3_measured` | Apple `apple_m3` | 10 | 16 GiB | 8 MB | 2.53 / 2.32 TF | 85.8 GB/s | **已实测**（[`profiles/apple-m3.json`](profiles/apple-m3.json)） |
| `b200` | NVIDIA `sm100` | 148 | 192 GB | 128 MB | 2,250.0 / 80.0 TF | 8,000 GB/s | 官方参数·未实测待验证 |
| `h100` | NVIDIA `sm90` | 132 | 80 GB | 50 MB | 989.4 / 67.0 TF | 3,350 GB/s | 官方参数·未实测待验证 |
| `a100` | NVIDIA `sm80` | 108 | 80 GB | 40 MB | 312.0 / 19.5 TF | 2,039 GB/s | 官方参数·未实测待验证 |
| `l4` / `t4` | NVIDIA `sm89` / `sm75` | 58 / 40 | 24 / 16 GB | 48 / 4 MB | 121 / 65 TF (BF16/FP16) | 300 / 320 GB/s | 官方参数·未实测待验证 |
| `mi300x` / `mi325x` | AMD `cdna3` | 304 | 192 / 256 GB | 256 MB | 1,307.4 / 163.4 TF | 5,300 / 6,000 GB/s | 官方参数·未实测待验证 |
| `tpu_v6e` / `tpu_v5p` | Google TPU | 2 / 8 MXUs | 31.25 / 95 GB | 64 / 128 MB | 918 / 459 TF (BF16) | 1,638 / 2,765 GB/s | 官方参数·未实测待验证 |
| `m3_ultra` / `m4_max` | Apple Silicon | 80 / 40 | 512 / 128 GB | 96 / 48 MB | 28.3 / 16.6 TF (1:1 BF16/FP32) | 819 / 546 GB/s | 官方参数·未实测待验证 |

> *\*RTX 5090 官方白皮书理论峰值（`sm120`，170 SM @ 2.41 GHz，512-bit 28 Gbps GDDR7 = 1,792 GB/s）：稠密 BF16/FP16 Tensor Core 在 FP32 累加下（PyTorch/cuBLAS 默认模式）为 **209.5 TF**（`rtx5090_measured` 实测达 195.7 TF = 93.4%，FP32 实测 95.0/104.8 TF = 90.6%，GDDR7 实测 1,508/1,792 GB/s = 84.2%）；在 FP16 累加或稠密 FP8 下为 **419.0 TF**（稠密 NVFP4 / 2:4 稀疏 FP8 为 `838.0 TF`）。*
>
> **实测状态说明：** 当前 `rtx5090_measured`、`apple_m4_pro_measured`（[`profiles/apple-m4-pro.json`](profiles/apple-m4-pro.json)）与 `apple_m3_measured`（[`profiles/apple-m3.json`](profiles/apple-m3.json)）已完成真实硬件标定，其余芯片均基于官方公开白皮书参数建模（**未实测，待实机验证**）。如果你手头有 H100、B200、MI300X 或 Apple Silicon 设备，跑一条 15 秒命令即可生成实测 JSON 档：

```bash
python -m proofline.measure_machine --json --out profiles/your-device.json
```

## v4 微架构五项约束与跨芯片横评（`--compare-gpus --microarch`）

Proofline v4 在显式 Roofline + Z3 + Lean 4 调度模型中加入了**五项微架构约束**：
1. **SM 波次量化 / TPU 脉动阵列填充**：当 CTA 数不足或不是 $N_{\text{SM}}$ 整数倍时计入空转惩罚（TPU 上按 $128\times 128$ / $256\times 256$ MXU 对齐率计算）。
2. **三单元执行上限**：把 FLOPs 拆进 **Tensor Core**、**FP32 ALU** 与 **SFU（`exp`/`rsqrt`/`softmax`/`gelu`）** 三条独立屋顶。
3. **三级存储与片上分块**：纳入 `SMEM + TMEM` 分块容量、L2 / Infinity Cache / SLC 驻留与 HBM 带宽。
4. **跨 SM 全局栅栏 vs. Cluster DSM**：工作集超出单 CTA / Cluster DSM 容量时强制计入跨 SM 同步延迟。
5. **大模型显存溢出与主机内存搬运（`--kv-cache-gb`）**：支持零内存 `meta` 张量追踪大模型，超出可用显存时自动算出 PCIe offload 搬运下界与最小不溢出卡数（Apple 统一内存免除 PCIe 搬运）。

`transformer_block`（`(1, 256, 512)`，`bf16`）跨芯片 `--compare-gpus` 实测输出：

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

## 适用边界与 v3 扩展（多精度、L2 驻留与等价改图）

`T_abs_floor` 仅在**计算图与精度不变**时构成硬下限。Proofline v3 对三种突破朴素基准下限的路径给出了显式建模：
1. **多精度与 2:4 结构化稀疏（`--precision-sweep`）**：切到 `FP8`/`INT8`/`INT4` 或开启 2:4 硬件稀疏会更新 `F_eff` 与字节流量 `b`（含分组量化 scale 元数据开销），同时强制 `LayerNorm`、`RMSNorm`、`Softmax` 与残差累加保留高精度（`>= bf16/fp32`）。
2. **L2 Cache 稳态驻留**：当权重与活跃激活总量小于芯片 L2 容量（例如 RTX 5090 的 96 MB）时，`phase_report` 会在冷启动 HBM 下界之外同步给出 `T_l2_resident_us`。
3. **严格等价改写族与改图处方（`--rewrite-opt`）**：通过 Z3 `Optimize` + `UNSAT` 在严格代数等价改写族 $\mathcal{R}_{\text{exact}}$（矩阵链结合律、同输入 QKV/SwiGLU 融合、`Conv3x3` Direct/Winograd/FFT 切换、激活重计算权衡）内求得最低时延下界并输出改图处方；稀疏/线性注意力等近似算法会改变输出函数，归为近似对照，不混入严格等价证明。

`transformer_block` 在 `RTX5090-measured`（`(1, 256, 512)`）下的 `--precision-sweep --rewrite-opt` 实测输出：

```text
[Precision Sweep] transformer_block on RTX5090-measured (shape=(1, 256, 512))
Format         2:4      T_fwd(us)  T_abs(us)     Q(MB)  vs_FP32 Binding  HighPrecOps
----------------------------------------------------------------------------------
FP32           no           41.03      19.53    49.033    1.00x memory   6 (norm=fp32)
BF16           no           25.98      19.53    24.517    1.58x serial   6 (norm=bf16)
FP8(g128)+2:4  yes          20.54      19.53    14.604    2.00x serial   6 (norm=bf16)

[RewriteOpt] transformer_block T_base=30.69us -> T_rewrite=30.69us (1.00x) proven=True groups=16
```

## 复数/频域算子与零配置自定义 CUDA/Triton 自动推断

Proofline v0.9 原生支持复数/FFT 网络，并对任意未注册的第三方 `@triton.jit`、`torch.autograd.Function` 与 `TORCH_LIBRARY` C++/CUDA 算子实现**零手动注册自动推断**：
- **零注册自定义算子自动发现与代价合成（`proofline/auto_custom.py`）**：
  1. **`@triton.jit` / `@triton.autotune` 自动解析**：拦截 `KernelInterface.__getitem__`，静态解析 Triton Python AST（`tl.load`、`tl.store`、`tl.dot` 与循环次数）及 `grid(META)` 启动维度，自动绑定预分配的 `meta` 输出张量并精确计入必选 HBM 读写与 Tensor Core / ALU / SFU 计算量。
  2. **未注册 `torch.autograd.Function` 与底层 CUDA 包装函数**：优先尝试原生执行；当未编译或仅限 CUDA 的扩展在 `meta` 上报错时，自动在同模块检索纯 PyTorch 参考实现（`*_ref`、`*_pytorch`、`*_core_pytorch`、`*_naive`）以提取精确输出形状与数学 FLOPs（同时按融合单核计边界 HBM 流量），或依据 `forward` 卷积/张量缩并签名自动合成形状与代价。
  3. **未注册 `torch.ops.<ns>.<op>`（`TORCH_LIBRARY`）**：当算子缺失 `Meta` 实现时自动解析 `func._schema` 合成 `meta` 输出与融合代价，保证整网追踪不断裂。
- **内置精确规则与动态控制流防护**：内置 `DCNv4Function`、`DCNv3Function`、`MSDeformAttnFunction` / `FlashDeformAttnFunction`、`torchvision.ops.deform_conv2d`、`selective_scan_fn`、`mamba_chunk_scan_combined`、`cross_scan_fn`、`cross_merge_fn`、`flash_attn_func` 与 `F.scaled_dot_product_attention` 规则，并在 `meta` 上安全兜底 `torch.autocast`、`torch.cuda.device`、`.item()`、`torch.nonzero` 与布尔掩码索引。如需手工覆盖特定解析代价，仍可调用 `register_custom_op`：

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

## 实现无关的最优规范计算图与统一下界（`--canonical`）

未优化的朴素 PyTorch 实现常常混入全零状态空转（`0 + x`、`Linear(0, W)`）、循环内不变量重复求值、未合并的同输入投影（`[W_q(x), W_k(x), W_v(x)]`）、手写分步注意力（`softmax(Q @ K^T * scale) @ V`）、推理态未折叠的 `Conv/Linear + BatchNorm` 或次优矩阵链括号顺序 `(X @ W1) @ W2`。Proofline v0.8 支持多位置/字典参数模型（Diffusion/DiT/世界模型）、稀疏词表 `nn.Embedding` 按实际索引行计访存以及 `ConvTranspose` 精确计数，通过零元消去、视图归并哈希公共子表达式消除（CSE/LICM）、手写注意力归并 FlashAttention、推理 BN 仿射折叠、矩阵链结合律动态规划与同源投影合并，自动构建**最优规范计算图 $G^*$**（`trace_canonical_dag`、`canonical_report`、`--canonical`），并输出**实现无关的 Z3 + Lean 4 下界证书**（`prove_canonical_bound_z3`、`emit_canonical_lean4_certificate`、[`proofs/CanonicalEquiv.lean`](proofs/CanonicalEquiv.lean)），保证同一算子的朴素写法与极限优化写法证明出**完全一致的硬件时延下界**；对静态图还可调用 `optimize_fx_module(model, example_input)` 直接产出可执行、数值等价的加速后 `torch.fx.GraphModule`。

## 自回归大模型两阶段解码轨迹与 MoE 负载倾斜双界建模

单次静态形状前向无法刻画自回归生成的动态 KV 缓存增长与专家路由倾斜。Proofline v0.9（`proofline/llm_moe.py` 与 [`proofs/MoEAndDecodeBounds.lean`](proofs/MoEAndDecodeBounds.lean)）对两类场景给出了精确建模与形式化证明：
- **两阶段 `Prefill + 多步 KV-Cache Decode` 与权重量化拐点平移（`analyze_llm_generation`、`llm_quantization_sweep`、`prove_llm_trajectory_z3`、`emit_llm_trajectory_lean4_certificate`）**：联合建模算力受限的 Prefill `(B, L_0, D)` 与 $T_{\text{gen}}$ 步显存带宽受限的逐词元 Decode（每步重读模型权重并读取线性增长的 GQA/MQA/MHA KV 缓存 $2 L B H_{kv} (L_0 + t) D_h b_{\text{kv}}$），原生支持 `W4A16` / `W8A16` 权重量化（权重按 `0.5` / `1.0` 字节读 HBM、寄存器反量化后按 `bf16` 上 Tensor Core，将解码算术强度拐点平移 `4x` / `2x`）。
- **数据依赖控制流、超稀疏混合 MoE（`Qwen3.8-Flash-Next` / `Qwen3.5-122B-A10B`）与显存 + 主机内存分层卸载（`analyze_moe_routing_bounds`、`analyze_moe_offload_placement`、`prove_moe_routing_bounds_z3`、`prove_hybrid_moe_offload_bound_z3`）**：在全体合法路由分配 $\sum_{e=1}^E n_e = K N, \, 0 \le n_e \le N$ 上证明激活专家包络 $K \le A(\mathbf{n}) \le \min(E, K N)$ 与多卡 EP 鸽巢下界，原生支持 3:1 Gated-DeltaNet + QSA 稀疏注意力预算（`qwen3_8_flash_next_config`、`qwen3_5_122b_a10b_config`）与外挂 51.2B N-gram 查表，并形式化证明单卡显存容量约束下 GPU 驻留主干 + 主机 DDR5 稀疏激活专家分层执行下界。

## 计算图瓶颈定位与改图收益排序器（`--advise` / `--advise-gguf`）

光知道理论地板是多少，往往还看不出“下一步该改计算图的哪几个节点才能提速”。Proofline v1.0（`proofline/advisor.py`、`advise_torch_graph`、`advise_gguf_graph`、`--advise`、`--advise-gguf`）直接扫描任意 PyTorch `nn.Module` 或本地 `.gguf` 权重张量图，按预计可省下的微秒数从高到低输出**计算图改写瀑布处方单**：
- **同源投影横向合并与混合量化阻断诊断**：自动揪出共享同一输入激活的兄弟矩阵乘（`Q+K+V`、`ffn_gate+ffn_up`、混合线性注意力的 `attn_gate+ssm_alpha+ssm_beta`），计入合并前后的 SM 波次尾数收益，并明确标出阻断合并的混合量化格式（例如 `Q5_K` 与 `IQ4_XS` 混排）。
- **窄矩阵 SM 波次空转与投机批验 `M=1+K` 分派退化**：定位输出行数不足 `0.5 * N_SM` 的极窄投影（如 `N=48` 在 170 SM 卡上的空转），量化非线性查表量化（`IQ4_XS` 等）在小批量投机验证时的 `MMVQ/MMQ` 分派损耗，并在 `MMVQ_MAX_BATCH_SIZE=8` 边界内自动扫描最优 `spec_tokens` 与置信度门限。
- **尾声融合、手写注意力折叠、SSM 持久核与代数冗余清理**：逐项核算消除中间张量 HBM 落盘、合并细碎状态递推算子与清除死分支/零元冗余的真实收益。
- **权共享循环 L2 驻留与免费规划批大小（`--recurrent-rollout`）、矩阵分解/点云散射诊断与离线 Trace 四段式归因（`--from-trace` / `--profile-gap`）**：Proofline v1.1 自动识别展开循环中的共享权重，计算 L2 驻留态时延与不显著增加单步延迟的**免费并行候选轨迹数 $B_{\text{free}}$**；补齐 `torch.linalg.{qr,svd,cholesky,solve_triangular}` 的逐列串行步数与主机同步屏障识别，以及 `cdist`、`index_add`、`scatter_reduce` 高扇入原子写冲突与二维相图扫描（`sweep_2d_phase_surface`）；并支持直接读取 Colab/本地导出的 `torch.profiler` JSON 将实测时延拆解为调度空转、未融合读写、算子核效率差距与规范图下界四部分。

## 训练饱和规划与多路程序并发下界（`--train-saturate` / `--pack-jobs`）

仅看单模型前反向会漏掉优化器状态读写、梯度裁剪同步以及同卡多任务争抢。Proofline v1.3（`proofline/training_and_concurrency.py` 与 [`proofs/ConcurrencyAndTrainingBounds.lean`](proofs/ConcurrencyAndTrainingBounds.lean)）统一建模并证明这两块边界：
- **完整训练步六段式饱和规划（`analyze_training_saturation`、`--train-saturate`）**：将一步训练拆解为 `前向 + 反向 + 激活保存/重计算 + 梯度裁剪 + 优化器更新（AdamW 未融合 vs fused=True）+ 锁页 H2D 喂数`，精确给出避开共享内存换页的最大微批大小 `B_max_vram_store` / `B_max_vram_remat`、吃满算力的饱和批大小 `B_saturation`、激活重计算净吞吐判据、梯度累加步数与最低 DataLoader 吞吐要求。
- **多路程序与锁死超参多种子并发下界（`analyze_concurrent_workloads`、`sweep_optimal_job_packing`、`residual_gpu_envelope`、`prove_concurrent_makespan_z3`、`emit_concurrent_lean4_certificate`）**：对共享同一张芯片 Tensor Core、FP32 ALU、SFU、HBM 带宽、L2 容量、显存容量与 PCIe 通道的 $P$ 个同构/异构任务联合求守恒下界，定量区分异构互补重叠（$T_{\text{conc}} < \sum T_p$）、同构撞墙、L2 互踢悬崖与总显存越界导致的并发慢于串行排队，并在科学实验锁死 `batch_size` 时给出最优同卡并跑路数 $P^*$（对比多进程与单进程 `vmap` 合包）。

## v1.4 多卡集合通信与并行策略

Proofline v1.4 按卡估算 AllReduce、ReduceScatter、AllGather、AllToAll 和点对点传输的链路字节数与时延。标准 Ring/Tree 按通信步计入同步开销。支持对称内存与硬件组播的拓扑可以按设备侧路径建模。NCCL 2.27 引入对称内存注册和专用通信内核，NCCL 2.28 提供设备侧 LSA 和 Multimem 接口。跨节点时另计上联带宽和时延。[Every Microsecond Matters (arXiv:2607.16100)](https://arxiv.org/abs/2607.16100) · [NCCL 2.28 设备接口](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2287/user-guide/docs/usage/deviceapi.html)

`analyze_distributed_module` 用 meta 张量追踪模型，给出 DP/ZeRO/FSDP、TP+SP、CP 和 PP 下的单卡显存、暴露与重叠通信以及 1F1B 步时下界。`analyze_distributed_llm` 面向稠密与 MoE 大模型推理，可估算预填充、逐词元解码、KV 缓存分片和 EP 路由倾斜。EP 与其他并行轴共享 rank。显存和吞吐估算依赖所给的设备、拓扑和调度假设。

```bash
python -m proofline.cli --model examples/quickstart_models.py:transformer_block \
  --input 8,256,512 --dtype bf16 --phase train --gpu b200 \
  --dist tp=2,dp=2,zero=1,sp=1,protocol=symmetric_sol --formal-z3

python -m proofline.cli --model examples/quickstart_models.py:transformer_block \
  --input 64,256,512 --dtype bf16 --phase train \
  --recommend-parallel 4 --interconnect pcie5_p2p
```

`--dist` 将输入首维用作每个 DP 副本的微批大小。`--recommend-parallel` 将首维固定为全局批大小，输出显存可容纳的最优方案、支持时切换通信协议的预计收益，以及时延、吞吐、显存的 Pareto 前沿。Z3 核验调度模型下的步时下界。Lean 证明覆盖组播流量、同步开销、计算通信重叠、SM 分配以及流水线耗时。[proofs/DistributedCollectivesBounds.lean](proofs/DistributedCollectivesBounds.lean)

## 机器核验下界证书与三层显式假设（Z3 + SymPy + Lean 4）

Proofline 将纯 CPU 图追踪与**显式理想化 Roofline / 调度模型**下的机器核验绑定在一起。Z3 与 Lean 4 证明的是“在该组显式调度与硬件公理内部不存在更快的合法调度”，而不是对真实芯片微码、驱动或编译器实现做端到端语义验证。每份证书都显式依赖三层假设：
1. **计算图追踪保真度**：`FakeTensorMode` / FX 追踪是否完整捕获了真实运行时的全部算子、张量形状与依赖关系（未被追踪的动态控制流或外部副作用不在覆盖范围内）。
2. **必做计算与访存量（$W, Q$）的不可回避性**：所统计的 FLOPs 与访存流量在固定算法、精度或声明的严格等价改写族 $\mathcal{R}_{\text{exact}}$ 下是否确实无法绕开。
3. **理想化硬件与调度模型边界**：抽象硬件参数（$F_{\text{eff}}, B, \text{L2}, N_{\text{SM}}, \tau$）及缓存/融合/同步公理是否贴合目标芯片与编译器实际行为。

> **关于 FlashAttention、编译器改写与稀疏/近似算法的边界说明：** Proofline 始终给出**显式理想化 Roofline / 调度模型下的数学一致性下界**，从不宣称脱离模型假设去“证明真实硅片跑不到更快”。手写注意力切到 `FlashAttention` 以及精确代数改写（结合律 `(AB)C -> A(BC)`、同源投影合并、推理 `Conv+BN` 折叠、`Conv3x3` Winograd/FFT、激活重计算）均已纳入 `--canonical`（$G^*$）与 `--rewrite-opt`（$\mathcal{R}_{\text{exact}}$）边界内统一求下界；而稀疏/线性注意力、降精度（`FP8`/`W4A16`）或投机解码改变了原函数映射 $f(x)$、数值精度或单步生成协议，应在各自对应的显式模型（`--precision-sweep`、`analyze_llm_generation`、`analyze_gguf_generation`）下重新评估。

在此显式模型内：
- **Z3 SMT（`prove_lower_bound_z3`、`prove_microarch_bound_z3`、`prove_rewrite_family_z3`）**：显式编码逐算子/逐单元资源守恒（$w_i \ge W_i$、$\sum w_i \le F_{\text{eff}} T$）、DAG 因果依赖与鸽笼显存溢出约束，以 `UNSAT` 与最小冲突核检验不存在更低合法时延，并给出可达 `SAT` 见证。
- **SymPy（`derive_symbolic_bounds`）**：自动推导 `W_fwd`、`W_train`、Hong–Kung 分块 I/O 及算力/访存临界算术强度（`F / BW`）。
- **Lean 4（纯 `import Std`、零 `sorry`、`lean -DwarningAsError=true` 零警告）**：
  - [`proofs/OperationalBounds.lean`](proofs/OperationalBounds.lean)：从离散时间步的局部硬件容量轨迹出发，通过 Fubini 双重求和交换直接推导出算力、访存、三单元（`TC`/`ALU`/`SFU`）与关键路径下界（不再把全局不等式假设为结构字段）。
  - [`proofs/PebbleIOBounds.lean`](proofs/PebbleIOBounds.lean)：在显式缓存状态机（`CacheState` + `ValidRun`）上按结构归纳证明冷启动未命中、鸽笼显存溢出（`|req| - V <= loadCount`）与 Hong–Kung 时间片访问上界（`<= M + loadCount`）。
  - [`proofs/PerfRulerBounds.lean`](proofs/PerfRulerBounds.lean) 与 [`proofs/MoEAndDecodeBounds.lean`](proofs/MoEAndDecodeBounds.lean)：通用调度下界定理、KV-Cache 二次累积流量恒等式、Top-$K$ MoE 激活专家显存流量上下包络定理与逐模型自动证书（参考样例 [`proofs/examples/RecurrentWM_RTX5090_Cert.lean`](proofs/examples/RecurrentWM_RTX5090_Cert.lean)）。
  - [`proofs/ConcurrencyAndTrainingBounds.lean`](proofs/ConcurrencyAndTrainingBounds.lean) 与 [`proofs/DistributedCollectivesBounds.lean`](proofs/DistributedCollectivesBounds.lean)：同卡多流资源守恒、计算访存正交重叠见证、总显存溢出劣于串行判据、硬件组播相对 Ring 流量下界、去栅栏逐层延迟节省、计算通信重叠、通信占 SM 折损及 `1F1B` 流水线气泡下界定理。

## 参与贡献与开源协议

欢迎提交新算子支持、自定义芯片档案或问题反馈，请阅读 [`CONTRIBUTING.md`](CONTRIBUTING.md)。

本项目基于 [MIT License](LICENSE) 开源。
