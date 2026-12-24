"""CPU-only regression coverage for Volta, mixed KV and stack estimates."""
import json
import subprocess
import sys
from dataclasses import replace

import pytest
import torch

import proofline as pl
from proofline import advisor, cli, mcp_server, ptx_verify, subcommands
from proofline.arch_specs import ArchCapability, compute_sm_occupancy, get_arch_capability
from proofline.autodiff_bounds import dag_from_op
from proofline.devices import GPU_PRESETS as GPUS
from proofline.distributed import INTERCONNECT_PRESETS, infer_interconnect
from proofline.fusion_blueprint import _max_warps_per_sm
from proofline.llm_moe import LLMQuantSpec, analyze_llm_generation, load_hf_config
from proofline.meter import analyze
from proofline.microarch import _effective_tc_dtype, evaluate_microarch_dag
from proofline.ptx_perf import _resolve_device_for_arch


@pytest.mark.parametrize("name,gb,fabric,rate", [
    ("v100", 16, "nvlink2_p2p", 150),
    ("v100_32gb", 32, "nvlink2_p2p", 150),
    ("v100_pcie", 16, "pcie3_p2p", 12.5),
    ("v100_measured", 16, "pcie3_p2p", 10.16),
])
def test_volta_presets(name, gb, fabric, rate):
    gpu = GPUS[name]
    assert gpu.arch == "sm70" and gpu.vram_gb == gb
    assert not (gpu.supports_bf16 or gpu.supports_fp8 or gpu.supports_fp4)
    assert gpu.sfu_flops() == gpu.F_fp32 / 8
    cap = get_arch_capability(gpu)
    assert isinstance(cap, ArchCapability)
    assert cap.max_smem_per_cta_kb == 96.0
    assert cap.max_warps_per_sm == _max_warps_per_sm(gpu) == 64
    assert not cap.has_cp_async and cap.mma_atoms["fp16"][1:] == (8, 8, 4)
    assert compute_sm_occupancy(32, 128, 48 * 1024, gpu)["resident_ctas_per_sm"] == 2
    assert compute_sm_occupancy(32, 128, 96 * 1024 + 1, gpu)["resident_ctas_per_sm"] == 0
    link = infer_interconnect(gpu)
    assert (link.name, link.bw_uni_gbs) == (fabric, rate)
    assert INTERCONNECT_PRESETS[fabric].bw_uni_gbs == (150 if fabric == "nvlink2_p2p" else 12.5)


@pytest.mark.parametrize("name", ["v100", "t4"])
@pytest.mark.parametrize("dtype", ["fp16", "bf16", "fp8", "int4", "nvfp4"])
def test_pre_ampere_tensor_cores(name, dtype):
    gpu = GPUS[name]
    assert _effective_tc_dtype(gpu, dtype) == "fp16"
    report = evaluate_microarch_dag(dag_from_op("gemm", gpu, dtype=dtype), gpu)
    assert report["effective_tc_dtype"] == "fp16"
    assert ("lacks native BF16" in " ".join(report["advice"])) == (dtype == "bf16")


def test_advisor_probe(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "Tesla V100-SXM2-16GB")
    assert advisor._resolve_gpu_arg("auto") is GPUS["v100"]


@pytest.mark.parametrize("arch,key", [("sm_70", "v100"), ("sm70", "v100"), ("sm_75", "t4"), ("sm75", "t4")])
def test_ptx_resolution(arch, key, monkeypatch, capsys):
    assert _resolve_device_for_arch(arch)[0] is GPUS[key]
    monkeypatch.setattr(cli, "load_target", lambda _: object())
    monkeypatch.setattr(ptx_verify, "verify_triton_kernel", lambda fn, **kw: {"gpu": kw["gpu"]})
    args = {"target": "demo:kernel", "arch": arch}
    assert mcp_server._execute_tool("proofline_verify_ptx", args)["gpu"] == key
    subcommands._cmd_verify_ptx(["demo:kernel", "--arch", arch, "--json"])
    assert json.loads(capsys.readouterr().out)["gpu"] == key


@pytest.fixture
def muse():
    return {
        "_name_or_path": "Muse-Glimmer-1.5-30B", "num_hidden_layers": 52,
        "hidden_size": 4096, "intermediate_size": 40960, "num_attention_heads": 32,
        "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 128000,
        "sliding_window": 2048, "layer_types": ["sliding_attention"] * 39 + ["full_attention"] * 13,
    }


@pytest.mark.parametrize("full", [13, 17, 0, 52])
def test_exact_window_allocation_and_decode(muse, full):
    # 17/52 cannot be recovered by rounding the period.
    muse["layer_types"] = ["sliding_attention"] * (52 - full) + ["full_attention"] * full
    cfg = load_hf_config(muse)
    assert (cfg.num_sliding_layers, cfg.num_full_layers) == (52 - full, full)
    r = analyze_llm_generation(cfg, "2xv100", prompt_len=32766, gen_len=2, batch_size=2, quant="nvfp4")
    unit = 2 * 8 * 128 * 2
    expected = unit * (full * 32768 + (52 - full) * 2048)
    assert r["kv_bytes_per_sequence"] == expected
    assert r["vram_kv_cache_GB"] == pytest.approx(2 * expected / 1e9)
    assert r["kv_bytes_per_token_retained"] == full * unit
    assert r["Q_kv_read_total_MB"] * 1e6 == pytest.approx(2 * (2 * expected - 3 * full * unit))
    if full < 52:
        assert expected < unit * 52 * 32768


def test_fit_kv_precision(muse, tmp_path, capsys):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(muse), encoding="utf8")
    for gpu, tag in [("2xv100", "FP16"), ("h100", "BF16")]:
        r = analyze_llm_generation(load_hf_config(muse), gpu, quant="nvfp4", gen_len=1)
        assert r["quant_label"] == "NVFP4/KV-" + tag
        subcommands._cmd_fit([str(path), "--gpu", gpu, "--quant", "nvfp4", "--gen-len", "2"])
        assert r["quant_label"] in capsys.readouterr().out
    forced = LLMQuantSpec("nvfp4", kv_dtype="bf16")
    assert forced.for_device(GPUS["v100"]).effective_kv_dtype == "bf16"


@pytest.mark.parametrize("dtype,b", [("fp16", 2), ("fp32", 4)])
def test_head_storage_and_reads(muse, dtype, b):
    cfg = load_hf_config(muse)
    q = LLMQuantSpec("nvfp4")
    packed, mixed = [analyze_llm_generation(cfg, GPUS["v100"], quant=spec, gen_len=1)
                     for spec in (q, replace(q, lm_head_dtype=dtype))]
    delta = cfg.vocab_size * cfg.d_model * (b - 0.5625)
    for key, scale in [("vram_weights_GB", 1e9), ("Q_weights_per_step_MB", 1e6), ("Q_prefill_MB", 1e6)]:
        assert (mixed[key] - packed[key]) * scale == pytest.approx(delta)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4", "int4", "w4a16", "w4a8", "fp8", "fp8_block", "mxfp8", "mxfp6"])
def test_software_dequant(muse, fmt):
    cfg = load_hf_config(muse)
    def run(gpu, length):
        return analyze_llm_generation(cfg, GPUS[gpu], prompt_len=length, gen_len=2, quant=fmt)

    r = run("v100", 1024)
    assert r["dequant_mode"] == "software" and "ESTIMATED" in r["dequant_overhead_note"]
    assert r["dequant_overhead_us"] > run("v100", 512)["dequant_overhead_us"] > 0
    assert r["T_prefill_us"] == pytest.approx(r["T_prefill_floor_us"] + r["dequant_overhead_us"])
    assert run("b200", 1024)["dequant_overhead_us"] == 0


@pytest.mark.parametrize("fmt,weight,act", [
    ("nvfp4", .5625, .5625), ("mxfp4", .53125, .53125), ("mxfp6", .78125, .78125),
    ("mxfp8", 1.03125, 1.03125), ("fp8", 1, 1), ("fp8_block", 1.03125, 1.03125),
    ("int4", .5, .5), ("int8", 1, 1), ("w4a16", .5, 2), ("w4a8", .5, 1),
    ("w8a16", 1, 2), ("fp16_accum", 2, 2), ("awq", .5, 2), ("nv_fp4", .5625, .5625),
])
def test_meter_storage_vs_execution(fmt, weight, act):
    model = torch.nn.Linear(32, 16, bias=False)
    r = analyze(model, (4, 32), GPUS["v100"], dtype=fmt)
    assert r["ok"], r["error"]
    assert r["trace_dtype"] == "float16" and model.weight.dtype == torch.float32
    assert r["dtype_key"] == {"awq": "w4a16", "nv_fp4": "nvfp4"}.get(fmt, fmt)
    for key in ("Q_fused_MB", "Q_unfused_MB", "Q_min_io_MB"):
        assert r[key] * 1e6 == pytest.approx(32 * 16 * weight + 4 * (32 + 16) * act)


def test_unknown_dtype():
    with pytest.raises(ValueError, match="Unsupported dtype"):
        analyze(torch.nn.Identity(), (2, 4), GPUS["v100"], dtype="bogus_dtype")


@pytest.mark.parametrize("gpu", ["h100", "v100", "v100_measured"])
def test_stack_comparison(gpu):
    r = pl.compare_host_device_stacks(2, gpu, num_kernels_in_chain=4)
    json.dumps(r, allow_nan=False)
    assert r["kind"] == "host_device_stack_comparison"
    assert r["provenance"] == "ESTIMATED_WITH_CALIBRATION_ANCHORS"
    assert len(r["rows"]) == len(pl.HOST_LANGS) * len(pl.DEVICE_BACKENDS)
    assert r["recommended_stack"] == r["rows"][0]
    times = [x["total_wall_us"] for x in r["rows"] if x["feasible"]]
    assert times == sorted(times)
    rows = {x["host_lang"]: x for x in r["rows"] if x["device_backend"] == "cuda_cpp_cute"}
    wall = {h: row["total_wall_us"] for h, row in rows.items()}
    assert wall["cuda_graph"] < min(wall["cpp_aot"], wall["rust_aot"])
    assert max(wall["cpp_aot"], wall["rust_aot"]) < wall["python_eager"]
    assert wall["rust_aot"] == pytest.approx(wall["cpp_aot"], rel=.05)
    assert rows["pdl_graph"]["feasible"] == (gpu == "h100")
    if gpu == "h100":
        assert wall["pdl_graph"] < wall["cuda_graph"]
    if gpu == "v100_measured":
        assert rows["python_eager"]["dispatch_us_per_kernel"] == pytest.approx(10.09)
        assert rows["cuda_graph"]["dispatch_us_per_kernel"] == pytest.approx(1.69)
    assert "rust_aot" in pl.format_host_device_report(r)


def test_cpu_parity_and_dynamic_graph():
    r = pl.compare_host_device_stacks(1, static_shapes=False, is_compute_bound=False, work_bytes=1e6,
                                      stacks=[("cpp_aot", "cpu_c_simd"), ("rust_aot", "cpu_rust_simd"),
                                              ("cuda_graph", "triton")])
    c, rust, graph = r["rows"]
    assert not graph["feasible"]
    assert c["total_wall_us"] == pytest.approx(rust["total_wall_us"], rel=.05)


def test_lazy_api_and_mcp():
    code = """
import sys, time
start = time.perf_counter()
import proofline as pl
elapsed = time.perf_counter() - start
assert elapsed < .050, elapsed
assert not {'torch', 'numpy', 'sympy', 'z3'}.intersection(sys.modules)
assert 'proofline.kernel_forge' not in sys.modules
sys.modules['numpy'] = None
assert pl.format_host_device_report(pl.compare_host_device_stacks(1, 'v100'))
"""
    subprocess.run([sys.executable, "-E", "-s", "-X", "utf8", "-B", "-c", code], check=True)
    response = mcp_server.handle_mcp_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert "proofline_solve" in {tool["name"] for tool in response["result"]["tools"]}


def test_muse_glimmer_unquantized_embed_and_lm_head_vram(tmp_path, capsys):
    # Real Muse-Glimmer-1.5-30B-NVFP4 shape (52L, H=6656, I=19968, 32Q/2KV, hd=128, V=202048, untied)
    # with linear-only HF quantization_config leaving embed_tokens and lm_head in fp16/bf16.
    cfg_dict = {
        "_name_or_path": "Muse-Glimmer-1.5-30B-NVFP4",
        "num_hidden_layers": 52,
        "hidden_size": 6656,
        "intermediate_size": 19968,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 202048,
        "tie_word_embeddings": False,
        "sliding_window": 2048,
        "layer_types": ["sliding_attention"] * 39 + ["full_attention"] * 13,
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "ignore": ["lm_head"],
        },
    }
    cfg = load_hf_config(cfg_dict)
    assert cfg.unquantized_lm_head is True
    assert cfg.unquantized_embeddings is True
    assert cfg.base_dtype == "bf16"

    gen = analyze_llm_generation(cfg, GPUS["v100_measured"], quant="nvfp4", gen_len=1)
    assert gen["lm_head_dtype"] == "fp16"
    assert gen["embed_dtype"] == "fp16"
    # Auto-detected unquantized embed + lm_head moves weights from ~13.9 GiB to ~17.5 GiB (vs 18.14 GiB live TP2 pack).
    weights_gib = gen["vram_weights_GB"] * 1e9 / (1024**3)
    assert 17.0 < weights_gib < 18.5

    # Explicit CLI overrides: --lm-head-dtype, --embed-dtype, --kv-dtype
    bare = {k: v for k, v in cfg_dict.items() if k != "quantization_config"}
    path = tmp_path / "muse_bare.json"
    path.write_text(json.dumps(bare), encoding="utf8")

    subcommands._cmd_fit([
        str(path), "--gpu", "2xv100_measured", "--quant", "nvfp4",
        "--prompt-len", "4096", "--gen-len", "512", "--json",
    ])
    packed_out = json.loads(capsys.readouterr().out)

    subcommands._cmd_fit([
        str(path), "--gpu", "2xv100_measured", "--quant", "nvfp4",
        "--lm-head-dtype", "fp16", "--embed-dtype", "fp16", "--kv-dtype", "int8",
        "--prompt-len", "4096", "--gen-len", "512", "--json",
    ])
    mixed_out = json.loads(capsys.readouterr().out)

    expected_delta_gib = 2 * cfg.vocab_size * cfg.d_model * (2.0 - 0.5625) / (1024**3)
    assert mixed_out["vram_weights_GiB"] - packed_out["vram_weights_GiB"] == pytest.approx(
        expected_delta_gib, abs=0.01
    )
    assert mixed_out["quant_label"] == "NVFP4/KV-INT8"
    assert mixed_out["kv_per_seq_MiB"] == pytest.approx(packed_out["kv_per_seq_MiB"] / 2.0, rel=1e-3)


def test_meter_optional_software_dequant():
    # Single large linear projection (4096 x 4096) cleanly separates memory-bound decode from compute-bound prefill.
    layer = torch.nn.Linear(4096, 4096, bias=False)
    v100 = GPUS["v100_measured"]
    b200 = GPUS["b200"]

    # Compute-bound prefill (s=1024) on SM70 (supports_fp4=False):
    prefill_default = analyze(layer, (1024, 4096), v100, dtype="nvfp4")
    prefill_dequant = analyze(layer, (1024, 4096), v100, dtype="nvfp4", include_dequant=True)
    assert prefill_default["dequant_mode"] == "software"
    assert prefill_default["dequant_overhead_us"] > 0.0
    assert prefill_default["T_stage_fwd_with_dequant_us"] > prefill_default["T_stage_fwd_us"]
    # Default include_dequant=False keeps sound roofline floor untouched; include_dequant=True applies it without inflating T_abs_floor.
    assert prefill_dequant["T_stage_fwd_us"] == pytest.approx(prefill_default["T_stage_fwd_with_dequant_us"])
    assert prefill_dequant["T_fused_us"] == pytest.approx(prefill_default["T_stage_fwd_with_dequant_us"])
    assert prefill_dequant["T_abs_floor_fwd_us"] == pytest.approx(prefill_default["T_abs_floor_fwd_us"])
    assert prefill_dequant["T_eager_us"] > prefill_default["T_eager_us"]

    # Memory-bound decode (s=1) on SM70: software unpack stays hidden behind HBM read time.
    decode_default = analyze(layer, (1, 4096), v100, dtype="nvfp4")
    decode_dequant = analyze(layer, (1, 4096), v100, dtype="nvfp4", include_dequant=True)
    assert decode_default["binding"] == "memory"
    assert decode_default["dequant_mode"] == "software"
    assert decode_dequant["T_stage_fwd_us"] == pytest.approx(decode_default["T_stage_fwd_us"])

    # Native FP4 hardware (B200) pays zero software dequant overhead.
    b200_report = analyze(layer, (1024, 4096), b200, dtype="nvfp4", include_dequant=True)
    assert b200_report["dequant_mode"] == "native"
    assert b200_report["dequant_overhead_us"] == 0.0
    assert b200_report["T_stage_fwd_with_dequant_us"] == pytest.approx(b200_report["T_stage_fwd_us"])


def test_pcie3_nccl_vs_direct_p2p_preset():
    from proofline.distributed import analyze_collective

    p2p = INTERCONNECT_PRESETS["pcie3_p2p"]
    nccl = INTERCONNECT_PRESETS["pcie3_nccl"]
    assert nccl.topology == "pcie_p2p"
    assert nccl.bw_uni_gbs < p2p.bw_uni_gbs
    assert nccl.alpha_fabric_us > p2p.alpha_fabric_us

    # Live 2xV100 PCIe/PHB NCCL all_reduce measurements: 13KB=160.8us, 13.63MB=2167us, 27.26MB=4272us.
    t_13kb = analyze_collective("all_reduce", 13312, 2, nccl)["T_collective_us"]
    t_13mb = analyze_collective("all_reduce", 13_631_488, 2, nccl)["T_collective_us"]
    t_27mb = analyze_collective("all_reduce", 27_262_976, 2, nccl)["T_collective_us"]
    assert t_13kb == pytest.approx(160.8, rel=0.03)
    assert t_13mb == pytest.approx(2167.0, rel=0.03)
    assert t_27mb == pytest.approx(4272.0, rel=0.03)
    assert analyze_collective("all_reduce", 13312, 2, p2p)["T_collective_us"] < 25.0


def test_measure_machine_signature_aliases():
    from proofline.hardware.measure_machine import measure, measure_bandwidth_hierarchy

    hier = measure_bandwidth_hierarchy(
        device="cpu", sizes_kib=(16, 64), include_cold=False, iters=2, reps=1
    )
    assert len(hier["sizes_bytes"]) == 2
    assert hier["B_inf_bps"] > 0.0

    prof = measure(device="cpu", n=64, dtype="fp16")
    assert prof["vendor"] == "cpu"
    assert prof["F"] > 0.0 and prof["BW"] > 0.0

    with pytest.raises(ValueError, match="Conflicting dev"):
        measure_bandwidth_hierarchy(dev="cpu", device="cuda")
    with pytest.raises(ValueError, match="Conflicting dev"):
        measure(dev="cpu", device="cuda")
