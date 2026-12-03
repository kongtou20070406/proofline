"""Comprehensive tests for Proofline v1.6 sharpness, ecosystem frontends, SLO economics, HTML/diff gate, and MCP server."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]


def _pb_varint(val: int) -> bytes:
    out = bytearray()
    v = int(val)
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_len(field_no: int, payload: bytes) -> bytes:
    return _pb_varint((field_no << 3) | 2) + _pb_varint(len(payload)) + payload


def _pb_int(field_no: int, val: int) -> bytes:
    return _pb_varint((field_no << 3) | 0) + _pb_varint(val)


def _build_synthetic_onnx(path: Path) -> Path:
    """Build a minimal valid ONNX binary protobuf (Gemm -> Relu -> Gemm) using pure stdlib."""
    def _value_info(name: str, dims: tuple[int, ...], elem_type: int = 10) -> bytes:
        shape_bytes = b"".join(_pb_len(1, _pb_int(1, d)) for d in dims)
        tensor_type = _pb_int(1, elem_type) + _pb_len(2, shape_bytes)
        type_proto = _pb_len(1, tensor_type)
        return _pb_len(1, name.encode()) + _pb_len(2, type_proto)

    def _initializer(name: str, dims: tuple[int, ...], elem_type: int = 10) -> bytes:
        dim_bytes = b"".join(_pb_int(1, d) for d in dims)
        return dim_bytes + _pb_int(2, elem_type) + _pb_len(8, name.encode())

    def _node(op_type: str, inputs: list[str], outputs: list[str], name: str, trans_b: int = 0) -> bytes:
        b = b""
        for i in inputs:
            b += _pb_len(1, i.encode())
        for o in outputs:
            b += _pb_len(2, o.encode())
        b += _pb_len(3, name.encode()) + _pb_len(4, op_type.encode())
        if trans_b:
            attr = _pb_len(1, b"transB") + _pb_int(3, trans_b) + _pb_int(20, 2)
            b += _pb_len(5, attr)
        return b

    g = b""
    g += _pb_len(1, _node("Gemm", ["x", "w1"], ["h1"], "fc1", trans_b=1))
    g += _pb_len(1, _node("Relu", ["h1"], ["h2"], "relu1"))
    g += _pb_len(1, _node("Reshape", ["h2"], ["h2_v"], "view1"))
    g += _pb_len(1, _node("Gemm", ["h2_v", "w2"], ["y"], "fc2", trans_b=1))
    g += _pb_len(2, b"ToyMLP_ONNX")
    g += _pb_len(5, _initializer("w1", (2048, 512)))
    g += _pb_len(5, _initializer("w2", (512, 2048)))
    g += _pb_len(11, _value_info("x", (128, 512)))
    g += _pb_len(12, _value_info("y", (128, 512)))
    model = _pb_int(1, 9) + _pb_len(2, b"proofline-test") + _pb_len(7, g)
    path.write_bytes(model)
    return path


def _sample_bad_triton_kernel(x_ptr, y_ptr, out_ptr, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K):
    # Static AST fixture mimicking a Triton kernel with multiple lintable patterns
    a = tl.load(x_ptr + M)
    b = tl.load(y_ptr + N)
    acc = tl.dot(a, b)
    acc = tl.exp(acc)
    tl.atomic_add(out_ptr + M, acc)


def test_version_and_hardware_catalog() -> None:
    import proofline
    from proofline.devices import GPU_PRESETS, parse_device_spec

    assert tuple(int(x) for x in proofline.__version__.split(".")[:2]) >= (1, 6)
    for key in (
        "h200",
        "gb200",
        "b300",
        "l40s",
        "a10g",
        "rtx_pro_6000",
        "rtx5080",
        "rtx4090d",
        "mi355x",
        "ascend_910b",
        "ascend_910c",
        "apple_m4",
        "m4_ultra",
        "cpu_epyc_9654",
        "cpu_xeon_8592",
    ):
        assert key in GPU_PRESETS, f"Missing preset {key}"
        assert GPU_PRESETS[key].hourly_usd > 0.0

    g, n = parse_device_spec("4xh200")
    assert n == 4 and g.name == "H200" and g.vram_gb == 141.0
    g2, n2 = parse_device_spec("2x apple-m4-pro.json")
    assert n2 == 2 and g2.vendor == "apple" and g2.sm_count == 16


def test_mla_sliding_window_hf_config_and_safetensors(tmp_path: Path) -> None:
    from proofline.llm_moe import (
        LLMConfig,
        analyze_llm_generation,
        deepseek_v3_config,
        inspect_safetensors_header,
        load_hf_config,
    )

    # 1. DeepSeek-V3 MLA KV cache must be ~57x smaller than naive 128-head MHA
    ds = deepseek_v3_config()
    r_ds = analyze_llm_generation(ds, prompt_len=4096, gen_len=128, quant="w4a16")
    assert r_ds["attention_mechanism"] == "MLA"
    assert r_ds["n_moe_layers"] == 58
    # 61 layers * (512 + 64) * 4224 * 2 B = 0.2968 GB
    assert 0.25 < r_ds["vram_kv_cache_GB"] < 0.35

    # 2. Sliding-window attention caps KV growth on long contexts
    gemma_sw = LLMConfig(
        name="Gemma3-SW", n_layers=24, d_model=4096, n_q_heads=32, n_kv_heads=8, d_ff=16384,
        sliding_window=1024, sliding_window_pattern=6,
    )
    gemma_full = LLMConfig(
        name="Gemma3-Full", n_layers=24, d_model=4096, n_q_heads=32, n_kv_heads=8, d_ff=16384,
    )
    r_sw = analyze_llm_generation(gemma_sw, prompt_len=16384, gen_len=128, quant="bf16")
    r_full = analyze_llm_generation(gemma_full, prompt_len=16384, gen_len=128, quant="bf16")
    assert r_sw["n_sliding_attn_layers"] == 20 and r_sw["n_global_attn_layers"] == 4
    assert r_sw["vram_kv_cache_GB"] < r_full["vram_kv_cache_GB"] * 0.35

    # 3. Local HF config.json directory (VLM + MoE + MLA)
    vlm_dir = tmp_path / "toy-vlm"
    vlm_dir.mkdir()
    (vlm_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_vl",
                "vision_config": {"hidden_size": 1152, "depth": 24, "image_size": 392, "patch_size": 14, "spatial_merge_size": 2},
                "text_config": {
                    "hidden_size": 3072,
                    "num_hidden_layers": 32,
                    "num_attention_heads": 24,
                    "num_key_value_heads": 4,
                    "intermediate_size": 8192,
                    "vocab_size": 151936,
                    "n_routed_experts": 64,
                    "num_experts_per_tok": 4,
                    "moe_intermediate_size": 1024,
                },
            }
        ),
        encoding="utf-8",
    )
    vlm_cfg = load_hf_config(vlm_dir)
    assert vlm_cfg.is_moe and vlm_cfg.vision_tokens_per_image == 196 and vlm_cfg.vision_params > 0
    r_text = analyze_llm_generation(vlm_cfg, prompt_len=512, gen_len=32, num_images=0)
    r_img = analyze_llm_generation(vlm_cfg, prompt_len=512, gen_len=32, num_images=2)
    assert r_img["prompt_len"] == 512 + 2 * 196
    assert r_img["W_prefill_GFLOP"] > r_text["W_prefill_GFLOP"]

    # 4. Zero-load safetensors binary header & index.json
    st_path = tmp_path / "model.safetensors"
    hdr_bytes = json.dumps(
        {
            "__metadata__": {"format": "pt"},
            "layers.0.weight": {"dtype": "BF16", "shape": [4096, 4096], "data_offsets": [0, 33554432]},
        }
    ).encode("utf-8")
    st_path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes)
    st_info = inspect_safetensors_header(st_path)
    assert st_info["n_tensors"] == 1 and st_info["total_params"] == 4096 * 4096
    assert st_info["total_weight_bytes"] == 33554432

    idx_path = tmp_path / "model.safetensors.index.json"
    idx_path.write_text(
        json.dumps({"metadata": {"total_size": 1024**3}, "weight_map": {"a": "s1.safetensors", "b": "s2.safetensors"}}),
        encoding="utf-8",
    )
    idx_info = inspect_safetensors_header(idx_path)
    assert idx_info["n_shards"] == 2 and abs(idx_info["total_weight_GiB"] - 1.0) < 1e-6


def test_serving_slo_pd_economics_and_launch_emitters() -> None:
    from proofline.ecosystem import emit_launch_configs
    from proofline.llm_moe import (
        LLMConfig,
        analyze_serving_slo,
        compare_serving_economics,
        deepseek_v3_config,
    )

    ds = deepseek_v3_config()
    econ = compare_serving_economics(ds, ["8xh200", "8xb200", "8xmi355x"], quant="fp8", ttft_slo_ms=1000, tpot_slo_ms=50)
    by_dev = {r["device"]: r for r in econ}
    assert by_dev["B200"]["meets_slo"] and by_dev["H200"]["meets_slo"]
    assert by_dev["B200"]["best_output_tok_per_s"] > by_dev["H200"]["best_output_tok_per_s"]

    # Prefix cache hit cuts prefill TTFT cleanly
    llama70 = LLMConfig(name="Llama-3-70B", n_layers=80, d_model=8192, n_q_heads=64, n_kv_heads=8, d_ff=28672)
    s0 = analyze_serving_slo(llama70, "8xh100", prompt_len=8192, gen_len=256, quant="fp8", prefix_cache_hit_rate=0.0)
    s90 = analyze_serving_slo(llama70, "8xh100", prompt_len=8192, gen_len=256, quant="fp8", prefix_cache_hit_rate=0.90)
    assert s90["colocated_best"]["TTFT_ms"] < s0["colocated_best"]["TTFT_ms"] * 0.4
    assert s0["pd_disaggregated_best"] is not None

    # Launch command emitter (cluster & local MoE offload)
    lc_cluster = emit_launch_configs(ds, "8xh200", quant="fp8", model_ref="deepseek-ai/DeepSeek-V3")
    assert "vllm serve deepseek-ai/DeepSeek-V3" in lc_cluster["vllm"]
    assert "--enable-expert-parallel" in lc_cluster["vllm"]
    assert "sglang.launch_server" in lc_cluster["sglang"]
    assert "torchrun --nproc_per_node=8" in lc_cluster["torchrun"]

    from proofline.llm_moe import qwen3_5_122b_a10b_config

    lc_local = emit_launch_configs(qwen3_5_122b_a10b_config(), "rtx5090_measured", quant="w4a16")
    assert "-ot" in lc_local["llama_cpp"]


def test_lora_grpo_and_diffusion_analyzers() -> None:
    from proofline.llm_moe import LLMConfig
    from proofline.training_and_concurrency import (
        analyze_diffusion_generation,
        analyze_grpo_step,
        analyze_lora_training,
    )

    llama8 = LLMConfig(name="Llama-3-8B", n_layers=32, d_model=4096, n_q_heads=32, n_kv_heads=8, d_ff=14336)
    qlora = analyze_lora_training(llama8, "rtx5090_measured", base_quant="nf4", rank=16, batch_size=2, seq_len=2048)
    assert qlora["mode"] == "QLoRA"
    assert qlora["fits_vram"] is True
    assert qlora["vram_savings_vs_full_ft_x"] > 5.0

    toy = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256))
    lora_mod = analyze_lora_training(toy, "rtx5090_measured", example_input=(2, 64, 256), base_quant="bf16", rank=8)
    assert lora_mod["mode"] == "LoRA" and lora_mod["trainable_params_M"] > 0

    grpo = analyze_grpo_step(llama8, "4xh100", prompt_len=512, gen_len=512, group_size=8, prompts_per_batch=4)
    assert grpo["fits_vram"] is True
    assert grpo["T_step_total_ms"] > 0 and grpo["rollout_share_pct"] > 0

    dif = analyze_diffusion_generation(toy, (1, 64, 256), "rtx5090_measured", num_steps=28, cfg_scale=2.0)
    assert dif["cfg_multiplier"] == 2 and dif["T_e2e_stage_ms"] > dif["T_per_step_stage_ms"] * 20


def test_onnx_inductor_triton_linter_and_scorecard(tmp_path: Path) -> None:
    from proofline.ecosystem import (
        analyze_inductor_gap,
        analyze_onnx_file,
        format_profile_submission,
        get_validation_scorecard,
        lint_triton_kernel,
    )

    # 1. Pure-stdlib ONNX protobuf frontend
    onnx_path = _build_synthetic_onnx(tmp_path / "toy_mlp.onnx")
    rep_onnx = analyze_onnx_file(onnx_path, "rtx5090_measured", dtype="bf16")
    assert rep_onnx["n_compute_nodes"] == 3 and rep_onnx["n_view_nodes"] == 1
    assert rep_onnx["total_params"] == 2 * 2048 * 512
    # Two Gemms: 2 * (2 * 128 * 512 * 2048) = 536.87 MFLOP
    assert abs(rep_onnx["W_GFLOP"] - 0.537) < 0.01
    assert rep_onnx["T_microarch_us"] >= rep_onnx["T_abs_floor_us"] > 0

    # 2. TorchInductor fusion-break diff
    ind_code = """
def call(args):
    buf0 = empty_strided_cuda((1, 256, 512), (131072, 512, 1), torch.bfloat16)
    buf1 = empty_strided_cuda((1, 256, 512), (131072, 512, 1), torch.bfloat16)
    extern_kernels.mm(x, w, out=buf0)
    triton_poi_fused_gelu_0.run(buf0, buf1)
    triton_red_fused_layer_norm_1.run(buf1, buf0)
    return (buf0,)
"""
    toy = nn.Sequential(nn.Linear(512, 512, bias=False), nn.GELU(), nn.LayerNorm(512))
    gap = analyze_inductor_gap(toy, (1, 256, 512), ind_code, gpu="rtx5090_measured", dtype="bf16")
    assert gap["inductor_kernels"] == 3 and gap["n_fusion_breaks"] == 1
    assert gap["inductor_intermediate_alloc_MB"] > 0.4

    # 3. Triton pre-flight linter catches wave starvation, non-pow2, SMEM overflow, atomics, unmasked loads
    lint = lint_triton_kernel(
        _sample_bad_triton_kernel,
        grid=(10,),
        block_sizes={"BLOCK_M": 256, "BLOCK_N": 256, "BLOCK_K": 96, "num_stages": 4},
        gpu="rtx5090_measured",
        dtype="bf16",
    )
    codes = {w["code"] for w in lint["warnings"]}
    assert {"TRITON-WAVE", "TRITON-SMEM", "TRITON-POW2", "TRITON-ATOMIC", "TRITON-MASK"} <= codes

    # 4. Scorecard & sanitized profile submission
    sc = get_validation_scorecard()
    assert sc["n_benchmarks"] >= 7
    assert 60.0 < sc["mean_datasheet_attainment_pct"] < 100.0
    sub = format_profile_submission(ROOT / "profiles" / "apple-m4-pro.json")
    assert "profiles/apple-m4-pro" in sub["suggested_file"]
    assert "Apple M4 Pro" in sub["github_markdown"]


def test_html_report_diff_gate_and_mcp_server(tmp_path: Path) -> None:
    from proofline.mcp_server import handle_mcp_message
    from proofline.reporting import diff_reports, format_diff_markdown, render_html_report

    # 1. HTML report + PR Markdown diff gate
    rep_a = {"model": "mlp_v1", "device": "RTX5090-measured", "T_stage_fwd_us": 10.0, "W_GFLOP": 1.0, "Q_fused_MB": 8.0, "binding": "memory"}
    rep_b = {"model": "mlp_v2", "device": "RTX5090-measured", "T_stage_fwd_us": 11.2, "W_GFLOP": 1.1, "Q_fused_MB": 9.0, "binding": "memory"}
    d_fail = diff_reports(rep_a, rep_b, max_regression_pct=5.0)
    assert d_fail["gate_passed"] is False and abs(d_fail["primary_regression_pct"] - 12.0) < 0.01
    md = format_diff_markdown(d_fail)
    assert "FAIL" in md and "| Stage Fwd Floor (us) |" in md

    d_pass = diff_reports(rep_b, rep_a, max_regression_pct=5.0)
    assert d_pass["gate_passed"] is True

    html_out = tmp_path / "report.html"
    doc = render_html_report(
        {**rep_a, "prescriptions": [{"code": "FUSE", "title": "Fuse epilogue", "saved_us": 3.4}], "metrics": d_fail["metrics"]},
        out_path=html_out,
    )
    assert html_out.is_file() and "renderRoofline" in doc and "Fuse epilogue" in doc

    # 2. MCP JSON-RPC 2.0 protocol end-to-end
    import proofline

    r_init = handle_mcp_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert r_init["result"]["serverInfo"]["version"] == proofline.__version__
    assert handle_mcp_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    r_list = handle_mcp_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = {t["name"] for t in r_list["result"]["tools"]}
    assert {"proofline_check", "proofline_fit", "proofline_diff", "proofline_advise", "proofline_plan", "proofline_lint_triton"} <= tool_names

    r_call = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "proofline_check",
                "arguments": {"target": "examples/quickstart_models.py:mlp_block", "input_spec": "1,64,512", "gpu": "rtx5090_measured"},
            },
        }
    )
    assert r_call["result"]["isError"] is False
    parsed = json.loads(r_call["result"]["content"][0]["text"])
    assert parsed["T_stage_fwd_us"] > 0

    r_fit = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "proofline_fit", "arguments": {"target": "deepseek-v3", "gpu": "8xh200", "quant": "fp8"}},
        }
    )
    assert r_fit["result"]["isError"] is False
    fit_data = json.loads(r_fit["result"]["content"][0]["text"])
    assert "vllm serve" in fit_data["launch_configs"]["vllm"]


def test_cli_verb_subcommands_end_to_end(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    py = [sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli"]

    # 1. `check` on PyTorch model + HTML output
    html_p = tmp_path / "chk.html"
    p_chk = subprocess.run(
        py + ["check", "examples/quickstart_models.py:mlp_block", "--input", "1,128,512", "--advise", "--html", str(html_p)],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
    )
    assert "[Check]" in p_chk.stdout and html_p.is_file()

    # 2. `check` on synthetic ONNX file
    onnx_p = _build_synthetic_onnx(tmp_path / "cli_mlp.onnx")
    p_onnx = subprocess.run(
        py + ["check", str(onnx_p), "--gpu", "h200", "--json"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
    )
    assert json.loads(p_onnx.stdout)["format"] == "onnx"

    # 3. `fit` on DeepSeek-V3 + economics compare
    p_fit = subprocess.run(
        py + ["fit", "deepseek-v3", "--gpu", "8xh200", "--quant", "fp8", "--compare-gpus", "8xh200,8xb200"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
    )
    assert "vllm serve" in p_fit.stdout and "Serving Economics Ranking" in p_fit.stdout

    # 4. `diff` regression gate must exit 1 when candidate is slower than budget
    p_diff_fail = subprocess.run(
        py
        + [
            "diff",
            "examples/quickstart_models.py:mlp_block",
            "examples/quickstart_models.py:transformer_block",
            "--input",
            "1,128,512",
            "--markdown",
            "--fail-on-regression",
            "5",
        ],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=False,
    )
    assert p_diff_fail.returncode == 1 and "FAIL" in p_diff_fail.stdout

    # 5. `plan --mode lora` and `plan --mode grpo`
    p_lora = subprocess.run(
        py + ["plan", "llama3-8b", "--mode", "lora", "--gpu", "rtx5090_measured"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
    )
    assert "[QLoRA]" in p_lora.stdout

    p_grpo = subprocess.run(
        py + ["plan", "llama3-8b", "--mode", "grpo", "--gpu", "4xh100"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
    )
    assert "[GRPO]" in p_grpo.stdout

    # 6. `calibrate --submit`
    p_cal = subprocess.run(
        py + ["calibrate", "--submit", str(ROOT / "profiles" / "apple-m4-pro.json")],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
    )
    assert "Hardware Calibration Profile" in p_cal.stdout
