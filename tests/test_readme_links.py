"""Documentation shape and link-resolution checks (pinned per Art of README)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _check_links(doc: Path) -> None:
    text = doc.read_text(encoding="utf-8")
    for raw in LINK_RE.findall(text):
        target = raw.split("#", 1)[0].strip()
        if not target or target.startswith(("http://", "https://", "mailto:")):
            continue
        resolved = (doc.parent / target).resolve()
        assert resolved.exists(), f"{doc.name}: broken relative link -> {raw}"


def test_docs_links_and_translation_parity() -> None:
    en = ROOT / "README.md"
    zh = ROOT / "README.zh-CN.md"
    contrib = ROOT / "CONTRIBUTING.md"
    for p in (en, zh, contrib):
        assert p.is_file(), f"Missing doc: {p}"
        _check_links(p)

    en_txt = en.read_text(encoding="utf-8")
    zh_txt = zh.read_text(encoding="utf-8")

    en_h2 = [ln for ln in en_txt.splitlines() if ln.startswith("## ")]
    zh_h2 = [ln for ln in zh_txt.splitlines() if ln.startswith("## ")]
    assert len(en_h2) == len(zh_h2) >= 5, f"Section parity mismatch: {len(en_h2)} vs {len(zh_h2)}"

    # Cross-links at top
    assert "README.zh-CN.md" in "\n".join(en_txt.splitlines()[:10])
    assert "README.md" in "\n".join(zh_txt.splitlines()[:10])

    # Core funnel elements present
    for txt in (en_txt, zh_txt):
        assert "pip install" in txt
        assert "LICENSE" in txt
        assert "proofline" in txt

    # Ensure zero leaked personal paths or unconditional physical overclaims across repo docs/code/proofs
    banned_overclaims = (
        "no kernel can beat",
        "speed-of-light",
        "speed-limit",
        "不可突破",
        "物理地板",
        "物理极限",
        "物理墙",
        "证明真实 gpu",
    )
    this_file = Path(__file__).resolve()
    for fp in list(ROOT.rglob("*.py")) + list(ROOT.rglob("*.md")) + list(ROOT.rglob("*.lean")):
        content = fp.read_text(encoding="utf-8")
        assert "C:\\Users\\" not in content and "D:\\Myfile" not in content, f"Leaked path in {fp}"
        if fp.resolve() == this_file:
            continue
        low = content.lower()
        for bad in banned_overclaims:
            assert bad not in low, f"Overclaiming phrase {bad!r} found in {fp}"


def test_profile_loader_and_rtx5090_readme_spec(tmp_path: Path) -> None:
    import json
    import subprocess
    import sys

    import torch.nn as nn

    from proofline.calibrate import load_profile, save_profile
    from proofline.devices import GPU_PRESETS
    from proofline.distributed import ParallelStrategy, analyze_distributed_module
    from proofline.microarch import microarch_report
    from proofline.training_and_concurrency import analyze_training_saturation, workload_from_module

    # 1. Checked-in `profiles/*.json` preserve full microarch topology & binary GiB capacity
    m3_path = ROOT / "profiles" / "apple-m3.json"
    assert m3_path.is_file()
    gpu_m3, a0, _ = load_profile(str(m3_path))
    assert gpu_m3.vendor == "apple"
    assert gpu_m3.arch == "apple_m3"
    assert gpu_m3.unified_memory is True
    assert gpu_m3.sm_count == 10
    assert gpu_m3.l2_bytes == 8e6
    assert gpu_m3.smem_per_sm_kb == 32.0
    assert abs(gpu_m3.vram_gb - 16.0) < 1e-6
    assert abs(gpu_m3.peak_flops("fp32") - 2.3210602820752075e12) < 1e6
    assert abs(gpu_m3.sfu_flops() - 80344338275.22643) < 1e3
    assert abs(gpu_m3.tau_graph - 1.764646003721282e-6) < 1e-10
    assert a0 == 0.0

    m4p_path = ROOT / "profiles" / "apple-m4-pro.json"
    assert m4p_path.is_file()
    gpu_m4p, _, _ = load_profile(str(m4p_path))
    assert gpu_m4p.vendor == "apple" and gpu_m4p.arch == "apple_m4"
    assert gpu_m4p.sm_count == 16
    assert gpu_m4p.l2_bytes == 24e6
    assert gpu_m4p.smem_per_sm_kb == 32.0
    assert abs(gpu_m4p.vram_gb - 24.0) < 1e-6

    # Profile JSON and built-in `apple_m4_pro_measured` agree on microarch bounds!
    toy = nn.Sequential(nn.Linear(512, 512, bias=False), nn.GELU(), nn.Linear(512, 512, bias=False))
    rep_prof = microarch_report(toy, (1, 128, 512), gpu=gpu_m4p, dtype="bf16")
    rep_preset = microarch_report(toy, (1, 128, 512), gpu=GPU_PRESETS["apple_m4_pro_measured"], dtype="bf16")
    assert abs(rep_prof["wave_efficiency"] - rep_preset["wave_efficiency"]) < 1e-6
    assert rep_prof["l2_resident"] == rep_preset["l2_resident"]

    # 2. Legacy pre-v1.4.1 JSONs (`vram_detected=true` without `vram_unit`, decimal 1e9 GB) auto-convert to GiB,
    #    and `mps_recommended_max_gb` caps `usable_vram_bytes()`!
    legacy_p = tmp_path / "legacy_m4p.json"
    legacy_p.write_text(
        json.dumps(
            {
                "device_name": "Apple M4 Pro",
                "backend": "mps",
                "vram_detected": True,
                "vram_gb": 25.77,
                "mps_recommended_max_gb": 18.0,
                "F": 5.987e12,
                "F_fp32": 5.262e12,
                "BW": 213.48e9,
                "tau_eager": 6.88e-6,
            }
        ),
        encoding="utf-8",
    )
    gpu_leg, _, _ = load_profile(str(legacy_p))
    assert abs(gpu_leg.vram_gb - 24.0) < 0.05
    assert gpu_leg.usable_vram_gb == 18.0
    assert gpu_leg.sm_count == 16 and gpu_leg.l2_bytes == 24e6
    assert abs(gpu_leg.usable_vram_bytes(reserve_gib=2.0) / float(1024**3) - 16.0) < 1e-6

    # Round-trip save_profile -> load_profile preserves exact GiB
    rt_path = tmp_path / "roundtrip.json"
    save_profile(gpu_leg, 0.0, str(rt_path))
    gpu_rt, _, _ = load_profile(str(rt_path))
    assert abs(gpu_rt.vram_gb - gpu_leg.vram_gb) < 1e-6
    assert gpu_rt.usable_vram_gb == 18.0

    # 3. Discrete 32 GiB RTX 5090 reports exact `30.0 GiB` usable after `2.0 GiB` reserve (not 27.80 GiB!)
    dist_5090 = analyze_distributed_module(
        toy, (4, 128, 512), GPU_PRESETS["rtx5090"], ParallelStrategy(dp=2), vram_reserve_gib=2.0
    )
    assert abs(dist_5090["usable_vram_per_gpu_GiB"] - 30.0) < 1e-6

    # 4. Unified memory (`apple_m4_pro_measured`) charges 0 PCIe H2D copy in training & concurrency
    wl_ap = workload_from_module(toy, (4, 128, 512), gpu_m4p, dtype="bf16", phase="train")
    assert wl_ap.Q_pcie_bytes == 0.0
    sat_ap = analyze_training_saturation(toy, (4, 128, 512), gpu_m4p, dtype="bf16")
    assert sat_ap["step_breakdown_fused_us"]["5_pinned_h2d_us"] == 0.0

    # 5. CLI: `python -m proofline.calibrate --inspect` & `proofline.cli --gpu <profile.json>` work
    cal_proc = subprocess.run(
        [sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.calibrate", "--inspect", str(m4p_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "VRAM=24.00 GiB" in cal_proc.stdout and "cores/SMs=16" in cal_proc.stdout

    cli_proc = subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli",
            "--model", "examples/quickstart_models.py:mlp_block",
            "--input", "1,64,512",
            "--gpu", str(m4p_path),
            "--dtype", "bf16",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Apple M4 Pro (16-core GPU)" in cli_proc.stdout

    assert "apple_m3_measured" in GPU_PRESETS
    assert "apple_m4_pro_measured" in GPU_PRESETS
    assert GPU_PRESETS["m4_max"].F == GPU_PRESETS["m4_max"].F_fp32
    assert GPU_PRESETS["m3_ultra"].F == GPU_PRESETS["m3_ultra"].F_fp32
    assert GPU_PRESETS["rtx5090_measured"].F < GPU_PRESETS["rtx5090"].F
    assert GPU_PRESETS["rtx5090_measured"].BW < GPU_PRESETS["rtx5090"].BW

    for fname in ("README.md", "README.zh-CN.md"):
        txt = (ROOT / fname).read_text(encoding="utf-8")
        for token in ("`rtx5090`", "209.5", "419.0", "1,792", "`apple_m3_measured`", "`apple_m4_pro_measured`"):
            assert token in txt, f"Missing {token} in {fname}"
