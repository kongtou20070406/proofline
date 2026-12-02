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


def test_profile_loader_and_rtx5090_readme_spec() -> None:
    from proofline.calibrate import load_profile
    from proofline.devices import GPU_PRESETS

    m3_path = ROOT / "profiles" / "apple-m3.json"
    assert m3_path.is_file()
    gpu_m3, a0, _ = load_profile(str(m3_path))
    assert gpu_m3.vendor == "apple"
    assert gpu_m3.arch == "apple_m3"
    assert gpu_m3.unified_memory is True
    assert abs(gpu_m3.vram_gb - 17.18) < 1e-6
    assert abs(gpu_m3.peak_flops("fp32") - 2.3210602820752075e12) < 1e6
    assert abs(gpu_m3.sfu_flops() - 80344338275.22643) < 1e3
    assert abs(gpu_m3.tau_graph - 1.764646003721282e-6) < 1e-10
    assert a0 == 0.0

    assert "apple_m3_measured" in GPU_PRESETS
    assert "apple_m4_pro_measured" in GPU_PRESETS
    assert GPU_PRESETS["m4_max"].F == GPU_PRESETS["m4_max"].F_fp32
    assert GPU_PRESETS["m3_ultra"].F == GPU_PRESETS["m3_ultra"].F_fp32
    assert GPU_PRESETS["rtx5090_measured"].F < GPU_PRESETS["rtx5090"].F
    assert GPU_PRESETS["rtx5090_measured"].BW < GPU_PRESETS["rtx5090"].BW

    m4p_path = ROOT / "profiles" / "apple-m4-pro.json"
    assert m4p_path.is_file()
    gpu_m4p, _, _ = load_profile(str(m4p_path))
    assert gpu_m4p.vendor == "apple" and gpu_m4p.arch == "apple_m4"
    assert abs(gpu_m4p.vram_gb - 25.77) < 1e-6

    for fname in ("README.md", "README.zh-CN.md"):
        txt = (ROOT / fname).read_text(encoding="utf-8")
        for token in ("`rtx5090`", "209.5", "419.0", "1,792", "`apple_m3_measured`", "`apple_m4_pro_measured`"):
            assert token in txt, f"Missing {token} in {fname}"
