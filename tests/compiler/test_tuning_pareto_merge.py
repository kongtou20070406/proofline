"""Regression tests for multi-shape Pareto frontier, 3-way merge, and Curator noise gating."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline import OperatorOptSession
from proofline.compiler.tuning.neighbors import merge_configs


def test_three_way_merge_preserves_disjoint_innovations_and_mutual_exclusion() -> None:
    anc = {
        "backend": "triton",
        "launch_mode": "cuda_graph_capture",
        "BLOCK_M": 128,
        "BLOCK_N": 128,
        "BLOCK_K": 64,
        "num_warps": 4,
        "num_stages": 2,
        "split_k": 1,
        "max_regs_per_thread": 128,
        "persistent": False,
        "swizzle_xor": False,
    }
    # Left specializes for small batch: smaller BLOCK_M, split_k=2, reg cap 64.
    left = {**anc, "BLOCK_M": 64, "split_k": 2, "max_regs_per_thread": 64}
    # Right specializes for large batch: deeper pipeline + swizzle + persistent.
    right = {**anc, "num_stages": 4, "swizzle_xor": True, "persistent": True}

    m_left = merge_configs("gemm", anc, left, right, prefer_left=True)
    assert m_left["BLOCK_M"] == 64
    assert m_left["num_stages"] == 4
    assert m_left["max_regs_per_thread"] == 64
    assert m_left["swizzle_xor"] is True
    assert m_left["split_k"] == 2 and m_left["persistent"] is False

    m_right = merge_configs("gemm", anc, left, right, prefer_left=False)
    assert m_right["BLOCK_M"] == 64
    assert m_right["num_stages"] == 4
    assert m_right["swizzle_xor"] is True
    assert m_right["persistent"] is True and m_right["split_k"] == 1


def test_multishape_pareto_merge_noise_gate_and_heldout_isolation(tmp_path: Path) -> None:
    path: Path = tmp_path / "pareto_session.json"
    sess = OperatorOptSession.create(
        path,
        {"mode": "family", "family": "gemm", "m": 256, "n": 4096, "k": 4096},
        "rtx5090_measured",
        dtype="bf16",
        max_rounds=16,
        patience=6,
        target_efficiency=0.99,
        eval_shapes=[
            {"name": "M1", "m": 1, "n": 4096, "k": 4096},
            {"name": "M1024", "m": 1024, "n": 4096, "k": 4096},
        ],
        heldout_shapes=[{"name": "M256_heldout", "m": 256, "n": 4096, "k": 4096}],
        max_rel_noise=0.10,
        use_merge=True,
    )
    triton_cands = [
        c for c in sess.state["candidates"].values() if c.get("backend") == "triton"
    ]
    assert len(triton_cands) >= 2
    floor: float = float(sess.state["model_floor_us"])

    # Evaluate all initial candidates well above model_floor_us so session keeps running,
    # with distinct Pareto winners on M1 vs M1024.
    all_pending = list(sess.state["candidates"])
    for idx, cid in enumerate(all_pending):
        row = sess.state["candidates"][cid]
        if row.get("backend") != "triton":
            sess.record_trial(
                cid,
                floor * 4.0,
                instance_us={"M1": 30.0, "M1024": 300.0, "M256_heldout": 80.0},
                ci_half_width_us=0.5,
            )
        elif cid == triton_cands[0]["candidate_id"]:
            # Wins small-batch M1
            sess.record_trial(
                cid,
                floor * 2.0,
                instance_us={"M1": 10.0, "M1024": 160.0, "M256_heldout": 42.0},
                ci_half_width_us=0.4,
            )
        elif cid == triton_cands[1]["candidate_id"]:
            # Wins large-batch M1024
            sess.record_trial(
                cid,
                floor * 2.1,
                instance_us={"M1": 16.0, "M1024": 110.0, "M256_heldout": 38.0},
                ci_half_width_us=0.4,
            )
        else:
            # Dominated across both M1 and M1024
            sess.record_trial(
                cid,
                floor * (2.6 + 0.1 * idx),
                instance_us={"M1": 22.0, "M1024": 190.0, "M256_heldout": 55.0},
                ci_half_width_us=0.5,
            )

    st = sess.status()
    assert st["stop_status"] == "CONTINUE"
    pf = st["pareto_frontier"]
    # Held-out shape MUST be quarantined out of Pareto per_instance!
    assert "M256_heldout" not in pf["per_instance"]
    assert set(pf["per_instance"]) == {"M1", "M1024"}
    assert pf["per_instance"]["M1"]["candidate_id"] == triton_cands[0]["candidate_id"]
    assert pf["per_instance"]["M1024"]["candidate_id"] == triton_cands[1]["candidate_id"]
    assert len(pf["merge_pairs"]) >= 1

    # Quarantined heldout_us is preserved strictly for audit on trial entries.
    assert any("M256_heldout" in (t.get("heldout_us") or {}) for t in sess.state["trials"])

    # Export per-shape dispatch table reflects both Pareto specialists plus explicit fallback for unseen shapes.
    dispatch = sess.export_dispatch_table()
    assert dispatch["routes"]["M1"]["candidate_id"] == triton_cands[0]["candidate_id"]
    assert dispatch["routes"]["M1024"]["candidate_id"] == triton_cands[1]["candidate_id"]
    assert dispatch["fallback"]["candidate_id"] == triton_cands[0]["candidate_id"]

    # Next proposal opens neighbor_slots and synthesizes merged + Pareto-seeded neighbors.
    prop = sess.request_batch(batch_size=4, explore_neighbors=True)
    assert len(prop["proposed_candidates"]) > 0
    assert len(prop["explored_neighbor_ids"]) > 0

    # Curator noisy_skip gate: 20% CI half-width blocks promotion and suppresses reactive mutation.
    noisy_cid = prop["proposed_candidates"][0]["candidate_id"]
    stagnant_before = sess.state["rounds_without_improvement"]
    res_noisy = sess.record_trial(
        noisy_cid,
        floor * 1.2,  # looks much faster than incumbent floor*2.0, but 20% CI half-width is too noisy
        instance_us={"M1": 5.0, "M1024": 50.0},
        ci_half_width_us=floor * 0.24,
    )
    assert res_noisy["noisy_skip"] is True
    assert res_noisy["promoted"] is False
    assert res_noisy["spawned_candidate_id"] is None
    assert res_noisy["trial"]["mutation_verdict"] == "NOISY_SKIP"
    assert sess.state["best_candidate_id"] == triton_cands[0]["candidate_id"]
    assert sess.state["rounds_without_improvement"] == stagnant_before
    assert noisy_cid in sess.status()["pareto_frontier"]["noisy_ids"]

    # Reload from disk preserves full Pareto frontier and noisy_ids identically.
    reloaded = OperatorOptSession.load(path)
    assert reloaded.status()["pareto_frontier"] == sess.status()["pareto_frontier"]
    assert json.loads(path.read_text(encoding="utf-8"))["heldout_shapes"][0]["name"] == "M256_heldout"


def test_ci_overlap_with_incumbent_triggers_noisy_skip(tmp_path: Path) -> None:
    path = tmp_path / "overlap.json"
    sess = OperatorOptSession.create(
        path,
        {"mode": "family", "family": "gemm", "m": 128, "n": 1024, "k": 1024},
        "rtx5090_measured",
        max_rounds=6,
        target_efficiency=0.99,
        max_rel_noise=0.10,
    )
    cids = list(sess.state["candidates"])
    r0 = sess.record_trial(cids[0], 100.0, ci_half_width_us=1.0)
    assert r0["promoted"] is True and r0["noisy_skip"] is False
    # 97.0 us looks 3% faster (< 99.5), relative noise is only 4.1% (< 10%),
    # but 97.0 + 4.0 = 101.0 >= 100.0 overlaps the incumbent's 95% CI!
    r1 = sess.record_trial(cids[1], 97.0, ci_half_width_us=4.0)
    assert r1["noisy_skip"] is True
    assert r1["promoted"] is False
    assert sess.state["best_candidate_id"] == cids[0]


def test_end_to_end_three_way_merge_spawns_novel_triton_candidate(tmp_path: Path) -> None:
    """Two Pareto children with disjoint innovations from a shared root synthesize a valid 3-way merged Triton kernel."""
    import ast

    path = tmp_path / "e2e_merge.json"
    sess = OperatorOptSession.create(
        path,
        {"mode": "family", "family": "gemm", "m": 256, "n": 4096, "k": 4096},
        "rtx5090_measured",
        dtype="bf16",
        max_rounds=20,
        patience=10,
        target_efficiency=0.99,
        eval_shapes=[
            {"name": "M1", "m": 1, "n": 4096, "k": 4096},
            {"name": "M1024", "m": 1024, "n": 4096, "k": 4096},
        ],
        use_merge=True,
    )
    floor = float(sess.state["model_floor_us"])
    triton_roots = [
        c for c in sess.state["candidates"].values() if c.get("backend") == "triton"
    ]
    root = triton_roots[0]
    root_id = root["candidate_id"]
    root_cfg = dict(root["config"])

    # Register two explicit children of `root_id` with disjoint knob innovations:
    # child_small shrinks BLOCK_M -> 64 (wins M1); child_large lifts num_stages -> 4 & swizzle_xor -> True (wins M1024).
    left_cfg = {**root_cfg, "BLOCK_M": 64, "max_regs_per_thread": 64, "strategy": "child_small"}
    right_cfg = {**root_cfg, "num_stages": 4, "swizzle_xor": True, "strategy": "child_large"}
    for cid, cfg in (("child_small", left_cfg), ("child_large", right_cfg)):
        sess.state["candidates"][cid] = {
            **root,
            "candidate_id": cid,
            "parent_id": root_id,
            "strategy": cfg["strategy"],
            "config": cfg,
            "config_signature": json.dumps(cfg, sort_keys=True),
            "status": "pending",
        }
        sess.state["seen_signatures"].append(sess.state["candidates"][cid]["config_signature"])
    sess.save()

    # Evaluate every pending candidate so neighbor_slots opens on next_batch().
    for cid in list(sess.state["candidates"]):
        if cid == "child_small":
            sess.record_trial(cid, floor * 2.0, instance_us={"M1": 8.0, "M1024": 150.0})
        elif cid == "child_large":
            sess.record_trial(cid, floor * 2.1, instance_us={"M1": 15.0, "M1024": 95.0})
        elif cid == root_id:
            sess.record_trial(cid, floor * 2.4, instance_us={"M1": 14.0, "M1024": 140.0})
        else:
            sess.record_trial(cid, floor * 3.0, instance_us={"M1": 25.0, "M1024": 220.0})

    pf = sess.status()["pareto_frontier"]
    assert any(
        p["left_id"] == "child_small"
        and p["right_id"] == "child_large"
        and p["ancestor_id"] == root_id
        for p in pf["merge_pairs"]
    )
    prop = sess.request_batch(batch_size=4, explore_neighbors=True)
    assert len(prop["merged_candidate_ids"]) >= 1
    m_id = prop["merged_candidate_ids"][0]
    merged = sess.state["candidates"][m_id]
    assert merged["merge_ancestor"] == root_id
    assert set(merged["merge_parents"]) == {"child_small", "child_large"}
    assert merged["config"]["BLOCK_M"] == 64
    assert merged["config"]["num_stages"] == 4
    assert merged["config"]["swizzle_xor"] is True
    assert merged["code"] is not None
    ast.parse(merged["code"])

