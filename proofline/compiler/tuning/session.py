"""Single-writer JSON adapter to native, resumable operator search."""

from __future__ import annotations

import dataclasses
import json
import os
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from proofline import __version__
from proofline._compat import publish_records
from proofline._native import tuning
from proofline._utils import strict_bool as _strict_bool
from proofline._utils import strict_int as _strict_int
from proofline.compiler.forge.policy import TUNING
from proofline.compiler.tuning.features import (
    _attach_physical_features,
    _extract_physical_features,
)
from proofline.compiler.tuning.mutations import Mutation, prepare_mutation
from proofline.compiler.tuning.neighbors import (
    generate_merged_candidates,
    generate_neighbors,
)
from proofline.compiler.tuning.observations import (
    Measurement,
    Pending,
    Snapshot,
    calibration_report,
    frontier_report,
    key_fields,
)
from proofline.compiler.tuning.portfolio import auto_optimize_operator
from proofline.compiler.tuning.search import (
    _resolve_gpu,
    _resolve_gpu_from_state,
    _resolve_spec,
    _safe_stability_dtype,
)
from proofline.config import effective_settings, use_config
from proofline.discovery.alg_discover import check_algebraic_stability
from proofline.hardware.devices import GPU


class OperatorOptSession:
    """JSON-persisted autonomous operator optimization session with online residual calibration & stopping oracle."""

    def __init__(self, state_path: str | Path, state: dict[str, Any]) -> None:
        self.state_path = Path(state_path)
        self.state = state

    @classmethod
    def create(
        cls,
        state_path: str | Path,
        spec: Mapping[str, Any],
        gpu: str | GPU | None = None,
        *,
        dtype: str | None = None,
        target_efficiency: float | None = None,
        max_rounds: int | None = None,
        patience: int | None = None,
        max_rel_error: float | None = None,
        min_sqnr_db: float | None = None,
        input_bound: float | None = None,
        outlier_ratio: float | None = None,
        eval_shapes: Sequence[Mapping[str, Any]] | None = None,
        heldout_shapes: Sequence[Mapping[str, Any]] | None = None,
        max_rel_noise: float = 0.10,
        use_merge: bool = False,
    ) -> OperatorOptSession:
        options: dict[str, Any] = effective_settings("autoopt")
        gpu = options["gpu"] if gpu is None else gpu
        dtype = options["dtype"] if dtype is None else dtype
        target_efficiency = options["target_eff"] if target_efficiency is None else target_efficiency
        max_rounds = options["max_rounds"] if max_rounds is None else max_rounds
        patience = options["patience"] if patience is None else patience
        input_bound = options["input_bound"] if input_bound is None else input_bound
        outlier_ratio = options["outlier_ratio"] if outlier_ratio is None else outlier_ratio
        plan: dict[str, Any] = auto_optimize_operator(
            spec,
            gpu,
            dtype=dtype,
            target_efficiency=target_efficiency,
            max_rel_error=max_rel_error,
            min_sqnr_db=min_sqnr_db,
            input_bound=input_bound,
            outlier_ratio=outlier_ratio,
        )
        dev: GPU = _resolve_gpu(gpu)
        state: dict[str, Any] = {
            "session_id": uuid.uuid4().hex,
            "tuning_policy": dataclasses.asdict(TUNING["default"]),
            "version": __version__,
            "gpu": dev.name,
            "gpu_spec": str(gpu) if isinstance(gpu, str) else dev.name,
            "gpu_dict": dataclasses.asdict(dev),
            "dtype": dtype,
            "spec": plan["spec"],
            "model_floor_us": plan["model_floor_us"],
            "baseline_wall_us": plan["baseline_wall_us"],
            "target_efficiency": float(target_efficiency),
            "max_rounds": _strict_int(max_rounds, "max_rounds", min_val=1, max_val=200),
            "patience": _strict_int(patience, "patience", min_val=1, max_val=50),
            "round": 0,
            "rounds_without_improvement": 0,
            "calibration": {
                "model_type": "uncalibrated",
                "ratios": [],
                "scale_factor": 1.0,
                "factors": {
                    "a_compute": 1.0,
                    "a_memory": 1.0,
                    "a_l2": 1.0,
                    "a_launch": 1.0,
                },
                "loo_mape_pct": None,
                "loo_mape_4factor_pct": None,
                "loo_mape_scalar_pct": None,
            },
            "accuracy_pareto_summary": plan["accuracy_pareto_summary"],
            "candidates": {
                c["candidate_id"]: {**c, "status": "pending"} for c in plan["surviving_candidates"]
            },
            "seen_signatures": [c["config_signature"] for c in plan["surviving_candidates"]],
            "pruned_initial": plan["pruned_candidates"],
            "trials": [],
            "best_candidate_id": None,
            "best_measured_us": None,
            "best_efficiency": 0.0,
            "stop_status": "CONTINUE",
            "max_rel_noise": float(max_rel_noise),
            "use_merge": bool(use_merge),
            "eval_shapes": [dict(s) for s in eval_shapes] if eval_shapes else [],
            "heldout_shapes": [dict(s) for s in heldout_shapes] if heldout_shapes else [],
            "pareto_frontier": {
                "per_instance": {},
                "pareto_ids": [],
                "noisy_ids": [],
                "merge_pairs": [],
            },
            "bench_harness_code": plan["bench_harness_code"],
        }
        sess: OperatorOptSession = cls(state_path, state)
        sess.save()
        return sess

    @classmethod
    def load(cls, state_path: str | Path) -> OperatorOptSession:
        p: Path = Path(state_path)
        if not p.is_file():
            raise ValueError(f"AutoOpt session file not found: {str(p)!r}")
        data: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("candidates"), dict)
            or not isinstance(data.get("spec"), dict)
            or not isinstance(data.get("trials"), list)
        ):
            raise ValueError(f"Invalid AutoOpt session JSON: {str(p)!r}")  # noqa: TRY004 - legacy file format error
        data["spec"] = _resolve_spec(data["spec"], legacy=True)
        return cls(p, data)

    def _commit(self, state: dict[str, Any]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp: Path = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        try:
            tmp.write_text(
                json.dumps(state, indent=2, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
            os.replace(tmp, self.state_path)
        finally:
            tmp.unlink(missing_ok=True)
        self.state.update(state)

    def save(self) -> None:
        self._commit(self.state)

    def _checkpoint(self) -> dict[str, Any]:
        # Pin the search ladders and calibration solver for a legacy session
        # on its first new proposal. Leave older snapshots readable as-is.
        state: dict[str, Any] = dict(self.state)
        if "session_id" not in state:
            state["session_id"] = uuid.uuid4().hex
        if "tuning_policy" not in state:
            state["tuning_policy"] = dataclasses.asdict(TUNING["default"])
        return state

    def propose_next_batch(
        self, batch_size: int | None = None, explore_neighbors: bool = True
    ) -> dict[str, Any]:
        """Preview a ranked batch, including after stopping for legacy callers."""
        return self._propose(batch_size, explore_neighbors, preview=True)

    def next_batch(
        self, batch_size: int | None = None, explore_neighbors: bool = True
    ) -> list[dict[str, Any]]:
        """Request keyed trials, bounded by the remaining budget and stop policy."""
        return self.request_batch(batch_size, explore_neighbors)["proposed_candidates"]

    def request_batch(self, batch_size: int | None = None, explore_neighbors: bool = True) -> dict[str, Any]:
        """Get the full worker envelope, including budget-limited trials and harness."""
        return self._propose(batch_size, explore_neighbors, preview=False)

    def _propose(self, batch_size: int | None, explore_neighbors: bool, *, preview: bool) -> dict[str, Any]:
        if batch_size is None:
            batch_size = effective_settings("autoopt")["batch_size"]
        size: int = _strict_int(batch_size, "batch_size", min_val=1, max_val=16)
        _strict_bool(explore_neighbors, "explore_neighbors")
        state: dict[str, Any] = self._checkpoint()
        added: list[dict[str, Any]] = []
        merged_ids: list[str] = []
        pending: Pending = Pending(state)
        batch: tuning.Batch = pending.rank(size, preview)
        if explore_neighbors and batch.neighbor_slots:
            with use_config({"catalogs": {"tuning": {"default": state["tuning_policy"]}}}):
                slots_left: int = batch.neighbor_slots
                if state.get("use_merge", False):
                    merge_budget: int = (
                        max(1, slots_left // 2) if slots_left > 1 else 1
                    )
                    merged: list[dict[str, Any]] = generate_merged_candidates(
                        state, pending, merge_budget
                    )
                    if merged:
                        state["candidates"] = dict(state["candidates"])
                        state["seen_signatures"] = list(state["seen_signatures"])
                        for candidate in merged:
                            pending.candidates.append(pending.bind(candidate))
                            state["candidates"][candidate["candidate_id"]] = candidate
                            state["seen_signatures"].append(candidate["config_signature"])
                            merged_ids.append(candidate["candidate_id"])
                        added.extend(merged)
                        slots_left -= len(merged)
                if slots_left > 0:
                    nbrs: list[dict[str, Any]] = generate_neighbors(
                        state, pending, slots_left
                    )
                    if nbrs:
                        state["candidates"] = dict(state["candidates"])
                        state["seen_signatures"] = list(state["seen_signatures"])
                        for candidate in nbrs:
                            pending.candidates.append(pending.bind(candidate))
                            state["candidates"][candidate["candidate_id"]] = candidate
                            state["seen_signatures"].append(candidate["config_signature"])
                        added.extend(nbrs)
        if added:
            batch = pending.rank(size, preview)
        if added or "session_id" not in self.state:
            self._commit(state)
        picked: list[dict[str, Any]] = [
            {
                **state["candidates"][trial.key.candidate_id],
                "calibrated_pred_us": trial.predicted_us,
                "trial_key": key_fields(trial.key),
            }
            for trial in batch.trials
        ]
        return {
            "kind": "operator_autoopt_proposal",
            "round": state["round"],
            "stop_status": state["stop_status"],
            "calibration": state["calibration"],
            "proposed_candidates": picked,
            "explored_neighbor_ids": [c["candidate_id"] for c in added],
            "merged_candidate_ids": merged_ids,
            "n_pending_total": batch.pending,
            "bench_harness_code": state["bench_harness_code"],
        }

    def record_trial(
        self,
        candidate_id: str,
        measured_us: float,
        *,
        parity_passed: bool = True,
        max_abs_diff: float | None = None,
        ptx_source: str | None = None,
        ptxas_log: str | None = None,
        sass_dump: str | None = None,
        ncu_csv: str | None = None,
        error_report: Mapping[str, Any] | None = None,
        bench_report: Mapping[str, Any] | None = None,
        instance_us: Mapping[str, float] | None = None,
        ci_half_width_us: float | None = None,
        heldout_us: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        cid: str = str(candidate_id).strip()
        if cid not in self.state["candidates"]:
            raise ValueError(f"Unknown candidate_id {cid!r}; known: {sorted(self.state['candidates'])}")
        if self.state["candidates"][cid].get("status") != "pending":
            raise ValueError(f"Candidate {cid!r} already recorded; propose or mutate a new candidate")
        row: dict[str, Any] = {
            "candidate_id": cid,
            "measured_us": measured_us,
            "parity_passed": parity_passed,
            "max_abs_diff": max_abs_diff,
            "ptx_source": ptx_source,
            "ptxas_log": ptxas_log,
            "sass_dump": sass_dump,
            "ncu_csv": ncu_csv,
            "error_report": error_report,
            "bench_report": bench_report,
            "instance_us": instance_us,
            "ci_half_width_us": ci_half_width_us,
            "heldout_us": heldout_us,
        }
        receipt: dict[str, Any] = self._observe([row], legacy_id=cid)["receipts"][0]
        trial: dict[str, Any] = self.state["trials"][receipt["round"] - 1]
        return {
            "kind": "operator_autoopt_trial_result",
            "trial": trial,
            "promoted": receipt["promoted"],
            "noisy_skip": receipt["noisy_skip"],
            "best_candidate_id": self.state["best_candidate_id"],
            "best_measured_us": self.state["best_measured_us"],
            "best_efficiency": self.state["best_efficiency"],
            "calibration": self.state["calibration"],
            "pareto_frontier": self.state.get("pareto_frontier"),
            "spawned_candidate_id": receipt["spawned_candidate_id"],
            "mutation_changes": trial["applied_changes"],
            "stop_status": self.state["stop_status"],
        }

    def observe(self, observations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Commit a worker batch once. Exact retries receive their saved round numbers."""
        return self._observe(observations)

    def _observe(
        self, observations: Sequence[Mapping[str, Any]], *, legacy_id: str | None = None
    ) -> dict[str, Any]:
        if (
            not isinstance(observations, Sequence)
            or isinstance(observations, (str, bytes))
            or not observations
        ):
            raise ValueError("observations must be a nonempty array")
        state: dict[str, Any] = self._checkpoint()
        with use_config({"catalogs": {"tuning": {"default": state["tuning_policy"]}}}):
            snapshot: Snapshot = Snapshot(state)
            if legacy_id is not None:
                observations = [
                    {
                        **observations[0],
                        "trial_key": key_fields(snapshot.keys[legacy_id]),
                    }
                ]
            heldout_names: frozenset[str] = frozenset(
                str(s["name"]).strip()
                for s in (state.get("heldout_shapes") or [])
                if isinstance(s, Mapping) and isinstance(s.get("name"), str) and s["name"].strip()
            )
            rows: list[Measurement] = [
                Measurement.read(row, heldout_names=heldout_names) for row in observations
            ]
            return self._commit_batch(state, snapshot, rows)

    def _commit_batch(
        self, state: dict[str, Any], snapshot: Snapshot, rows: list[Measurement]
    ) -> dict[str, Any]:
        # Keep host-generated code out of the decision ledger. On retries
        # reuse the accepted evidence instead of regenerating a mutation.
        mutations: dict[str, Mutation] = {}
        batch: list[tuning.Observation] = []
        for row in rows:
            cid: str = row.key.candidate_id
            passed: bool = row.parity_passed
            blocked: bool
            if cid in snapshot.recorded:
                blocked = bool(snapshot.recorded[cid].get("ptx_blocked"))
                passed = snapshot.recorded[cid]["parity_passed"]
            elif cid in snapshot.keys:
                if cid not in mutations:
                    evidence: dict[str, Any] = dict(row.evidence)
                    if not row.parity_passed:
                        evidence.setdefault("bench_report", {"verdict": "PARITY_FAILED"})
                    mutations[cid] = prepare_mutation(
                        state["spec"],
                        state["candidates"][cid].get("config") or {},
                        _resolve_gpu_from_state(state),
                        dtype=state["dtype"],
                        floor_us=state["model_floor_us"],
                        measured_us=row.measured_us,
                        target_efficiency=state["target_efficiency"],
                        **evidence,
                    )
                blocked = mutations[cid].decision.blocked_by_ptx
                passed = passed and not mutations[cid].parity_failed
            else:
                blocked = False  # The session validates candidate and revision together.
            batch.append(
                tuning.Observation(
                    row.key,
                    row.measured_us,
                    passed,
                    blocked,
                    row.identity(),
                    sorted(row.instance_us.items()),
                    row.ci_half_width_us,
                    float(row.max_abs_diff or 0.0),
                )
            )

        decisions: list[tuning.Receipt] = snapshot.session.observe(batch)
        accepted: int = sum(not d.replayed for d in decisions)
        if accepted:
            state["candidates"] = dict(state["candidates"])
            state["trials"] = list(state["trials"])
            state["seen_signatures"] = list(state["seen_signatures"])
            for sample, item, decision in zip(rows, batch, decisions, strict=True):
                if not decision.replayed:
                    self._append_trial(
                        state,
                        sample,
                        item,
                        decision,
                        mutations[sample.key.candidate_id].report,
                    )
            progress: tuning.Progress = snapshot.session.progress
            state.update(
                round=progress.round,
                rounds_without_improvement=progress.stagnant,
                best_candidate_id=progress.winner,
                best_measured_us=progress.best_us,
                best_efficiency=progress.efficiency,
                stop_status=progress.stop.name,
                calibration=calibration_report(snapshot.session.calibration()),
                pareto_frontier=frontier_report(
                    snapshot.session.frontier(), snapshot.session.merge_pairs()
                ),
            )
            self._commit(state)
        return {
            "kind": "operator_autoopt_batch_result",
            "session_id": snapshot.session_id,
            "accepted": accepted,
            "receipts": [
                {
                    "trial_key": key_fields(row.key),
                    "round": decision.round,
                    "promoted": decision.promoted,
                    "noisy_skip": decision.noisy_skip,
                    "replayed": decision.replayed,
                    "stop_status": decision.stop.name,
                    "spawned_candidate_id": state["trials"][decision.round - 1].get("spawned_candidate_id"),
                }
                for row, decision in zip(rows, decisions, strict=True)
            ],
            "status": self.status(),
        }

    @staticmethod
    def _append_trial(
        state: dict[str, Any],
        row: Measurement,
        item: tuning.Observation,
        decision: tuning.Receipt,
        mut: dict[str, Any],
    ) -> None:
        cid: str = row.key.candidate_id
        cand: dict[str, Any] = state["candidates"][cid].copy()
        cand.update(
            status="measured",
            measured_us=row.measured_us,
            parity_passed=item.parity_passed,
            noisy_skip=bool(decision.noisy_skip),
        )
        if row.instance_us:
            cand["instance_us"] = dict(row.instance_us)
        if row.heldout_us:
            cand["heldout_us"] = dict(row.heldout_us)
        state["candidates"][cid] = cand
        cand_feats: tuple[float, float, float, float] | None = _extract_physical_features(cand)
        is_noisy: bool = bool(decision.noisy_skip)
        trial_entry: dict[str, Any] = {
            "round": decision.round,
            "candidate_id": cid,
            "trial_key": key_fields(row.key),
            "evidence_id": item.evidence_id,
            "predicted_wall_us": float(cand["predicted_wall_us"]),
            "measured_us": row.measured_us,
            "parity_passed": item.parity_passed,
            "ptx_blocked": item.ptx_blocked,
            "noisy_skip": is_noisy,
            "max_abs_diff": row.max_abs_diff,
            "promoted": decision.promoted,
            "mutation_verdict": "NOISY_SKIP" if is_noisy else mut["verdict"],
            "applied_changes": [] if is_noisy else mut["applied_changes"],
        }
        if row.instance_us:
            trial_entry["instance_us"] = dict(row.instance_us)
        if row.heldout_us:
            trial_entry["heldout_us"] = dict(row.heldout_us)
        if row.ci_half_width_us > 0.0:
            trial_entry["ci_half_width_us"] = row.ci_half_width_us
        if cand_feats is not None:
            _attach_physical_features(trial_entry, *cand_feats)
        state["trials"].append(trial_entry)

        # Spawn concrete next-round mutated candidate if novel, non-noisy, and not stopping
        spawned_id: str | None = None
        if not is_noisy and decision.stop == tuning.Stop.CONTINUE and mut["applied_changes"]:
            sig: str = str(mut["config_signature"])
            if sig not in state["seen_signatures"]:
                state["seen_signatures"].append(sig)
                spawned_id = f"mut_r{decision.round}_{cid}"
                spawned_cand: dict[str, Any] = {
                    "candidate_id": spawned_id,
                    "parent_id": cid,
                    "strategy": f"mutated_from_{cid}",
                    "backend": str(mut["mutated_config"].get("backend", cand.get("backend", "triton"))),
                    "launch_mode": str(
                        mut["mutated_config"].get(
                            "launch_mode", cand.get("launch_mode", "cuda_graph_capture")
                        )
                    ),
                    "predicted_wall_us": float(mut["predicted_wall_us"]),
                    "smem_kb": float(mut.get("smem_kb", cand.get("smem_kb", 16.0))),
                    "regs_per_thread": int(
                        mut.get(
                            "regs_per_thread",
                            mut["mutated_config"].get("max_regs_per_thread", cand.get("regs_per_thread", 64)),
                        )
                    ),
                    "stability": check_algebraic_stability(
                        "direct",
                        _safe_stability_dtype(mut["mutated_config"].get("dtype") or state["dtype"]),
                    ),
                    "ast_valid": True,
                    "config": mut["mutated_config"],
                    "config_signature": sig,
                    "mutation_rationale": mut["applied_changes"],
                    "code": mut["code"] if mut["code"] is not None else cand.get("code"),
                    "status": "pending",
                }
                m_feats: tuple[float, float, float, float] | None = _extract_physical_features(mut)
                if m_feats is not None:
                    _attach_physical_features(spawned_cand, *m_feats)
                elif cand_feats is not None:
                    _attach_physical_features(spawned_cand, *cand_feats)
                state["candidates"][spawned_id] = spawned_cand

        trial_entry["spawned_candidate_id"] = spawned_id

    def status(self) -> dict[str, Any]:
        best_id: str | None = self.state.get("best_candidate_id")
        best_cand: dict[str, Any] | None = self.state["candidates"].get(best_id) if best_id else None
        base_us: float = float(self.state["baseline_wall_us"])
        best_us: float | None = self.state.get("best_measured_us")
        return {
            "kind": "operator_autoopt_status",
            "state_path": str(self.state_path),
            "gpu": self.state["gpu"],
            "dtype": self.state["dtype"],
            "round": int(self.state["round"]),
            "max_rounds": int(self.state["max_rounds"]),
            "stop_status": str(self.state["stop_status"]),
            "model_floor_us": float(self.state["model_floor_us"]),
            "baseline_wall_us": base_us,
            "best_candidate_id": best_id,
            "best_measured_us": best_us,
            "best_speedup_vs_baseline_x": round(base_us / float(best_us), 4)
            if (best_us and float(best_us) > 0)
            else None,
            "best_efficiency": float(self.state["best_efficiency"]),
            "calibration": self.state["calibration"],
            "pareto_frontier": self.state.get("pareto_frontier")
            or {
                "per_instance": {},
                "pareto_ids": [],
                "noisy_ids": [],
                "merge_pairs": [],
            },
            "n_candidates_total": len(self.state["candidates"]),
            "n_candidates_pending": sum(
                1 for c in self.state["candidates"].values() if c.get("status") == "pending"
            ),
            "n_trials": len(self.state["trials"]),
            "accuracy_pareto_summary": self.state.get("accuracy_pareto_summary"),
            "winning_config": best_cand.get("config") if best_cand else None,
            "winning_code_available": bool(best_cand and best_cand.get("code")),
        }

    def export_dispatch_table(
        self, *, min_specialization_gain: float = 0.02
    ) -> dict[str, Any]:
        """Export per-instance Pareto routes, specializing only when gain clears noise & margin."""
        frontier: Mapping[str, Any] = self.state.get("pareto_frontier") or {}
        per_inst: Mapping[str, Any] = frontier.get("per_instance") or {}
        cands: Mapping[str, Any] = self.state.get("candidates") or {}
        trials_by_cid: dict[str, Mapping[str, Any]] = {
            str(t["candidate_id"]): t for t in self.state.get("trials") or []
        }
        global_id: str | None = self.state.get("best_candidate_id")
        global_row: Mapping[str, Any] = cands.get(global_id) or {} if global_id else {}
        global_inst: Mapping[str, Any] = global_row.get("instance_us") or {}

        routes: dict[str, Any] = {}
        for inst, info in sorted(per_inst.items()):
            sp_cid: str = str(info["candidate_id"])
            sp_us: float = float(info["best_us"])
            chosen_cid: str = sp_cid
            chosen_us: float = sp_us
            specialized: bool = True
            gain_pct: float = 0.0
            if global_id and sp_cid != global_id and inst in global_inst:
                gb_us: float = float(global_inst[inst])
                sp_trial: Mapping[str, Any] = trials_by_cid.get(sp_cid) or {}
                sp_gm: float = float(sp_trial.get("measured_us") or 0.0)
                sp_ci_hw: float = float(sp_trial.get("ci_half_width_us") or 0.0)
                rel_ci: float = (sp_ci_hw / sp_gm) if (sp_gm > 0.0 and sp_ci_hw > 0.0) else 0.0
                gain_frac: float = (gb_us - sp_us) / max(gb_us, 1e-9)
                clears_margin: bool = gain_frac >= max(0.0, float(min_specialization_gain))
                clears_ci: bool = (rel_ci <= 0.0) or (sp_us * (1.0 + rel_ci) < gb_us)
                if clears_margin and clears_ci:
                    gain_pct = round(gain_frac * 100.0, 2)
                else:
                    chosen_cid = global_id
                    chosen_us = gb_us
                    specialized = False
            elif global_id and sp_cid == global_id:
                specialized = False
            row: Mapping[str, Any] = cands.get(chosen_cid) or {}
            routes[inst] = {
                "candidate_id": chosen_cid,
                "best_us": chosen_us,
                "specialized": specialized,
                "gain_vs_global_pct": gain_pct,
                "backend": row.get("backend"),
                "launch_mode": row.get("launch_mode"),
                "config": row.get("config"),
            }
        if not routes and global_id:
            routes["default"] = {
                "candidate_id": global_id,
                "best_us": float(self.state["best_measured_us"]),
                "specialized": False,
                "gain_vs_global_pct": 0.0,
                "backend": global_row.get("backend"),
                "launch_mode": global_row.get("launch_mode"),
                "config": global_row.get("config"),
            }
        fallback_route: dict[str, Any] | None = (
            {
                "candidate_id": global_id,
                "best_us": float(self.state["best_measured_us"]),
                "backend": global_row.get("backend"),
                "launch_mode": global_row.get("launch_mode"),
                "config": global_row.get("config"),
            }
            if global_id and self.state.get("best_measured_us") is not None
            else None
        )
        return {
            "kind": "operator_autoopt_dispatch_table",
            "gpu": self.state["gpu"],
            "dtype": self.state["dtype"],
            "min_specialization_gain": float(min_specialization_gain),
            "routes": routes,
            "fallback": fallback_route,
            "heldout_shapes": list(self.state.get("heldout_shapes") or []),
        }

    def export_winner(self, out_path: str | Path) -> dict[str, Any]:
        best_id: str | None = self.state.get("best_candidate_id")
        if not best_id:
            raise ValueError("No parity-verified winning candidate has been promoted yet")
        best_cand: dict[str, Any] = self.state["candidates"][best_id]
        code: str | None = best_cand.get("code")
        if not code:
            raise ValueError(f"Winning candidate {best_id!r} has no generated kernel source code")
        p: Path = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(code), encoding="utf-8")
        return {
            "exported": True,
            "candidate_id": best_id,
            "path": str(p),
            "measured_us": best_cand.get("measured_us"),
        }


publish_records("proofline.op_autoopt", OperatorOptSession)
