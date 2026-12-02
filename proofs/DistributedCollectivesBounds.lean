import Std

namespace Proofline.DistributedCollectives

/-- A multicast all-reduce sends and receives one message on the full-duplex link. -/
theorem multicast_saves_link_bytes_over_ring (r c : Nat) (hr : 2 ≤ r) :
    r * c ≤ 2 * (r - 1) * c ∧ (3 ≤ r → 0 < c → r * c < 2 * (r - 1) * c) := by
  constructor
  · exact Nat.mul_le_mul_right c (by omega)
  · intro hr3 hc
    exact Nat.mul_lt_mul_of_pos_right (by omega) hc

/-- Each sequential collective contributes its own barrier delay. -/
theorem barrier_free_saves_linear_layer_latency (layers alphaFabric alphaBarrier : Nat) :
    layers * alphaFabric + layers * alphaBarrier = layers * (alphaFabric + alphaBarrier) := by
  exact (Nat.mul_add layers alphaFabric alphaBarrier).symm

def sumTicks : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | t + 1, f => sumTicks t f + f t

private theorem sumTicks_le_capacity (ticks capacity : Nat) (f : Nat → Nat)
    (h : ∀ t < ticks, f t ≤ capacity) : sumTicks ticks f ≤ capacity * ticks := by
  induction ticks with
  | zero => simp [sumTicks]
  | succ t ih =>
    simp only [sumTicks, Nat.mul_succ]
    exact Nat.add_le_add (ih (fun k hk => h k (Nat.lt_succ_of_lt hk))) (h t (Nat.lt_succ_self t))

/-- The first interval can carry both compute and communication. The second carries exposed communication. -/
structure OverlapTrace (fAvail bIc : Nat) where
  overlappedTicks : Nat
  exposedTicks : Nat
  compute : Nat → Nat
  link : Nat → Nat
  computeCapacity : ∀ t < overlappedTicks, compute t ≤ fAvail
  linkCapacity : ∀ t < overlappedTicks + exposedTicks, link t ≤ bIc

def OverlapTrace.totalTicks (trace : OverlapTrace fAvail bIc) : Nat :=
  trace.overlappedTicks + trace.exposedTicks

theorem compute_comm_overlap_step_bound (fAvail bIc : Nat) (trace : OverlapTrace fAvail bIc)
    (work qOverlap qExposed : Nat)
    (hw : work ≤ sumTicks trace.overlappedTicks trace.compute)
    (ho : qOverlap ≤ sumTicks trace.overlappedTicks trace.link)
    (he : qExposed ≤ sumTicks trace.exposedTicks (fun t => trace.link (trace.overlappedTicks + t))) :
    work ≤ fAvail * trace.overlappedTicks ∧
      qOverlap ≤ bIc * trace.overlappedTicks ∧ qExposed ≤ bIc * trace.exposedTicks := by
  refine ⟨Nat.le_trans hw (sumTicks_le_capacity _ _ _ trace.computeCapacity), ?_, ?_⟩
  · exact Nat.le_trans ho (sumTicks_le_capacity _ _ _ (fun t ht => trace.linkCapacity t (by omega)))
  · exact Nat.le_trans he
      (sumTicks_le_capacity _ _ _ (fun t ht => trace.linkCapacity (trace.overlappedTicks + t) (by omega)))

theorem sm_stealing_compute_bound (smTot smComm fPerSm overlapTicks work : Nat)
    (_hComm : smComm < smTot) (activeSm compute : Nat → Nat)
    (hSm : ∀ t < overlapTicks, activeSm t + smComm ≤ smTot)
    (hRate : ∀ t < overlapTicks, compute t ≤ activeSm t * fPerSm)
    (hWork : work ≤ sumTicks overlapTicks compute) :
    work ≤ (smTot - smComm) * fPerSm * overlapTicks := by
  apply Nat.le_trans hWork
  apply sumTicks_le_capacity
  intro t ht
  have active := hSm t ht
  exact Nat.le_trans (hRate t ht) (Nat.mul_le_mul_right fPerSm (by omega))

private theorem sumTicks_ge_duration (ticks duration : Nat) (f : Nat → Nat)
    (h : ∀ t < ticks, duration ≤ f t) : duration * ticks ≤ sumTicks ticks f := by
  induction ticks with
  | zero => simp [sumTicks]
  | succ t ih =>
    simp only [sumTicks, Nat.mul_succ]
    exact Nat.add_le_add (ih (fun k hk => h k (Nat.lt_succ_of_lt hk))) (h t (Nat.lt_succ_self t))

/-- The critical path contains sequential warmup slots and one slot per microbatch. -/
theorem pipeline_1f1b_makespan_bound (pp mMicro tStage tPp : Nat)
    (hpp : 1 ≤ pp) (_hm : 1 ≤ mMicro) (warmup steady : Nat → Nat)
    (hw : ∀ slot < pp - 1, tStage ≤ warmup slot)
    (hs : ∀ slot < mMicro, tStage ≤ steady slot)
    (hPath : sumTicks (pp - 1) warmup + sumTicks mMicro steady ≤ tPp) :
    (mMicro + pp - 1) * tStage ≤ tPp := by
  have slots : mMicro + pp - 1 = (pp - 1) + mMicro := by omega
  rw [slots, Nat.add_mul, Nat.mul_comm (pp - 1), Nat.mul_comm mMicro]
  exact Nat.le_trans (Nat.add_le_add (sumTicks_ge_duration _ _ _ hw) (sumTicks_ge_duration _ _ _ hs)) hPath

#print axioms multicast_saves_link_bytes_over_ring
#print axioms barrier_free_saves_linear_layer_latency
#print axioms compute_comm_overlap_step_bound
#print axioms sm_stealing_compute_bound
#print axioms pipeline_1f1b_makespan_bound

end Proofline.DistributedCollectives

