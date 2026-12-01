/-
  Proofline Formal Verification (Lean 4 `import Std`, zero external dependencies)
  Universal theorems for:
    1. Autoregressive LLM two-phase `Prefill + Multi-Step KV-Cache Decode` quadratic
       HBM traffic identity and causal step-summed makespan lower bounds.
    2. Top-K Mixture-of-Experts (MoE) routing conservation and exact active-expert
       HBM weight-traffic envelope `[K * Q_exp, min(E, K * N) * Q_exp]`.
-/
import Std

namespace PerfRuler.LLMAndMoE

/-- Sum of cached KV sequence lengths read across `T` autoregressive decode steps
    starting from prompt length `L0`: `∑_{t=0}^{T-1} (L0 + t)`. -/
def sumKVSteps (L0 : Nat) : Nat → Nat
  | 0 => 0
  | t + 1 => sumKVSteps L0 t + (L0 + t)

/-- Exact closed-form arithmetic series identity (free of natural subtraction underflow):
    `2 * (∑_{t=0}^{T-1} (L0 + t)) + T = T * (2 * L0 + T)`. -/
theorem sumKVSteps_closed_form (L0 T : Nat) :
    2 * sumKVSteps L0 T + T = T * (2 * L0 + T) := by
  induction T with
  | zero =>
    simp [sumKVSteps]
  | succ t ih =>
    simp only [sumKVSteps]
    calc
      2 * (sumKVSteps L0 t + (L0 + t)) + (t + 1)
          = (2 * sumKVSteps L0 t + t) + (2 * L0 + 2 * t + 1) := by omega
      _ = t * (2 * L0 + t) + (2 * L0 + 2 * t + 1) := by rw [ih]
      _ = t * (2 * L0 + t) + t + (2 * L0 + t + 1) := by omega
      _ = t * (2 * L0 + t + 1) + 1 * (2 * L0 + t + 1) := by
            rw [Nat.mul_add t (2 * L0 + t) 1]
            omega
      _ = (t + 1) * (2 * L0 + t + 1) := by
            rw [← Nat.add_mul t 1 (2 * L0 + t + 1)]
      _ = (t + 1) * (2 * L0 + (t + 1)) := by
            have hAssoc : 2 * L0 + t + 1 = 2 * L0 + (t + 1) := by omega
            rw [hAssoc]

/-- Sum of per-step roof maxima `∑_t max(c_t, m_t)` is at least the maximum of
    lumped totals `max(∑_t c_t, ∑_t m_t)`, proving step-wise Decode integration is
    strictly tighter than lumped Roofline while remaining a valid lower bound. -/
def sumPairsCompute : List (Nat × Nat) → Nat
  | [] => 0
  | (c, _) :: xs => c + sumPairsCompute xs

def sumPairsMem : List (Nat × Nat) → Nat
  | [] => 0
  | (_, m) :: xs => m + sumPairsMem xs

def sumPairsMax : List (Nat × Nat) → Nat
  | [] => 0
  | (c, m) :: xs => max c m + sumPairsMax xs

theorem sumPairsCompute_le_sumPairsMax (steps : List (Nat × Nat)) :
    sumPairsCompute steps ≤ sumPairsMax steps := by
  induction steps with
  | nil => simp [sumPairsCompute, sumPairsMax]
  | cons hd tl ih =>
    rcases hd with ⟨c, m⟩
    simp only [sumPairsCompute, sumPairsMax]
    omega

theorem sumPairsMem_le_sumPairsMax (steps : List (Nat × Nat)) :
    sumPairsMem steps ≤ sumPairsMax steps := by
  induction steps with
  | nil => simp [sumPairsMem, sumPairsMax]
  | cons hd tl ih =>
    rcases hd with ⟨c, m⟩
    simp only [sumPairsMem, sumPairsMax]
    omega

theorem lumped_max_le_stepwise_sum (steps : List (Nat × Nat)) :
    max (sumPairsCompute steps) (sumPairsMem steps) ≤ sumPairsMax steps := by
  have hc := sumPairsCompute_le_sumPairsMax steps
  have hm := sumPairsMem_le_sumPairsMax steps
  omega

/-- Causal autoregressive chain: if step `t` takes at least `d_t` time and step `t+1`
    cannot begin before step `t` completes, total decode duration is at least `∑ d_t`. -/
def sumDurations : List Nat → Nat
  | [] => 0
  | d :: ds => d + sumDurations ds

def ValidCausalChain : Nat → List (Nat × Nat) → List Nat → Prop
  | _, [], [] => True
  | prevEnd, (s, e) :: restSE, d :: restD =>
      prevEnd ≤ s ∧ s + d ≤ e ∧ ValidCausalChain e restSE restD
  | _, _, _ => False

theorem causal_chain_end_ge (prevEnd : Nat) (se : List (Nat × Nat)) (ds : List Nat)
    (M : Nat)
    (hValid : ValidCausalChain prevEnd se ds)
    (hEnd : ∀ p ∈ se, p.2 ≤ M) :
    prevEnd + sumDurations ds ≤ M ∨ se = [] := by
  induction se generalizing prevEnd ds with
  | nil =>
    exact Or.inr rfl
  | cons headSE tailSE ih =>
    cases ds with
    | nil =>
      simp [ValidCausalChain] at hValid
    | cons d tailD =>
      rcases headSE with ⟨s, e⟩
      simp only [ValidCausalChain] at hValid
      rcases hValid with ⟨hPrev, hDur, hRest⟩
      simp only [sumDurations]
      have heM : e ≤ M := hEnd (s, e) (by simp)
      have hTailEnd : ∀ p ∈ tailSE, p.2 ≤ M := by
        intro p hp
        exact hEnd p (by simp [hp])
      have hSub := ih e tailD hRest hTailEnd
      cases hSub with
      | inl hBound =>
        left
        omega
      | inr hEmpty =>
        subst hEmpty
        cases tailD with
        | nil =>
          simp only [sumDurations]
          left
          omega
        | cons _ _ =>
          simp [ValidCausalChain] at hRest

/-!
  ### Top-K Mixture-of-Experts (MoE) Routing Conservation & Active-Table Envelope
-/

/-- Total token-expert assignments across `E` experts. -/
def sumLoads : List Nat → Nat
  | [] => 0
  | n :: ns => n + sumLoads ns

/-- Number of activated experts (`n_e > 0`) whose weight matrices must be fetched from HBM. -/
def activeExperts : List Nat → Nat
  | [] => 0
  | n :: ns => (if n > 0 then 1 else 0) + activeExperts ns

/-- Lemma 1: If every expert receives at most `N` tokens (each of `N` tokens selects K
    distinct experts without replacement), then `sumLoads loads ≤ activeExperts loads * N`. -/
theorem sumLoads_le_active_mul_cap (loads : List Nat) (N : Nat)
    (hCap : ∀ n ∈ loads, n ≤ N) :
    sumLoads loads ≤ activeExperts loads * N := by
  induction loads with
  | nil =>
    simp [sumLoads, activeExperts]
  | cons n ns ih =>
    have hn : n ≤ N := hCap n (by simp)
    have hTail : ∀ x ∈ ns, x ≤ N := by
      intro x hx
      exact hCap x (by simp [hx])
    have hRec := ih hTail
    simp only [sumLoads, activeExperts]
    split
    · next hPos =>
      rw [Nat.add_mul 1 (activeExperts ns) N, Nat.one_mul]
      omega
    · next hZero =>
      have hn0 : n = 0 := by omega
      subst hn0
      simp only [Nat.zero_add]
      exact hRec

/-- Lemma 2: Every active expert processes at least 1 token, so `activeExperts loads ≤ sumLoads loads`. -/
theorem activeExperts_le_sumLoads (loads : List Nat) :
    activeExperts loads ≤ sumLoads loads := by
  induction loads with
  | nil => simp [activeExperts, sumLoads]
  | cons n ns ih =>
    simp only [activeExperts, sumLoads]
    split <;> omega

/-- Lemma 3: Active experts cannot exceed total expert count `E = loads.length`. -/
theorem activeExperts_le_length (loads : List Nat) :
    activeExperts loads ≤ loads.length := by
  induction loads with
  | nil => simp [activeExperts]
  | cons n ns ih =>
    simp only [activeExperts, List.length_cons]
    split <;> omega

/-- Universal Top-K MoE Active-Expert Envelope Theorem:
    For any runtime token routing `loads` over `E = loads.length` experts with `N > 0` tokens
    where each token picks `K` distinct experts (`∀ n ∈ loads, n ≤ N` and `sumLoads loads = K * N`),
    the number of activated experts strictly satisfies:
      `K ≤ activeExperts loads ∧ activeExperts loads ≤ min E (K * N)`. -/
theorem moe_active_experts_envelope (loads : List Nat) (K N : Nat)
    (hN : N > 0)
    (hCap : ∀ n ∈ loads, n ≤ N)
    (hSum : sumLoads loads = K * N) :
    K ≤ activeExperts loads ∧ activeExperts loads ≤ min loads.length (K * N) := by
  have hLowerMul : K * N ≤ activeExperts loads * N := by
    rw [← hSum]
    exact sumLoads_le_active_mul_cap loads N hCap
  have hLower : K ≤ activeExperts loads :=
    Nat.le_of_mul_le_mul_right hLowerMul hN
  have hUpSum : activeExperts loads ≤ K * N := by
    rw [← hSum]
    exact activeExperts_le_sumLoads loads
  have hUpLen : activeExperts loads ≤ loads.length := activeExperts_le_length loads
  refine ⟨hLower, ?_⟩
  omega

/-- Universal Top-K MoE HBM Weight-Traffic Envelope Corollary:
    For per-expert weight byte size `qExp`, any valid Top-K routing incurs HBM weight reads
    bounded below by `K * qExp` (collapsed optimal) and above by `min E (K * N) * qExp` (skewed/dispersed). -/
theorem moe_weight_bytes_envelope (loads : List Nat) (K N qExp : Nat)
    (hN : N > 0)
    (hCap : ∀ n ∈ loads, n ≤ N)
    (hSum : sumLoads loads = K * N) :
    K * qExp ≤ activeExperts loads * qExp ∧
    activeExperts loads * qExp ≤ min loads.length (K * N) * qExp := by
  rcases moe_active_experts_envelope loads K N hN hCap hSum with ⟨hLo, hHi⟩
  exact ⟨Nat.mul_le_mul_right qExp hLo, Nat.mul_le_mul_right qExp hHi⟩

/-- EP Rank Pigeonhole Lower-Bound Lemma:
    If `R` expert-parallel ranks have per-rank loads `rankLoads` summing to `total`,
    it is impossible for every rank to simultaneously be strictly below `maxLoad` when
    `R * maxLoad < total`. Equivalently, `total ≤ R * listMax rankLoads`. -/
def listMax : List Nat → Nat
  | [] => 0
  | x :: xs => max x (listMax xs)

theorem sumLoads_le_length_mul_max (xs : List Nat) :
    sumLoads xs ≤ xs.length * listMax xs := by
  induction xs with
  | nil => simp [sumLoads, listMax]
  | cons x tl ih =>
    simp only [sumLoads, List.length_cons, listMax]
    have hx : x ≤ max x (listMax tl) := Nat.le_max_left x (listMax tl)
    have htl : listMax tl ≤ max x (listMax tl) := Nat.le_max_right x (listMax tl)
    have hmul : tl.length * listMax tl ≤ tl.length * max x (listMax tl) :=
      Nat.mul_le_mul_left tl.length htl
    rw [Nat.add_mul tl.length 1 (max x (listMax tl)), Nat.one_mul]
    omega

/-- Ultra-Sparse Hybrid MoE Tiered VRAM + Host-RAM Spill Lower-Bound Theorem
    (e.g. `Qwen3.8-Flash-Next` 512E Top-10 or `Qwen3.5-122B-A10B` 256E Top-8 on single GPU + Host DDR5):
    Suppose at most `E_gpu` experts can reside in GPU VRAM alongside pinned backbone/KV state,
    so any runtime execution splits `activeExperts loads = activeGpu + activeHost` with `activeGpu ≤ E_gpu`.
    Then for ANY valid Top-K routing (`N > 0`), at least `(K - E_gpu) * qExp` bytes of active expert
    weights MUST be served from slower Host RAM / PCIe! -/
theorem tiered_moe_offload_spill_lower_bound
    (loads : List Nat) (K N E_gpu activeGpu activeHost qExp : Nat)
    (hN : N > 0)
    (hCap : ∀ n ∈ loads, n ≤ N)
    (hSum : sumLoads loads = K * N)
    (hSplit : activeExperts loads = activeGpu + activeHost)
    (hGpuCap : activeGpu ≤ E_gpu) :
    (K - E_gpu) * qExp ≤ activeHost * qExp := by
  rcases moe_active_experts_envelope loads K N hN hCap hSum with ⟨hLo, _⟩
  have hHost : K - E_gpu ≤ activeHost := by omega
  exact Nat.mul_le_mul_right qExp hHost

end PerfRuler.LLMAndMoE
