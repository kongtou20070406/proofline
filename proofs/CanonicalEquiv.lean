import Std

/-!
`CanonicalEquiv.lean` — First-principles Lean 4 soundness and invariance proofs for
Proofline's canonical optimal computation graph (`G*`):

1. **Zero / One / Identity Algebraic Elimination (`canonExpr_eval_eq`, `canonExpr_flops_le`)**:
   Proves `0 + x = x`, `x + 0 = x`, `0 * x = 0`, `x * 0 = 0`, `1 * x = x`, `x * 1 = x`,
   `x - 0 = x`, `x - x = 0`, and `-0 = 0` preserve exact evaluation semantics while monotonically
   reducing or preserving arithmetic work.
2. **Common Subexpression Sharing / LICM (`cse_let_share_sound`)**:
   Proves binding a repeated pure subexpression once (`let y := e in f(y, y)`) evaluates
   identically to `f(e, e)` while saving the duplicate evaluation cost of `e`.
3. **Matrix-Chain Associativity (`matMul_assoc`) & Sibling Projection Fusion (`shared_input_concat_sound`)**:
   Proves `((A * B) * C)[i, l] = (A * (B * C))[i, l]` for arbitrary dimensions `K, P` via
   finite Fubini summation swap, and proves horizontal weight concatenation `X * [W1 | W2]`
   equals `[X * W1, X * W2]` slice-by-slice.
4. **Implementation-Invariant Persistent Speed-of-Light Theorem (`canonical_invariance_and_lower_bound`)**:
   Proves that any unoptimized program `p_raw` and extremely optimized program `p_opt` normalizing
   to the same canonical graph `g_star` yield the *exact same* certified hardware lower bound,
   and no valid hardware execution trace of `g_star` can beat that bound.
-/

namespace PerfRuler.Canonical

-- ============================================================================
-- 1. Algebraic Zero / One / Identity Normalization & CSE Sharing
-- ============================================================================

inductive Expr where
  | var (idx : Nat)
  | zero
  | one
  | neg (a : Expr)
  | add (a b : Expr)
  | sub (a b : Expr)
  | mul (a b : Expr)
  | letBind (bound body : Expr)
  deriving DecidableEq, Repr

def eval (env : List Int) : Expr → Int
  | .var idx => env.getD idx 0
  | .zero => 0
  | .one => 1
  | .neg a => -(eval env a)
  | .add a b => eval env a + eval env b
  | .sub a b => eval env a - eval env b
  | .mul a b => eval env a * eval env b
  | .letBind bound body => eval (eval env bound :: env) body

def exprFlops : Expr → Nat
  | .var _ | .zero | .one => 0
  | .neg a => exprFlops a + 1
  | .add a b | .sub a b | .mul a b => exprFlops a + exprFlops b + 1
  | .letBind bound body => exprFlops bound + exprFlops body

def canonStepNeg : Expr → Expr
  | .zero => .zero
  | a => .neg a

def canonStepAdd : Expr → Expr → Expr
  | .zero, b => b
  | a, .zero => a
  | a, b => .add a b

def canonStepSub (a b : Expr) : Expr :=
  if a = b then .zero
  else match b with
    | .zero => a
    | _ => .sub a b

def canonStepMul : Expr → Expr → Expr
  | .zero, _ => .zero
  | _, .zero => .zero
  | .one, b => b
  | a, .one => a
  | a, b => .mul a b

def canonExpr : Expr → Expr
  | .var idx => .var idx
  | .zero => .zero
  | .one => .one
  | .neg a => canonStepNeg (canonExpr a)
  | .add a b => canonStepAdd (canonExpr a) (canonExpr b)
  | .sub a b => canonStepSub (canonExpr a) (canonExpr b)
  | .mul a b => canonStepMul (canonExpr a) (canonExpr b)
  | .letBind bound body => .letBind (canonExpr bound) (canonExpr body)

private theorem canonStepNeg_eval (env : List Int) (a : Expr) :
    eval env (canonStepNeg a) = -(eval env a) := by
  cases a <;> simp [canonStepNeg, eval]

private theorem canonStepAdd_eval (env : List Int) (a b : Expr) :
    eval env (canonStepAdd a b) = eval env a + eval env b := by
  cases a <;> cases b <;> simp [canonStepAdd, eval]

private theorem canonStepSub_eval (env : List Int) (a b : Expr) :
    eval env (canonStepSub a b) = eval env a - eval env b := by
  unfold canonStepSub
  split
  · next h =>
      subst h
      exact (Int.sub_self (eval env a)).symm
  · cases b <;> simp [eval]

private theorem canonStepMul_eval (env : List Int) (a b : Expr) :
    eval env (canonStepMul a b) = eval env a * eval env b := by
  cases a <;> cases b <;> simp [canonStepMul, eval]

theorem canonExpr_eval_eq (env : List Int) (e : Expr) :
    eval env (canonExpr e) = eval env e := by
  induction e generalizing env with
  | var _ | zero | one => rfl
  | neg a ih =>
      rw [canonExpr, canonStepNeg_eval, ih]
      rfl
  | add a b iha ihb =>
      rw [canonExpr, canonStepAdd_eval, iha, ihb]
      rfl
  | sub a b iha ihb =>
      rw [canonExpr, canonStepSub_eval, iha, ihb]
      rfl
  | mul a b iha ihb =>
      rw [canonExpr, canonStepMul_eval, iha, ihb]
      rfl
  | letBind bound body ih1 ih2 =>
      simp only [canonExpr, eval, ih1, ih2]

private theorem canonStepNeg_flops (a : Expr) :
    exprFlops (canonStepNeg a) ≤ exprFlops a + 1 := by
  cases a <;> simp [canonStepNeg, exprFlops]

private theorem canonStepAdd_flops (a b : Expr) :
    exprFlops (canonStepAdd a b) ≤ exprFlops a + exprFlops b + 1 := by
  cases a <;> cases b <;> simp [canonStepAdd, exprFlops] <;> omega

private theorem canonStepSub_flops (a b : Expr) :
    exprFlops (canonStepSub a b) ≤ exprFlops a + exprFlops b + 1 := by
  unfold canonStepSub
  split
  · simp [exprFlops]
  · cases b <;> simp [exprFlops] <;> omega

private theorem canonStepMul_flops (a b : Expr) :
    exprFlops (canonStepMul a b) ≤ exprFlops a + exprFlops b + 1 := by
  cases a <;> cases b <;> simp [canonStepMul, exprFlops] <;> omega

theorem canonExpr_flops_le (e : Expr) : exprFlops (canonExpr e) ≤ exprFlops e := by
  induction e with
  | var _ | zero | one => exact Nat.le_refl 0
  | neg a ih =>
      calc
        exprFlops (canonExpr (.neg a)) = exprFlops (canonStepNeg (canonExpr a)) := rfl
        _ ≤ exprFlops (canonExpr a) + 1 := canonStepNeg_flops _
        _ ≤ exprFlops a + 1 := Nat.add_le_add_right ih 1
  | add a b iha ihb =>
      calc
        exprFlops (canonExpr (.add a b)) = exprFlops (canonStepAdd (canonExpr a) (canonExpr b)) := rfl
        _ ≤ exprFlops (canonExpr a) + exprFlops (canonExpr b) + 1 := canonStepAdd_flops _ _
        _ ≤ exprFlops a + exprFlops b + 1 := by omega
  | sub a b iha ihb =>
      calc
        exprFlops (canonExpr (.sub a b)) = exprFlops (canonStepSub (canonExpr a) (canonExpr b)) := rfl
        _ ≤ exprFlops (canonExpr a) + exprFlops (canonExpr b) + 1 := canonStepSub_flops _ _
        _ ≤ exprFlops a + exprFlops b + 1 := by omega
  | mul a b iha ihb =>
      calc
        exprFlops (canonExpr (.mul a b)) = exprFlops (canonStepMul (canonExpr a) (canonExpr b)) := rfl
        _ ≤ exprFlops (canonExpr a) + exprFlops (canonExpr b) + 1 := canonStepMul_flops _ _
        _ ≤ exprFlops a + exprFlops b + 1 := by omega
  | letBind bound body ih1 ih2 =>
      simp only [canonExpr, exprFlops]
      omega

/-- CSE / LICM sharing theorem: `let y := e in y + y` equals `e + e` and saves `exprFlops e`. -/
theorem cse_let_share_sound (env : List Int) (e : Expr) :
    eval env (.letBind e (.add (.var 0) (.var 0))) = eval env (.add e e) ∧
    exprFlops (.letBind e (.add (.var 0) (.var 0))) + exprFlops e = exprFlops (.add e e) := by
  constructor
  · simp [eval]
  · simp [exprFlops]
    omega

-- ============================================================================
-- 2. Exact Matrix-Chain Associativity & Horizontal Shared-Input Projection Fusion
-- ============================================================================

def sumRange : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumRange n f + f n

private theorem sumRange_zero (n : Nat) : sumRange n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sumRange, ih]

private theorem sumRange_add (n : Nat) (f g : Nat → Int) :
    sumRange n (fun i => f i + g i) = sumRange n f + sumRange n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [sumRange, ih]
      omega

private theorem sumRange_mul_right (n : Nat) (f : Nat → Int) (c : Int) :
    sumRange n f * c = sumRange n (fun i => f i * c) := by
  induction n with
  | zero => simp [sumRange]
  | succ n ih =>
      rw [sumRange, Int.add_mul, ih]
      rfl

private theorem sumRange_mul_left (n : Nat) (c : Int) (f : Nat → Int) :
    c * sumRange n f = sumRange n (fun i => c * f i) := by
  induction n with
  | zero => simp [sumRange]
  | succ n ih =>
      rw [sumRange, Int.mul_add, ih]
      rfl

private theorem sumRange_comm (m n : Nat) (f : Nat → Nat → Int) :
    sumRange m (fun i => sumRange n (fun j => f i j)) =
      sumRange n (fun j => sumRange m (fun i => f i j)) := by
  induction m with
  | zero =>
      simp only [sumRange]
      exact (sumRange_zero n).symm
  | succ m ih =>
      calc
        sumRange (m + 1) (fun i => sumRange n (fun j => f i j))
          = sumRange m (fun i => sumRange n (fun j => f i j)) + sumRange n (fun j => f m j) := rfl
        _ = sumRange n (fun j => sumRange m (fun i => f i j)) + sumRange n (fun j => f m j) := by rw [ih]
        _ = sumRange n (fun j => sumRange m (fun i => f i j) + f m j) := (sumRange_add n _ _).symm
        _ = sumRange n (fun j => sumRange (m + 1) (fun i => f i j)) := rfl

def matMul (K : Nat) (A B : Nat → Nat → Int) : Nat → Nat → Int :=
  fun i j => sumRange K (fun k => A i k * B k j)

/-- Exact associativity `((A * B) * C)[i, l] = (A * (B * C))[i, l]` justifying Matrix-Chain DP. -/
theorem matMul_assoc (K P : Nat) (A B C : Nat → Nat → Int) (i l : Nat) :
    matMul P (matMul K A B) C i l = matMul K A (matMul P B C) i l := by
  unfold matMul
  have hL :
      sumRange P (fun p => sumRange K (fun k => A i k * B k p) * C p l) =
      sumRange P (fun p => sumRange K (fun k => A i k * (B k p * C p l))) := by
    congr 1
    funext p
    rw [sumRange_mul_right]
    congr 1
    funext k
    exact Int.mul_assoc (A i k) (B k p) (C p l)
  have hR :
      sumRange K (fun k => A i k * sumRange P (fun p => B k p * C p l)) =
      sumRange K (fun k => sumRange P (fun p => A i k * (B k p * C p l))) := by
    congr 1
    funext k
    exact sumRange_mul_left P (A i k) (fun p => B k p * C p l)
  rw [hL, hR]
  exact sumRange_comm P K (fun p k => A i k * (B k p * C p l))

def concatCols (N1 : Nat) (W1 W2 : Nat → Nat → Int) : Nat → Nat → Int :=
  fun k j => if j < N1 then W1 k j else W2 k (j - N1)

/-- Horizontal fusion of sibling shared-input projections `[X * W1, X * W2] = X * [W1 | W2]`. -/
theorem shared_input_concat_sound (K N1 : Nat) (X W1 W2 : Nat → Nat → Int) (i : Nat) :
    (∀ j < N1, matMul K X (concatCols N1 W1 W2) i j = matMul K X W1 i j) ∧
    (∀ j2 : Nat, matMul K X (concatCols N1 W1 W2) i (N1 + j2) = matMul K X W2 i j2) := by
  constructor
  · intro j hj
    unfold matMul concatCols
    congr 1
    funext k
    simp [hj]
  · intro j2
    unfold matMul concatCols
    have hge : ¬ (N1 + j2 < N1) := by omega
    have hsub : N1 + j2 - N1 = j2 := by omega
    congr 1
    funext k
    simp [hge, hsub]

-- ============================================================================
-- 3. Implementation-Invariant Persistent Hardware Speed-of-Light Theorem
-- ============================================================================

structure PersistentDevice where
  peakFlops : Nat
  bandwidth : Nat
  tauLaunch : Nat
  peak_pos : 0 < peakFlops
  bw_pos : 0 < bandwidth

structure CanonicalGraphSpec where
  workFlops : Nat
  compulsoryBytes : Nat
  launchSteps : Nat
  deriving DecidableEq

def ceilDiv (num den : Nat) : Nat := (num + den - 1) / den

private theorem ceilDiv_le_iff {num den t : Nat} (hpos : 0 < den) :
    ceilDiv num den ≤ t ↔ num ≤ den * t := by
  rw [ceilDiv, Nat.div_le_iff_le_mul_add_pred hpos]
  omega

def canonicalFloorTicks (g : CanonicalGraphSpec) (d : PersistentDevice) : Nat :=
  max (max (ceilDiv g.workFlops d.peakFlops) (ceilDiv g.compulsoryBytes d.bandwidth))
      (g.launchSteps * d.tauLaunch)

def sumTicksNat : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => sumTicksNat n f + f n

private theorem sumTicksNat_le_cap (T cap : Nat) (f : Nat → Nat)
    (h : ∀ t < T, f t ≤ cap) : sumTicksNat T f ≤ cap * T := by
  induction T with
  | zero => exact Nat.le_refl 0
  | succ T ih =>
      rw [sumTicksNat, Nat.mul_succ]
      exact Nat.add_le_add (ih (fun t ht => h t (Nat.lt_succ_of_lt ht)))
        (h T (Nat.lt_succ_self T))

structure ValidPersistentRun (g : CanonicalGraphSpec) (d : PersistentDevice) where
  T : Nat
  workAtTick : Nat → Nat
  bytesAtTick : Nat → Nat
  tick_work_ok : ∀ t < T, workAtTick t ≤ d.peakFlops
  tick_bw_ok : ∀ t < T, bytesAtTick t ≤ d.bandwidth
  work_complete : g.workFlops ≤ sumTicksNat T workAtTick
  io_complete : g.compulsoryBytes ≤ sumTicksNat T bytesAtTick
  launch_ok : g.launchSteps * d.tauLaunch ≤ T

theorem persistent_run_meets_canonical_floor {g : CanonicalGraphSpec} {d : PersistentDevice}
    (run : ValidPersistentRun g d) :
    canonicalFloorTicks g d ≤ run.T := by
  have hw : g.workFlops ≤ d.peakFlops * run.T :=
    Nat.le_trans run.work_complete (sumTicksNat_le_cap run.T d.peakFlops run.workAtTick run.tick_work_ok)
  have hq : g.compulsoryBytes ≤ d.bandwidth * run.T :=
    Nat.le_trans run.io_complete (sumTicksNat_le_cap run.T d.bandwidth run.bytesAtTick run.tick_bw_ok)
  exact Nat.max_le.mpr ⟨Nat.max_le.mpr
    ⟨(ceilDiv_le_iff d.peak_pos).2 hw, (ceilDiv_le_iff d.bw_pos).2 hq⟩,
    run.launch_ok⟩

/-- Main Invariance Theorem: Any unoptimized program `p_raw` and extremely optimized program `p_opt`
    that canonicalize to the same `CanonicalGraphSpec` have identical certified hardware lower bounds,
    and no valid execution of either canonical computation can beat that shared floor. -/
theorem canonical_invariance_and_lower_bound {Prog : Type}
    (canon : Prog → CanonicalGraphSpec)
    (p_raw p_opt : Prog) (d : PersistentDevice)
    (heq : canon p_raw = canon p_opt) :
    canonicalFloorTicks (canon p_raw) d = canonicalFloorTicks (canon p_opt) d ∧
    ∀ run : ValidPersistentRun (canon p_opt) d,
      canonicalFloorTicks (canon p_raw) d ≤ run.T := by
  refine ⟨congrArg (fun g => canonicalFloorTicks g d) heq, ?_⟩
  intro run
  rw [heq]
  exact persistent_run_meets_canonical_floor run

#print axioms canonExpr_eval_eq
#print axioms canonExpr_flops_le
#print axioms cse_let_share_sound
#print axioms matMul_assoc
#print axioms shared_input_concat_sound
#print axioms canonical_invariance_and_lower_bound

end PerfRuler.Canonical
