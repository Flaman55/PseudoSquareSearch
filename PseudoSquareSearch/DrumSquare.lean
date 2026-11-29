/-
  DrumSquare.lean -- pseudosquares as squares wound onto a drum.

  drum_square_iff   -- N = 1 (mod 8) and "a nonzero quadratic residue of every odd prime q <= p"
                       are together ONE condition: N is a unit square modulo the drum turn
                       M = 8 * prod q (Chinese remainder theorem).
  unitSq_iff_sq_mod -- equivalently N = m^2 (mod M) with m coprime to M: the squares wound onto
                       the drum.
  IsDrumPseudoSquare -- a pseudosquare for p in two conditions: a unit square on the drum that is
                       not a square. L_p is the least such N.
-/
import Mathlib.NumberTheory.LegendreSymbol.QuadraticReciprocity
import Mathlib.Tactic.IntervalCases

open Finset

namespace PseudoSquareSearch

/-! ### The drum: pseudosquare conditions as one square on the drum

`N ≡ 1 (mod 8)` and "a nonzero quadratic residue of every odd prime `q ≤ p`" are together one
condition: `N` is an invertible square modulo the drum turn `M = 8 · ∏ q` (CRT). A pseudosquare
for `p` is then a number that is a square on the drum but not a square. -/

/-- `x` is an invertible square ("unit square") of `ZMod n`. -/
def UnitSq {n : ℕ} (x : ZMod n) : Prop := IsUnit x ∧ IsSquare x

/-- The odd primes up to `p`. -/
def oddPrimesUpTo (p : ℕ) : Finset ℕ := (range (p + 1)).filter (fun q => q.Prime ∧ 3 ≤ q)

/-- The drum turn `8 · ∏_{3 ≤ q ≤ p, q prime} q`. -/
def drum (p : ℕ) : ℕ := 8 * ∏ q ∈ oddPrimesUpTo p, q

lemma isSquare_prod {α β : Type*} [Monoid α] [Monoid β] {x : α} {y : β} :
    IsSquare (x, y) ↔ IsSquare x ∧ IsSquare y := by
  constructor
  · rintro ⟨r, hr⟩
    exact ⟨⟨r.1, congrArg Prod.fst hr⟩, ⟨r.2, congrArg Prod.snd hr⟩⟩
  · rintro ⟨⟨r, hr⟩, ⟨s, hs⟩⟩
    exact ⟨(r, s), Prod.ext hr hs⟩

/-- CRT: a unit square modulo `a b` (coprime) is a unit square modulo `a` and modulo `b`. -/
lemma unitSq_mul {a b N : ℕ} (h : a.Coprime b) :
    UnitSq (N : ZMod (a * b)) ↔ UnitSq (N : ZMod a) ∧ UnitSq (N : ZMod b) := by
  let e := ZMod.chineseRemainder h
  have he : e (N : ZMod (a * b)) = ((N : ZMod a), (N : ZMod b)) := by
    rw [map_natCast]; rfl
  have hu : IsUnit (N : ZMod (a * b)) ↔ IsUnit (e (N : ZMod (a * b))) := (isUnit_map_iff e _).symm
  have hs : IsSquare (N : ZMod (a * b)) ↔ IsSquare (e (N : ZMod (a * b))) := by
    constructor
    · exact fun hx => hx.map e
    · intro hx
      have := hx.map e.symm
      rwa [RingEquiv.symm_apply_apply] at this
  unfold UnitSq
  rw [hu, hs, he, Prod.isUnit_iff, isSquare_prod]
  tauto

lemma unitSq_one {N : ℕ} : UnitSq (N : ZMod 1) :=
  ⟨isUnit_of_subsingleton _, ⟨0, Subsingleton.elim _ _⟩⟩

/-- Modulo a prime: a unit square is a nonzero quadratic residue. -/
lemma unitSq_prime {q N : ℕ} (hq : q.Prime) :
    UnitSq (N : ZMod q) ↔ ¬ q ∣ N ∧ IsSquare (N : ZMod q) := by
  have := Fact.mk hq
  unfold UnitSq
  rw [isUnit_iff_ne_zero, Ne, ZMod.natCast_eq_zero_iff]

/-- Modulo 8: the only unit square is 1. -/
lemma unitSq_eight {N : ℕ} : UnitSq (N : ZMod 8) ↔ N % 8 = 1 := by
  rw [← ZMod.natCast_mod N 8]
  have h8 : N % 8 < 8 := Nat.mod_lt _ (by norm_num)
  generalize N % 8 = r at h8 ⊢
  unfold UnitSq
  interval_cases r <;> decide

/-- Over a set of primes: a unit square modulo each is a unit square modulo the product. -/
lemma unitSq_prod {N : ℕ} (S : Finset ℕ) (hS : ∀ q ∈ S, q.Prime) :
    UnitSq (N : ZMod (∏ q ∈ S, q)) ↔ ∀ q ∈ S, UnitSq (N : ZMod q) := by
  induction S using Finset.induction_on with
  | empty =>
    rw [prod_empty]
    exact iff_of_true unitSq_one (fun q hq => absurd hq (Finset.notMem_empty q))
  | insert q S hqS ih =>
    have hq : q.Prime := hS q (mem_insert_self q S)
    have hS' : ∀ r ∈ S, r.Prime := fun r hr => hS r (mem_insert_of_mem hr)
    have hcop : q.Coprime (∏ r ∈ S, r) := Nat.Coprime.prod_right fun r hr =>
      (Nat.coprime_primes hq (hS' r hr)).2 (fun h => hqS (h ▸ hr))
    rw [prod_insert hqS, unitSq_mul hcop, ih hS', forall_mem_insert]

lemma odd_of_mem_oddPrimesUpTo {q p : ℕ} (h : q ∈ oddPrimesUpTo p) : q.Prime ∧ 3 ≤ q ∧ q ≤ p := by
  simp only [oddPrimesUpTo, mem_filter, mem_range] at h
  exact ⟨h.2.1, h.2.2, by omega⟩

lemma eight_coprime_prod (p : ℕ) : (8 : ℕ).Coprime (∏ q ∈ oddPrimesUpTo p, q) := by
  apply Nat.Coprime.prod_right
  intro q hq
  obtain ⟨hqp, hq3, -⟩ := odd_of_mem_oddPrimesUpTo hq
  have hodd : Odd q := hqp.odd_of_ne_two (by omega)
  have : (2 ^ 3 : ℕ).Coprime q := Nat.Coprime.pow_left 3 (Nat.coprime_two_left.2 hodd)
  simpa using this

/-- **The four conditions are two.** `N ≡ 1 (mod 8)` and "nonzero quadratic residue of every odd
prime `q ≤ p`" hold exactly when `N` is a unit square on the drum `8 · ∏ q`. -/
theorem drum_square_iff (N p : ℕ) :
    (N % 8 = 1 ∧ ∀ q, q.Prime → 3 ≤ q → q ≤ p → ¬ q ∣ N ∧ IsSquare (N : ZMod q)) ↔
      UnitSq (N : ZMod (drum p)) := by
  rw [drum, unitSq_mul (eight_coprime_prod p), unitSq_eight,
    unitSq_prod _ (fun q hq => (odd_of_mem_oddPrimesUpTo hq).1)]
  apply and_congr_right
  intro _
  constructor
  · intro h q hq
    obtain ⟨hqp, hq3, hqle⟩ := odd_of_mem_oddPrimesUpTo hq
    exact (unitSq_prime hqp).2 (h q hqp hq3 hqle)
  · intro h q hqp hq3 hqle
    have hq : q ∈ oddPrimesUpTo p := by
      simp only [oddPrimesUpTo, mem_filter, mem_range]; exact ⟨by omega, hqp, hq3⟩
    exact (unitSq_prime hqp).1 (h q hq)

/-- The same as "`N` is `m²` wound onto the drum": `N ≡ m² (mod M)` with `m` coprime to `M`. -/
theorem unitSq_iff_sq_mod {M N : ℕ} (hM : 0 < M) :
    UnitSq (N : ZMod M) ↔ ∃ m : ℕ, m.Coprime M ∧ ((m ^ 2 : ℕ) : ZMod M) = N := by
  have : NeZero M := ⟨hM.ne'⟩
  constructor
  · rintro ⟨hu, r, hr⟩
    have hru : IsUnit r := isUnit_of_mul_isUnit_left (hr ▸ hu)
    refine ⟨r.val, (ZMod.isUnit_iff_coprime _ _).1 (by rwa [ZMod.natCast_zmod_val]), ?_⟩
    rw [Nat.cast_pow, ZMod.natCast_zmod_val, hr, sq]
  · rintro ⟨m, hm, hmN⟩
    have hu : IsUnit (m : ZMod M) := (ZMod.isUnit_iff_coprime m M).2 hm
    rw [← hmN, Nat.cast_pow]
    exact ⟨hu.pow 2, ⟨(m : ZMod M), sq _⟩⟩

/-- A pseudosquare for `p`, in two conditions: a unit square on the drum, not a square. -/
def IsDrumPseudoSquare (p N : ℕ) : Prop := UnitSq (N : ZMod (drum p)) ∧ ¬ IsSquare N

end PseudoSquareSearch
