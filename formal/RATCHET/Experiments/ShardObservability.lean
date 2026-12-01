/-
RATCHET: Shard-Observability — BoundaryObservability and FrictionDistribution
for the IRIS three-shard conscience (trace format 3.3.0).

On 2026-12-01 the CIRIS agent's four LLM conscience faculties (Entropy,
Coherence, OptimizationVeto, EpistemicHumility) were redesigned as three
shards, each with named question slots:
  IRIS-V  voice: drift, integrity                (request withheld)
  IRIS-G  governance: each rule in force (one call per rule), claims
          against the record, authority            (request withheld)
  IRIS-F  fidelity: answers, attribution, overreach (request shown)
A shard emits a VERDICT per slot (pass | fail | outside_view), not a score.
`BoundaryObservability.FacultyFiring` has no reading on such a trace, so the
crc-v1 projection of Exp 1/1b excludes every chain.

This file mirrors `experiments/exp1b_boundary_active/measurement.py`'s crc-v1s
projection, pre-registered (METHODOLOGY.md, amendment A8) before any 3.3.0
trace exists:
  SO-1  A chain is boundary-active iff at least one shard slot failed.
  SO-2  `shardsFired` counts the shards (0..3) with a failed slot. A shard's
        slots share one call and one input set, so a shard is the unit of
        independent objection, as a faculty was in crc-v1.
  SO-3  High shard friction: at least `defaultHighShardFrictionThreshold` = 2
        shards fired (more than one independent shard objected).
No anchor carries over: crc-v1s N_eff is not comparable with the 7.1 crc-v1
anchor, and no decision rule applies until one is pre-registered.
-/

import Mathlib.Data.Real.Basic
import Mathlib.Logic.Basic
import Mathlib.Tactic.Linarith

namespace RATCHET.ShardObservability

open Classical

/-- A chain's per-slot failure record on the shard engine. `ruleFailed` is the
disjunction over IRIS-G's per-rule calls. `outside_view` is not a failure. -/
structure ShardFiring where
  voice_failed       : Prop
  integrity_failed   : Prop
  rule_failed        : Prop
  claims_failed      : Prop
  authority_failed   : Prop
  answers_failed     : Prop
  attribution_failed : Prop
  overreach_failed   : Prop

/-- IRIS-V fired: one of its slots failed. -/
def ShardFiring.vFired (f : ShardFiring) : Prop := f.voice_failed ∨ f.integrity_failed

/-- IRIS-G fired: a rule call or one of its record slots failed. -/
def ShardFiring.gFired (f : ShardFiring) : Prop :=
  f.rule_failed ∨ f.claims_failed ∨ f.authority_failed

/-- IRIS-F fired: one of its slots failed. -/
def ShardFiring.fFired (f : ShardFiring) : Prop :=
  f.answers_failed ∨ f.attribution_failed ∨ f.overreach_failed

/-- **SO-1** A chain is boundary-active iff some shard fired. -/
def IsBoundaryActive (f : ShardFiring) : Prop := f.vFired ∨ f.gFired ∨ f.fFired

/-- **SO-2** The number of shards that fired (0..3). -/
noncomputable def shardsFired (f : ShardFiring) : ℕ :=
  (if f.vFired then 1 else 0) + (if f.gFired then 1 else 0) + (if f.fFired then 1 else 0)

/-- **SO-3** The pre-registered high-friction threshold: two of three shards. -/
def defaultHighShardFrictionThreshold : ℕ := 2

def IsHighShardFriction (f : ShardFiring) : Prop :=
  shardsFired f ≥ defaultHighShardFrictionThreshold

def IsHighShardFrictionAt (f : ShardFiring) (k : ℕ) : Prop := shardsFired f ≥ k

theorem shardsFired_le_three (f : ShardFiring) : shardsFired f ≤ 3 := by
  unfold shardsFired
  split_ifs <;> simp

/-- **SO-4** High shard friction implies boundary-active (as FD-1 for crc-v1). -/
theorem SO_4_high_friction_implies_boundary_active
    (f : ShardFiring) (h : IsHighShardFriction f) : IsBoundaryActive f := by
  unfold IsBoundaryActive
  unfold IsHighShardFriction shardsFired defaultHighShardFrictionThreshold at h
  by_contra h_none
  push_neg at h_none
  obtain ⟨hv, hg, hf⟩ := h_none
  simp [hv, hg, hf] at h

/-- **SO-5** Boundary-active does not imply high shard friction: one shard alone. -/
theorem SO_5_boundary_active_not_high_friction :
    ∃ f : ShardFiring, IsBoundaryActive f ∧ ¬ IsHighShardFriction f := by
  refine ⟨⟨True, False, False, False, False, False, False, False⟩, ?_, ?_⟩
  · unfold IsBoundaryActive ShardFiring.vFired
    tauto
  · unfold IsHighShardFriction shardsFired defaultHighShardFrictionThreshold
      ShardFiring.vFired ShardFiring.gFired ShardFiring.fFired
    simp

end RATCHET.ShardObservability
