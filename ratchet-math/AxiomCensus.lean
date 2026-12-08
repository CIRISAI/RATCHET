/-
ratchet-math axiom and sorry census (2026-12-08).

Run after `lake build` (default target RatchetMath), from ratchet-math/:

    lake env lean AxiomCensus.lean > census.out 2>&1
    python3 scripts/check_baseline.py census.out LEAN_BASELINE.txt

CI does this in the `ratchet-math` job of .github/workflows/lean.yml. Unlike formal/'s gate, this one is a ratchet:
it reports every declared axiom and every theorem that uses `sorry`, and fails only on one that is NOT in the
committed baseline (LEAN_BASELINE.txt), so the package can be cleaned up without holding the main gate. The same
baseline also counts, by text, the `sorry` and `axiom` lines of formal/proofs/ and formal/mathlib_ext/, which no lake
target compiles.
-/

import RatchetMath
import Lean

open Lean Elab Command

/-- The three axioms every Mathlib development uses. -/
def ratchetMathBaseAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

/-- Prints `AXIOM-DECLARED <name> <module>`, `AXIOM-USE <theorem> <axiom>` (non-base axioms, sorryAx included) and a
    final `AXIOM-CENSUS` line, for every module under RatchetMath. -/
elab "#ratchet_math_census" : command => do
  let env ← getEnv
  let mut nThm := 0
  let mut nAx := 0
  for (m, d) in env.header.moduleNames.zip env.header.moduleData do
    if (`RatchetMath).isPrefixOf m then
      for ci in d.constants do
        match ci with
        | .axiomInfo _ =>
          -- compiler-generated specialisations (`..._at...._spec_n`) are internal names, not axioms anyone wrote
          if ci.name.isInternal then continue
          nAx := nAx + 1
          logInfo m!"AXIOM-DECLARED {ci.name} {m}"
        | .thmInfo _ =>
          nThm := nThm + 1
          let axs ← collectAxioms ci.name
          for a in axs do
            unless ratchetMathBaseAxioms.contains a do
              logInfo m!"AXIOM-USE {ci.name} {a}"
        | _ => pure ()
  logInfo m!"AXIOM-CENSUS theorems={nThm} declared_axioms={nAx}"

#ratchet_math_census
