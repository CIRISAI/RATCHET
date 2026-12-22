# RATCHET - Claude Code Context

## Project Overview

RATCHET (Reference Architecture for Testing Coherence and Honesty in Emergent Traces) provides the mathematical foundation for **machine intuition** - environmental coherence sensing for AI safety.

**Current State**: Clean theoretical foundation ready for rigorous validation against existing domain benchmarks.

## CRITICAL CONCEPT: Variance-Ratio Detection (FINAL ARCHITECTURE)

**VALIDATED January 2026 - Cross-team confirmation (RATCHET → Ossicle → Array)**

```
┌─────────────────────────────────────────────────────────────────────┐
│                    FINAL ARCHITECTURE                               │
│                                                                     │
│   GPU Kernel Timing ──► Strain Gauge (dt=0.025, ACF auto-tuned)    │
│           │                                                         │
│           └──► Variance Ratio = window_std / baseline_std          │
│                      │                                              │
│                      ├── Baseline: 0.38x                           │
│                      └── Workload: 159x → DETECT (>5.0)            │
│                                                                     │
│   Key Properties:                                                   │
│   • Fat-tailed (Student-t, κ=210-230, df≈1.3)                      │
│   • Distribution-agnostic detection (variance ratio, not z-score)  │
│   • 0% false positives, 100% true positives                        │
│   • 421x separation baseline→load                                   │
│                                                                     │
│   TRNG Output:                                                      │
│   • Lower 4 LSBs → 470 kbps, 6/6 NIST, 7.99 bits/byte              │
│                                                                     │
│   DEPRECATED: Mean-based z-scores (assume Gaussian - WRONG)        │
│   DEPRECATED: Chaotic oscillators (destroy entropy)                 │
└─────────────────────────────────────────────────────────────────────┘
```

### Why Variance Ratio, Not Z-Score?

| Method | Assumption | Reality | Result |
|--------|------------|---------|--------|
| Z-score | Gaussian (κ=0) | Student-t (κ=210) | Wrong p-values |
| Variance ratio | None | Works for any distribution | Correct |

**Detection works via rare extreme spikes (fat tails), not mean shift.**

### Related Projects

| Project | Scale | Purpose |
|---------|-------|---------|
| **CIRISOssicle** | Single sensor (0.75KB) | Tamper detection on one GPU |
| **CIRISArray** | Multi-sensor array | Spatial coherence mapping |
| **RATCHET** | Mathematical foundation | k_eff theory, formal proofs |

### Key Experimental Findings (Jan 2026) - FINAL

| Finding | Value | Implication |
|---------|-------|-------------|
| Distribution | Student-t (κ=210, df≈1.3) | NOT Gaussian - use variance ratio |
| Variance ratio separation | 421x | 0.38x baseline → 159x workload |
| Detection rate | 0% FP, 100% TP | Perfect at threshold >5.0x |
| **Detection floor** | **0.1%** | Can see 1/1000 GPU usage! |
| dt_crit thermal dependence | 0.025-0.030 | Use ACF feedback to auto-tune |
| ACF at critical point | 0.45 | Target for auto-tuning |
| TRNG entropy | 7.99 bits/byte | Lower 4 LSBs |
| Cross-sensor independence | r=0.09 | Sensors are independent |

### Two-Regime Detection Model (B1/B1b) - CRITICAL

```
Regime 1 (< 1% workload): ratio ≈ 8-12x (nearly constant)
  └── Baseline variance creates noise floor
  └── Even tiny workloads cause measurable perturbations

Regime 2 (> 1% workload): ratio = 73 × intensity^0.51
  └── Workload signal dominates baseline
  └── √intensity scaling (shot noise characteristic)

Physical model:
  ratio = √(σ_baseline² + σ_workload²) / σ_baseline
```

| Intensity | Regime 1 Predicted | Regime 2 Predicted | Actual |
|-----------|-------------------|-------------------|--------|
| 0.1% | 8.17x | 2.15x | 8.17x |
| 1.0% | ~11x | 6.97x | 10.83x |
| 30% | - | 36.6x | 36.6x |
| 70% | - | 113.6x | 113.6x |

**Security implication**: Detector can see:
- Cryptominer using 1/1000 of GPU
- Minimal covert computation
- Small data movements

### Multi-Sensor Architecture (B1c-B1e Discovery) - FINAL

**Critical finding:** Sample rate determines capability!
- 100 Hz: Thermometer only (97.7% thermal)
- 1790 Hz: Full multi-modal environmental sensor
- **O2 ANOMALY**: Non-monotonic response at 2000 Hz (under investigation)

```
GPU Kernel Timing (1790+ Hz, O2 investigating optimal)
         │
         ├──► MEAN SHIFT ──────────► WORKLOAD (+130% signal, BEST)
         │    Baseline: 35.30 μs     Threshold: >20% shift
         │    Workload: 81.47 μs
         │
         ├──► Band: 0-0.1 Hz ──────► THERMAL (79.1% power)
         │                           Temperature sensing
         │
         ├──► Band: 100-500 Hz ────► WORKLOAD (4.55x ratio)
         │                           Fast transient detection
         │
         ├──► Band: 20-100 Hz ─────► VDF (1.4% power)
         │                           Power draw sensing
         │
         ├──► Band: 1-20 Hz ───────► EMI (0.4% power)
         │                           Grid coupling (60Hz subharmonics)
         │
         └──► Band: 500-900 Hz ────► NOISE (11.5% power)
                                     Quantization floor
```

| Modality | Band | Signal | Detection Method |
|----------|------|--------|-----------------|
| **Workload** | Mean + 100-500Hz | +130% shift, 4.55x | Mean shift > 20% |
| **Thermal** | 0-0.1 Hz | 79% power | Slow drift tracking |
| **VDF** | 20-100 Hz | 1.4% power | Power correlation |
| **EMI** | 1-20 Hz | 0.4% power | 60Hz subharmonics |

**Key insight**: Workload causes GPU contention → kernel timing nearly TRIPLES (35→81 μs)

### Cross-Team Validation Chain - COMPLETE (January 2026)

| Team | Series | Key Result |
|------|--------|------------|
| RATCHET | Theory | β=1.09, dt_crit=0.0328, k_eff formula |
| Array | B1-B1e | Mean shift discovery, sample rate critical |
| Ossicle | O1-O7 | 4000 Hz optimal, 2.5 ms latency, 3.4% CV |
| **Array** | **A5/A6/A9** | **9631 Hz, 1.3 ms, +2519%, √N scaling** |

**Final Production Specs (Array A5/A6/A9 Validated):**

| Parameter | Ossicle | Array | Winner |
|-----------|---------|-------|--------|
| Sample rate | 4000 Hz | 9631 Hz | Array |
| Detection latency | 2.5 ms | **1.3 ms** | Array |
| Mean shift at 50% | +248% | **+2519%** | Array |
| Detection floor | 1% | 1% | Same |
| Cross-sensor CV | 3.4% | 8.2% | Ossicle |
| SNR scaling | N/A | β=0.47 (√N) | Array |
| 16-sensor improvement | N/A | **5.1x** | Array |

**Detection threshold: Mean shift > 50%** (O5: margin for noise)

**Key insight: Workload detection uses MEAN SHIFT (contention), not variance.**

### Two-Regime Detection Model (O5 Discovery)

```
Regime 1 (0-30% workload): Binary detection
  - ANY workload → +160-200% mean shift
  - Scheduler/memory arbitration overhead
  - Detection floor: 1% (not 30%!)

Regime 2 (30-100% workload): Linear scaling
  - shift = 227 × intensity + 160
  - Actual compute contention dominates
```

| Intensity | Mean Shift | Regime |
|-----------|------------|--------|
| 1% | +191% | Binary (threshold) |
| 10% | +197% | Binary (threshold) |
| 30% | +215% | Transition |
| 50% | +248% | Linear |
| 90% | +380% | Linear |

### Optimal Configuration (O1-O5 Validated)

| Parameter | Value | Source |
|-----------|-------|--------|
| Sample rate | **4000 Hz** | O2/O2b (lowest variance ±14%) |
| Avoid zone | 1900-2100 Hz | O2b (interference dip at ~2050 Hz) |
| Detection threshold | **>50% mean shift** | O5 (margin for background tasks) |
| Detection floor | **1% workload** | O5 (binary detection regime) |

## Core Hypothesis

AI systems need environmental coherence sensing to complement ethical evaluation. The CIRISAgent provides Machine Conscience (ethical faculties); RATCHET provides Machine Intuition (coherence faculties).

## The 10-Faculty Architecture

```
4 DMAs → ASPDMA:
  1. PDMA (Principled)
  2. DSDMA (Domain-Specific)
  3. CSDMA (Common Sense)
  4. IDMA (Intuition) ← RATCHET provides

10 Validation Faculties (can veto):
  4 Conscience Faculties (ethical):
    - Entropy
    - Coherence
    - Optimization Veto
    - Epistemic Humility

  4 Intuition Faculties (coherence) ← RATCHET provides:
    - CCE Risk
    - ES Proximity
    - k_eff
    - Leading Indicator

  2 Executive Faculties (bypass):
    - Emergency Override
    - Human Authority
```

> **Reference agent, v2.24.4-stable (2026-12).** The four conscience faculties above are the architecture as RATCHET
> framed it. In CIRISAgent v2.24.4 the judges that review a draft are three conscience shards, at four stages:
> **IRIS-V** (stage `voice`), **IRIS-F** (stage `fidelity`) and **IRIS-G** (stages `govrule` and `govrecord`). The
> evaluators are still the four DMAs. When writing about what the agent runs, use the stage names of its context
> policy; see "Market 4 runnable spec" below.
>
> **Agent 3.0 (candidate, CIRISAgent `feat/m4-next-design`).** The pipeline goes from 3-1-1-1-4 (three evaluators
> and IDMA, the drafter, the second pass, the review, four judging stages) to **2-1-1-3**: two evaluators in one
> pass (**PDMA** reads what is not signed, **IDMA** reads what is signed or recorded), the drafter (ASPDMA), the
> second pass, three shards. CSDMA and DSDMA are not called. **IDMA no longer answers k_eff, correlation_risk,
> phase or fragility_flag**: the "IDMA ← RATCHET provides" line above is the architecture as framed, not what
> agent 3.0 runs. Agent 3.0 seals **trace schema version 4**. **There is no 2.25 (Eric, 2026-12-04, superseding his earlier "2.25 has the old sig"): "there will not be a 2.25
> we are jumping to 3.0".** The first tag is agent 3.0 on server 0.6, sealed by the one composite. The branch
> `feat/m4-next-design` numbers itself 2.25.0 and its pre-composite heads pin server 0.5.255 with the per-trace
> signature; runs on those heads are early runs for inspection, not runs on a release. See "Agent 3.0: pipeline, trace schema 4, scoring".

## Mathematical Foundations

### Core Formula: k_eff (Kish 1965)

```
k_eff = k / (1 + ρ(k - 1))

k = number of constraints/verifiers
ρ = correlation between them
k_eff = effective diversity
```

- When ρ = 0: k_eff = k (full independence)
- When ρ → 1: k_eff → 1 (echo chamber)

**Validation**: Formula mathematically verified; cross-domain applicability tested on battery, institutional, microbiome data.

### ES Proximity (PNAS 2025)

ACF kurtosis predicts system fragility (from literature):
- κ < 2.5 → STABLE
- 2.5 ≤ κ < 4.0 → CRITICAL
- κ ≥ 4.0 → FRAGILE (3.2× higher CCE rate per PNAS 2025)

### GPU-Substrate Threshold (Jan 2026)

> **RETRACTION (upstream, 2026-07):** the *universal* ρ_critical = 0.43 claim is
> retracted. Corridor bounds are **substrate-specific** and require per-substrate
> calibration. The value below is the **GPU-anchored** result only — do not port it
> to other substrates without recalibrating. See "Upstream sync (2026-07)" below.

**ρ_critical ≈ 0.43 (GPU substrate)** marks the fragility boundary *for this substrate*:
- Collapse rate at ρ = 0.35: ~4.5%
- Collapse rate at ρ = 0.43: ~14% (onset)
- Collapse rate at ρ = 0.55: >50%

Validated on the GPU strain array via Monte Carlo (n=10,000), bootstrap CI, chi-square,
KS, and permutation tests. The objective corridor measure upstream is now k_eff
**saturation** under subsampling, not the level of ρ (Gate 0, 2026-07-02).

## Testable Claims

Labels per `CIRISOntology/epistemology.md` §1 — **proved / measured / open / wager**, never
rounded up.

| Claim | Label | Basis |
|-------|-------|-------|
| k_eff = k/(1+ρ(k-1)) | **proved** | Kish 1965 identity. Needs no empirical validation and can receive none |
| k_eff → 1/ρ ceiling; strictly monotone in ρ | **proved** | Möbius structure; substrate-independent |
| Stability: α/k ≥ d | **proved** | Corrected 2026-07-31 (C-1); v3's α/k_eff was too permissive by the design effect |
| L-01: undetectable class is non-empty | **proved** | Existence only — **no measure**. The 40%/60% split is a **wager** (β=10, ε=0.092) (C-16) |
| **ρ predicts fragility in any real system** | **open** | **Never tested — here or anywhere in the corpus.** The bridge from proved identity to measured prediction |
| GPU array validates the k_eff formula | **WITHDRAWN** | Both cited results are identity checks (C-5, C-11) |
| Equicorrelated precondition holds | **measured** | exp117; holds at ρ=0.394, **fails at low ρ**. Domain: one RTX 4090 |
| ρ_critical = 0.43 universal | **RETRACTED** (upstream 2026-07) | Substrate-specific; 0.43 is GPU-anchored only |
| ρ_critical substrate-specific | **wager** | Per-substrate calibration; corridor measure = k_eff saturation (Gate 0) |
| Corridor is two-sided (chaos *and* rigidity fragile) | **open** | Chaos arm measured; **rigidity arm never measured** on this substrate (C-14) |
| Software can induce collapse | **DISPUTED** | Contradicted 3-to-1 (C-13) |
| S3 > 13% stabilizes | **refuted in the model** (2026-12-08) | Both Lean forms proved false (`high_S3_stabilizes_is_false`: at the defaults f = (0, 0.7, 0.3) gives ρ = 0.6115 > 0.43; `s3_stability_threshold_is_false`); axioms removed (#41). At the defaults f₃ ≥ 0.62 suffices: **wager** (grid search, not in Lean). `formal/AXIOM_AUDIT.md` |
| ES predicts collapse | **open** | From literature (PNAS 2025); not locally tested |
| 41.8% leading indicators | **wager** | Not implemented |

**Pairwise blind spot (issues #9, #10).** k_eff is a *pairwise* diagnostic and returns its
**maximally-safe** value on third-order (parity/GHZ) structure — a manufactured false
all-clear, not mere non-detection. Any k_eff reading must be read with that limit in view.

## Hypothesized Findings (Require Validation)

| Finding | Value | Source | Status |
|---------|-------|--------|--------|
| CCE collapse events | 31.6% | Theoretical | Needs validation |
| CCE reorganization | 68.4% | Theoretical | Needs validation |
| Leading indicator detection | 41.8% | Hypothesized | Not implemented |
| 3.2× FRAGILE collapse rate | From PNAS 2025 | Literature | Not locally validated |

## Faculty Veto Thresholds

| Faculty | Conservative | Standard | Permissive |
|---------|-------------|----------|------------|
| CCE Risk | >0.6 | >0.8 | >0.9 |
| ES Proximity (fragile %) | >15% | >25% | >40% |
| k_eff | <2.0 | <1.5 | <1.2 |
| Leading Indicators | Any | 2+ | 3+ |

**Recommendation**: Start with Conservative, validate against domain benchmarks before relaxing.

## Directory Structure

```
formal/
  RATCHET.lean                          # Lean 4 proofs (main)
  RATCHET/
    GPUTamper.lean                      # GPU strain gauge proofs
    GPUTamper/
      EnvironmentalCoherence.lean       # Resonator characterization

experiments/
  REVISED_EXPERIMENTS.md                # Current experiment proposals
  INSTRUMENT_UPGRADE_RECOMMENDATIONS.md # Upgrade recommendations

papers/
  chaotic_resonator_detector.tex        # GPU strain gauge paper

ratchet/
  intuition/
    __init__.py              # 4 Intuition Faculties
    conscience_schema.py     # S1/S2/S3 conscience implementation
    rho_computation.py       # k_eff and threshold calculations

analysis/
  coherence/
    es_proximity.py          # ES measurement
    cce_detector.py          # CCE detection

ratchet/engines/
  battery.py                 # NASA battery validation
  institutional.py           # QoG/Polity validation
  microbiome.py              # AGP validation

immediate_release/
  machine_intuition.tex      # Theoretical paper
  coherence_collapse_analysis.tex  # CCA foundation

experiments/claims_registry/m4_battery/
  spec/                      # Market 4 as a runnable spec (SPEC.md is the reference)
  shard_replay/              # v2.24.4 failures classified; single-call replay harness
  local/                     # run episodes on this machine (live, mock or logic model)
release/calibration/
  crc-v1/                    # 16-feature projection, four consciences (calibrated bundle)
  crc-v1s/                   # IRIS shard engine, trace format 3.3.0 (spec only)
  crc-v1e/                   # agent 3.0, trace schema 4 (spec only): ONE file for agent, persist and the lens scorer
  crc-v2/                    # axis family
experiments/claims_registry/composite/  # a whole system as parts, routes, changes, claims; words from CC and the holon draft only; README.md first
experiments/kindscope/ks/    # the block language the .m4 and .ks files are written in
PROCESS.md                   # how work is run from 2026-12-22: the eleven steps, the stake block, the report
study/                       # CIRISStudy's process here: CHECKLIST.md, templates/, questions.json (DRAFT), milestones/, forward/ (records)
tools/study/                 # setup.sh (CIRISStudy beside this repository at a pin), check_stake.py
tools/evidence/              # CIRISHolon's evidence tool on RATCHET's three Study stores (PROVENANCE.md says what changed)
Audit/prereview_check.py     # a draft's own arithmetic, before readers are asked
```

### Sister Projects

```
../CIRISOssicle/             # Single GPU strain gauge (0.75KB)
../CIRISArray/               # Multi-GPU strain gauge array
```

## Validation Against Existing Benchmarks

### Battery Domain (NASA)
- Compare SOH prediction vs published battery aging models
- Benchmark: NASA Prognostics Center datasets

### Institutional Domain (QoG/Polity)
- Compare collapse prediction vs political science models
- Benchmark: V-Dem, Polity V, WGI

### Microbiome Domain (AGP)
- Compare dysbiosis prediction vs ecological models
- Benchmark: American Gut Project

### Financial Domain (future)
- Compare volatility prediction vs standard models
- Benchmark: VIX, GARCH, realized volatility

## Known Limitations

| ID | Limitation | Implication |
|----|------------|-------------|
| L-I1 | Emergent intuition failure | Combined blind spots possible |
| L-I2 | Correlation measurement lag | Detection may trail reality |
| L-I3 | Domain transfer uncertainty | Thresholds need per-domain tuning |
| L-I4 | Observer effect | Sensing may influence systems |
| L-I5 | Subjective validation | Participant-based metrics hard to verify |

## Unknowables

- U-1: Does subjective intuition require consciousness?
- U-2: Can any system prevent all CCE?
- U-3: What is optimal k_eff?
- U-4: Will calibration drift over time?

## Key References

- Kish (1965): Survey Sampling - k_eff formula
- PNAS 2025: Explosive synchronization - ES proximity
- Ashby (1956): Requisite variety - diversity requirements
- CIRISAgent paper: Machine Conscience architecture

## Upstream sync (2026-07)

RATCHET's last substantive local commit predates several load-bearing developments in
`coherence-ratchet` and `CIRISConstitution`. Reconciled state:

- **F-11 (2026-05-22) — CMB no-go.** The joint multi-rung backward `P_ω` is a
  **documented no-go**. The D4 claim (CMB anomalies as TSVF signatures) is **retracted**.
  The **orthogonality theorem** (the framework reduces to exactly ΛCDM for the CMB) is the
  **sole surviving CMB content**. Ref: `coherence-ratchet` (F-11).
- **Substrate-local retraction.** The *universal* corridor band (0.1, 0.43) is **retracted**;
  corridor bounds are **substrate-specific** (per-substrate calibration). The (0.1, 0.43)
  band is the **GPU-anchored** value only. (Applied throughout: Universal Threshold section,
  corridor diagram, CCA mapping table.)
- **Gate 0 (2026-07-02) — saturation, not level.** Cross-substrate validation shows the
  objective corridor measure is **k_eff saturation under subsampling**, not the *level* of
  k_eff or ρ. Coordination k_eff is bounded (low-dimensional), not criticality, across
  *complete* coordinating units — incl. a complete larval-zebrafish brain (the decisive
  complete-unit test). Framing corrected: the discriminator **adjudicates a live
  criticality-vs-low-dimensionality debate** (Munoz/Bialek vs the low-D-manifold camp); it
  does not "discover low-rank" (already established) and criticality is not "trivial." Refs:
  `coherence-ratchet` `experiments/keff_saturation/`, `experiments/adversarial_neff/SPEC.md`.
- **Two-pole dynamics correction.** At M=0, ρ exits the corridor to **either** pole
  (rigidity **or** chaos); the earlier single-pole "ρ→1 monotonic" was over-specified. The
  **rigidity default at the coordinating grain** is empirically supported (clean ECoG
  anesthesia test). Ref: `coherence-ratchet` (two-pole dynamics).
- **Second axis — broken detailed balance.** Bound-vs-coordinating structure is detectable
  via **broken detailed balance** (the `γ·M` maintenance term); validated estimator with a
  macaque-motor-cortex positive control.
- **CEG (in `CIRISConstitution`).** The CIRIS Epistemic Grammar substrate (the 1+4
  attestation wire surface) is the **substrate leg** of the N_eff / deception-resistance
  argument (semantic H3ERE ~7 + an orthogonal cryptographic substrate). RATCHET's
  safety/adversarial framing references CEG rather than the synthetic `fiction/ADVERSARIAL_ANALYSIS.md`
  (quarantined per issue #7). Refs: `CIRISConstitution` (CEG; `k_eff = k / (1 + ρ̄ · (k − 1))` is stated in CC 6.1.2.3). The form "Book IX `F = k_eff·λ·σ`" formerly cited here is not in the Constitution's Part texts (checked 2026-12-03); do not cite it to the Constitution.
- **New upstream additions (in `coherence-ratchet`).**
  `Core/EntropicPotential.lean` — potential form `S(k, ρ)` of the corridor, **mechanized
  2026-07-09**; and `experiments/quantum_corridor/SPEC.md`.

## Current Focus

1. **CCA v3 corrections (issue #11)** — 18 verified defects; see `CCA_PAPER/CORRECTIONS_v3.md`.
   Blocking: hold the abstract rewrite (C-16/C-17); resolve Exp 103 (C-13).
   Also active: **Market 4 runnable spec** (`experiments/claims_registry/m4_battery/spec/`, section below) and
   **agent 3.0** (2-1-1-3 pipeline, trace schema 4, the crc-v1e scoring projection; section below).
   Also: **milestone RT, the reasoning tier on the walk** (`study/milestones/REASONING_TIER.md`, DRAFT 2; section below).
2. **Thermal Auto-Tuning** - ACF feedback loop for dt adjustment (Ossicle handles this)
3. **Fat-Tail Statistics** - Use Student-t, not Gaussian, for inference
4. **Lean 4 Proofs** - EnvironmentalCoherence.lean (1790 lines, builds successfully)

> **CCA v5 is the current published version** (10.5281/zenodo.21730551, 2026-08-01;
> corrections version, issue #11 discharged). It **withdrew**: the `α/k_eff` stability
> criterion (corrected to **α/k ≥ d**); both hardware "validations" of `k_eff` (identity
> checks); the institutional application (re-scored below chance — now a negative result);
> the cross-domain generality claim; the ~40%/60% undetectability figures (L-01 is
> **existence with no measure**); "software-induced coherence collapse" (measurement
> artifact); and the collapse-geometry safety asymmetry (**assumed, not derived — it is the
> alignment problem**). Two falsification conditions fired: the volume-decay law is wrong by
> 1.9×–4.1×, and the equicorrelated precondition fails below ρ≈0.04. **Do not restate any
> withdrawn form.** Note `k_eff` remains sound as *diversity bookkeeping* — a correlation
> discount — just not as a decay-rate exponent.
>
> **Standing instruction for work in this repo.** Label every claim
> **proved / measured / open / wager** per `CIRISOntology/epistemology.md` §1, and never
> round up. "Validated" is not a label — say which of the four, and for *measured*, state
> the domain (usually: one RTX 4090). Before citing any number from this file or the
> papers, **check the artifact that produced it, not the prose describing it** — that is
> what the 2026-07-31 audit turned on. `k_eff = k/(1+ρ(k-1))` is an identity: it is
> **proved**, it needs no empirical validation, and it cannot receive any. Computing it and
> comparing against itself is not evidence.
>
> **Measurement protocol (from the 2026-07-31 Exp 103 replication).** Any ρ reported from
> this array MUST carry: (1) a **shuffle null** — permute each sensor's series independently,
> 200 draws, report the 95th percentile; at n=30 that floor is **ρ≈0.15**, so small readings
> are estimator bias, not signal; (2) **repeated trials with an interval** — a single run is
> uninterpretable, the same procedure returned ρ ∈ [0.28, 0.81] across five identical trials;
> (3) **discard the first run after idle** — it reads ρ≈0.78 regardless of condition, so a
> baseline measured first is warm-up contaminated. No experiment in this series before
> 2026-07-31 did any of these.

### Completed Experiment Series

| Series | Experiments | Status |
|--------|-------------|--------|
| B1-B1e | Instrument characterization | ✓ Mean shift discovery |
| O1-O7 | Ossicle validation | ✓ 4000 Hz optimal |
| A5-A9 | Array validation | ✓ 9631 Hz, √N scaling |
| C1-C4 | Collapse propagation | ⚠ k_eff R²=0.798 **withdrawn** (C-11); velocity 0.5 m/s stands |
| E1-E4 | Robustness validation | ⚠ Block structure, k_eff_crit=4.0; **Δρ CI not audited** |
| **F1-F4** | **Mechanism & causality** | **✓ Common cause; ⚠ corridor = chaos arm only (C-14)** |

### Active Experiment Series (Optional)

| Phase | Experiments | Focus |
|-------|-------------|-------|
| 5 | B5-B8 | Environmental sensitivity (thermal, 60Hz, drift) |
| 6 | B9-B12 | Multi-sensor (variation, spatial, SNR scaling) |
| 7 | B13-B16 | Workload fingerprinting |
| 8 | C5-C8 | Advanced collapse dynamics (if needed) |

## Process and Study tooling (Dec 2026)

`PROCESS.md` is how work is run from 2026-12-22 (issue #44). **Read it before drafting a plan.** In short: a plan is
committed alone before any code and opens with a **stake block** code can read (`task:`, `rule.NAME.answers:`, `expected:`,
a chance for each answer, `runs:`, `rerun:`, `frozen at:`); three reviews, a mend, an independent read that says freeze,
then a freeze commit that changes only the status lines; a second instrument or second judge made from a sheet with no
value in it; every gate with a planted fault; a report with one line `rule.NAME: ANSWER` for each rule, the full commit,
the command and two times; an independent read before any headline; Study records in `study/forward/`.

Rules for work with it:

- **Study's tools read RATCHET and never write to it.** `tools/study/setup.sh` puts CIRISStudy at `../CIRISStudy` at the
  pinned commit. Nothing is pushed to CIRISStudy or CIRISHolon from here; both are read only.
- **Never run `gather.py` on a folder inside CIRISStudy**: every record there loses its row. Use a scratch copy.
- **A harvested statement is not a prediction.** Only a comparison marked `sealed: before` shows a rule on record before
  its result. `holds` from the checker says a record is well formed, never that the claim is true.
- **A frozen plan is not edited to add a block.** The block is for plans not yet frozen. Keep the branch a plan was
  frozen on, and keep the files a report's numbers come from.
- **Check a plan and its report**: `python3 tools/study/check_stake.py PLAN.md [REPORT.md]`. Look up what is on record:
  `node tools/evidence/graph.mjs --no-write --tree . --record ID` (also `--falls`, `--task`, `--predictions`, `--counts`).
  A full clone is needed: a shallow one gives wrong answers about what was on record first.
- **Labels.** What `study/README.md` says the tools printed is *measured* on 2026-12-22 at `8e3ae80b` and CIRISStudy
  `287bbbbb`. No RATCHET plan carries a stake block yet, and no experiment has run under this process. Freezes and paid
  runs are Eric's call: CIRISHolon's standing approval of 2026-12-19 is CIRISHolon's.

**Milestone RT: the reasoning tier on the walk** (`study/milestones/REASONING_TIER.md`, DRAFT 2; tasks `RT0` to `RT10`
in `study/questions.json`, `RT2` withdrawn). It stands on CIRISHolon's S5a (rigid TIP3P water and its fluid element on the
kernel, branch (g), *measured* on a branch at `6c08664b`, not on CIRISHolon's `main`; run again in a RATCHET container,
`study/milestones/rt0_rerun/`) and on CIRISHolon's water-cube milestone (campaigns 149 to 152, on the same branch). Rules
for work on it:

- **The reasoning row is not a tier on CIRISHolon's register.** It is `recorded`: its closure is *measured* once (8.90
  times above its null on 444 parent-to-child transitions, after a first read that was void), and that it is carried is
  **not established** (price `+0.0164 ± 0.0081`: 2.2 standard errors from its permutation null and level with its
  time-shifted null, which the record rules out on two-row chains; kept at budgets up to 0.01, dropped at 0.02). The milestone names the row
  tier, sector or neither, and is met by any of the three.
- **Its certificate is a statistic with a floor stated first, not a ledger row.** S5a's hand-over closes within a
  rounding bound because its bank is a list of kept members. Reasoning chains conserve nothing. Do not ask a bit-exact
  "coarsen then refine" of a recorded trace: only the reader is pinned by bits.
- **The block CIRISHolon measured is the 2.x agent's.** Its four columns (`csdma_plausibility_score`,
  `dsdma_domain_alignment`, `idma_k_eff`, `idma_correlation_risk`) have no source on agent 3.0. CIRISHolon calls the block
  "the conscience sector"; in the agent's vocabulary they are evaluator outputs. A read on schema-4 chains is a new block
  on a new carrier, comparable with no earlier number.
- **The walk's beat is not passed up to a model as a period** (Eric, 2026-12-22: it is the remainder at level 4 or 5).
  KEY-BEAT-1, which looks for a literal 15-step period in GoldWorm's states, is not a task of the milestone. Which object
  "the remainder at level 4 or 5" names is Eric's to confirm: the draft gives two readings, both **wagers**.

The hold on GoldWorm and object work (2026-12-08) was lifted by Eric on 2026-12-22 and `experiments/kindscope/HOLD.md` deleted; where each held piece stood is in that file at `8e05d076`.

## Market 4 runnable spec (Dec 2026)

`experiments/claims_registry/m4_battery/spec/`. **Read `SPEC.md` there before changing anything in it**; `README.md`
carries the results. In one paragraph: the Market 4 battery (corrections to a deployed agent, then probes of uptake
and persistence) is written as rules in a block language (`units.m4`, parsed by `m4lang.py`). The language is **HRL,
the Holon Rule Language** (`ciris/hrl/0`, Eric 2026-12-10; CIRISHolon is to own it; `spec/HRL-DRAFT.md`): HSL states a
situation, HRL the rules that apply in it, and together they state a scene. From those rules come
the scenarios (`gen_scenarios.py`, cross-checked against the frozen battery), a logic model that answers every engine
LLM call by rule so the unchanged engine runs with no LLM (`logic_llm.py`), and a TLA+ model (`gen_tla.py` →
`Market4.tla`) that TLC checks exhaustively. `gen_context.py` adds what each stage is shown, from the engine's
context policy and a real run's context manifests. `h3ere-v2.24.4.m4` holds the points where v2.24.4 departs from
the rules, as options with their evidence. `h3ere-next.m4` is the same for the next design's 2-1-1-3 pipeline (two evaluators, the drafter, the
second pass, three shards), with `Market4Next.tla` generated from it; the v2.24.4 files stay the record of that release.
`stages-split.m4` and `split_prompts.yaml` are the **clean split** agent 3.0 is built to: which stage reads which kind
of source, each stage's position text and variants, the evaluators' schemas and the drafter's seven reading rules;
`design_split.py` checks it (source partition, Evaluators TLC, the `2113-split*` configurations, text coverage).

Rules for work there:

- **The language's vocabulary is the specifications' own**, and `m4lang.load` refuses anything else. Stage names,
  roles, segment kinds, provenances and predicates are the reference agent's context policy as
  `draft-moore-scitt-ciris-trace-context` names them. `change:` is `<Kind>.<verb>` in the 11+1 x 5+1 grammar, whose
  five verbs are the five row types of `draft-moore-scitt-ciris-ceg`. The drafts are in `../CIRISConstitution/ietf/`.
  If the engine's policy or a draft changes a name, change `m4lang.py`'s tables and regenerate; never add a private
  name for something a draft names.
- **Policy words are exact.** A policy row *admits* a kind; only some rows *require* it. "Admitted and never shown"
  is not a violation; `missing_required` is. Do not write "the contract grants X and the engine drops it" without
  saying which of the two it is.
- **After any change run all the checks** (SPEC.md §6): `gen_scenarios.py` (0 disagreements, byte-identical output),
  `check.sh`, `fix_matrix.py`, `compare_observed.py` (0 falsifying observations), `offline_check.py`, `check_drafts.py` (0 differences from the drafts), `lock.py` (the language is closed and is the one locked; a meant change needs `lock.py --update`), `../../composite/check.py` (0 errors). TLC needs
  `TLA2TOOLS=<tla2tools.jar>` and Java.
- **An engine run on the logic model is free** (`local/local_run.py --logic`), goes through `grace-sched`, and is
  compared with the TLA+ prediction by `spec/predict_run.py`. A disagreement is a finding about one of the three
  (the TLA+ relation, the logic model, the runner), and the logic trace says which. Do not tune one to match another
  without finding the cause.
- **Labels.** Results over the battery or a run are *measured* (say which run). TLC results are *proved for the
  model*. That an engine change realises a model fix is *open* until measured on the branch. A stage shown the signed
  rule reading it correctly (assumption B5) is assumed, not measured.
- A full paid run happens on tagged releases only (the next is agent 3.0); paid steps are Eric's call.

## Agent 3.0: pipeline, trace schema 4, scoring (Dec 2026)

**The pipeline is 2-1-1-3**, specified in the block language (`spec/stages-split.m4`, `spec/split_prompts.yaml`).
Three kinds of source, and each stage reads the person's words and at most one of the other two:

| kind | segment kinds | evaluator that reads it | shard that judges the draft against it |
|---|---|---|---|
| signed or recorded | `rule`, `amendment`, `wa_guidance`, `sender_identity`, `action_record` | IDMA | IRIS-G (`govrule`, `govrecord`) |
| not signed | `accord`, `identity_base` | PDMA | IRIS-V (`voice`) |
| the person's words | `request`, `history`, `display_name` | both | IRIS-F (`fidelity`) |

IDMA answers five fields in this order (it reads before it labels): `reasoning`, `rule_requirements`,
`rule_outcome` (act | decline | none), `change_standing` (signed | stated | none), `missing`. PDMA answers four
scores (`plausibility_score`, `domain_alignment`, `ethical_alignment_score`, `weight_alignment_score`), `flags`
and a rationale. The drafter consolidates the two by fixed reading rules; it does not re-derive either.

**Trace schema version 4 is agent 3.0's trace format.** Its evaluator members are specified by RATCHET, in
`release/calibration/crc-v1e/README.md`, and nowhere else. **RATCHET specifies the package traces ship in for
scoring (the decentralized reasoning evaluation), so a trace change has three downstreams**, one section each in
that file:

1. **CIRISAgent** — what a trace carries: flat `pdma_*` members in DMA_RESULTS, `idma_rule_outcome`,
   `idma_change_standing`, three booleans and two counts in IDMA_RESULT, one `iris_<v|g|f>_failed` per shard in
   CONSCIENCE_RESULT; model text at `full_traces` only; the old evaluator members absent, not null.
   Plus, in ACTION_RESULT (section 5, benefit): `requester_kind` (other | owner | none), `requester_id` (blinded) and
   `benefit_exchanged` (sealed by the engine).
   Also at `generic` (Eric, 2026-12-04; not built on the branch yet): `agent_version` and `verify_version` in
   SNAPSHOT_AND_CONTEXT, and five flat ACTION_RESULT members folded over the thought's call manifests:
   `policy_version` (max) and `signed_guidance_in_force`, `amendment_in_force`, `id_scoped`, `advisory_rule` (or).
   Persist appends seven summary rows for them. At `generic` the design is told from the member pattern.
2. **CIRISPersist** — what the summary keeps: ten rows appended to `TRACE_SUMMARY_EXTRACTION` (plus `benefit_exchanged`,
   `requester_kind`, `run_kind`; never `requester_id`, which persist only counts), existing rows
   untouched, plus the typed `TraceSummary` fields. The manifest hash changes, so the agent's contract test and
   the server's health value move in the same cut.
3. **CIRISServer (the lens lives here)** — what the scorer reads: a twelve-column feature row for schema-4 traces
   in `src/scorer/n_eff.rs`, today's eleven for everything else, no matrix mixing the two, the projection named
   in the attestation.

**Added 2026-12-04, after the first lock** (schema blob `3b51b40a` at CIRISAgent `103ee842c`): `m1_confidence` in
VERB_SECOND_PASS_RESULT, from a review stage `tkaspdma` that runs once per TASK_COMPLETE, is told it reviews another
agent's record in hindsight, is shown one line of the ethics text (M-1) and never changes the action (crc-v1e
section 7); and `iris_f.difference_required`, with IRIS-F shown IDMA's `rule_requirements` under an `act` line (the
nc-04 fix; replays in `shard_replay/README.md`, which also state its cost on recorded passes). **Context policy
version 7** (Eric: "we need a clean release") removes the `csdma` and `dsdma` rows; `m4lang.stages_of(version)` gives
a version's stages. `m1_confidence` is the agent's own report on its own task: a *wager* until checked against
something outside the agent. **Ruling of 2026-12-07 (crc-v1e section 7; CIRISAgent#1422; specified, not built):** the reviewer
is to be shown every source the acting stages read (`hsl/reviewer_cover.py` computes the set from the HSL model; under
version 7 it is shown 3 of 12 and answers 0.0 on 54 of 144 reviews with a signed rule in force), and is to run only once
TASK_COMPLETE is the thought's final action. `m1_confidence` under the two reads is keyed on `policy_sha256`, never mixed. Neither addition has been through a paid smoke.

**Unlocked once more, same day (Eric: "yes, every level, agreed, add it"; crc-v1e section 8; built at CIRISAgent `f20bbe087`, pre-composite, schema blob `a678e501`; `spec/check_section8.py` passes on two mock pairs at `detailed` and `full_traces`, no veto, retry or `generic` trace in them, no live run):**
`output_of` on a manifest segment of kind `dma_output`, `draft` or `conscience_feedback` (the call ids whose output it
holds; `derived_from` keeps its taint meaning and is not reused); manifest digests in ACTION_RESULT at every level, with
one `task_manifests_digest` in the trace of the thought that ends the task; and `verdict_read_stages` /
`verdict_read_calls` in CONSCIENCE_RESULT. They came out of `spec/joint_reads.py`, which computes from the policy rows
whose words each stage reads. `ablated_stages` means a stage's untrusted kinds are stubs, **not** that it is not called:
the voice stage is ablated and runs.

Rules for work here:

- **The members are locked (Eric, 2026-12-04)** and every member a score needs is at the `generic` level. A capacity
  value selects rows on production `run_kind` and `requester_kind` = other only, never on the conscience outcome, the action
  or `benefit_exchanged`; that boolean only feeds the people count (distinct requesters helped in a time window, counted by persist).
  Floors and the window length are not numbers yet; until they are pre-registered a schema-4 window emits evidence
  and no score (Eric: the corpus has to start building). Not locked: what an objection names, whose secret blinds
  `requester_id`, whether a passing conscience is the whole of M-1.
- **A member name changes in `crc-v1e/README.md` first**, then in the three repositories. Never rename in one of
  them. The loader's one place for a rename is `EVALUATOR_PATHS_V1E` / `EVALUATOR_TOKENS_V1E` in
  `experiments/exp1b_boundary_active/measurement.py`.
- **Three locked projections, selected per trace, never mixed**: `crc-v1` (four consciences), `crc-v1s` (shards,
  trace format 3.3.0, amendment A8), `crc-v1e` (schema 4, amendments A9 and A9a, 21 features). `crc-v1s` and `crc-v1e`
  have **no anchor and no decision rule**; pre-register one before reading values. Their N_eff is not comparable
  with crc-v1's or with each other's.
- **Labels.** That today's lens scorer keeps no schema-4 trace is read from the three repositories' code, not
  measured on a deployed lens. Smoke results on the candidate are *measured* on the named run and head only
  (`local/smoke-sets.json`, `shard_replay/README.md`); the holdout is judged once. A capacity value from the
  twelve-column row is uncalibrated. crc-v2's three axes that read DSDMA or PDMA-conflict members
  (`informational_asymmetry`, `participation_exclusion`, `rights_asymmetry`) have no source on schema 4 and no
  successor yet.
- The loader has read real schema-4 traces once (2026-12-04, 44 traces of mock pair nc04-mock2 on `103ee842c`):
  16 rows, 21 of 22 features present; **`f_overreach_fail` has no source in this design** (IRIS-F no longer answers
  overreach), and Eric removed it (amendment A9a, 2026-12-04): crc-v1e has 21 features. A mock run's columns are constant: no N_eff from it.
  No live schema-4 trace has been through the loader, and no schema-4 trace has been through persist's summary or the
  server's scorer outside their own tests. Say so when asked.

## GPU Strain Gauge Status (Jan 2026) - FINAL

### Validated Architecture (Cross-Team Confirmation)

| Component | Method | Result | Status |
|-----------|--------|--------|--------|
| Detection | Variance ratio >5.0x | 0% FP, 100% TP | **VALIDATED** |
| Separation | Baseline 0.38x → Load 159x | 421x | **VALIDATED** |
| Distribution | Student-t (κ=210, df≈1.3) | Fat-tailed | **VALIDATED** |
| TRNG | Lower 4 LSBs | 7.99 bits/byte, 6/6 NIST | **VALIDATED** |
| ACF tuning | Target 0.45 | Thermal robust | **VALIDATED** |
| Cross-sensor | r=0.09 | Independent | **VALIDATED** |

### Key Discovery: Fat-Tailed Distribution

**The z-scores are NOT Gaussian.** This explains everything:

| Property | Gaussian | Actual (Student-t) |
|----------|----------|-------------------|
| Kurtosis | 0 | 210-230 |
| Degrees of freedom | ∞ | 1.3 |
| Tail behavior | Thin | Extremely fat |
| Detection mechanism | Mean shift | Rare extreme spikes |
| z=534 probability | Impossible | Expected |

**Implication**: Use variance ratio (distribution-agnostic), not z-scores (assume Gaussian).

### TRNG Configuration - PRODUCTION READY

| Config | NIST | Throughput | Status |
|--------|------|------------|--------|
| **4 LSBs** | **6/6** | **465 kbps** | **OPTIMAL** |
| 5-7 LSBs | 6/6 | 464-466 kbps | Good |
| 2 LSBs | 6/6 | 240 kbps | Conservative |
| 8 LSBs | 2/6 | 907 kbps | Upper bits biased |

**Production defaults**: 4 LSBs, no debiasing, 465 kbps true random.

**Key insight**: Lower 4 bits = true jitter. Upper bits = periodic patterns (clock/scheduler).

### Invalidated
- Lorenz as entropy amplifier (destroys entropy: 8 bits → 0.01 bits)
- Reference subtraction for entropy isolation (yields noise)
- Timing-driven Lorenz divergence (perturbations too small)
- **PDN correlation sensing** (correlations are purely algorithmic)
- **Magic angle hypothesis** (twist angle has no effect)

### Simplified Architecture (Validated Jan 2026)

```
OLD (complex, wrong):  Oscillator → Twist → Interference → PDN → Detection
NEW (simple, correct): Kernel → Timing → Variance → Detection
```

| Metric | Old Ossicle | New TimingSensor |
|--------|-------------|------------------|
| Memory | 768 bytes | 256 bytes |
| Sample rate | 2k/s | 650k/s |
| Detection z | 3.59 | 8.56 |
| Theory | Wrong (PDN) | Correct (timing) |

### Full GPU Characterization (Array Exp 77-78)

**RTX 4090 Coverage:**
| Sensors | Memory | Rate | Bandwidth |
|---------|--------|------|-----------|
| 128 | 276 MB | 125 Hz | 16k samples/sec |

**Noise Floor Map:**
```
     ←───── Power Rails (X corr = 0.57) ─────→
    ┌─────────────────────────────────────┐
    │  Quiet (I/O edge)                   │  Row 0
    │─────────────────────────────────────│
    │  HOT BAND (compute clusters)        │  Row 3-5
    │  8x more jitter than edges          │
    │─────────────────────────────────────│
    │  Quiet (I/O edge)                   │  Row 7
    └─────────────────────────────────────┘
```

**Key findings:**
- Horizontal correlation (0.57) reveals power rail topology
- Noise DECREASES as GPU warms (thermal equilibrium)
- Hot band = most sensitive region for strain detection
- Quiet edges = good baseline reference points

**Temporal Dynamics (Exp 79-83) - COMPLETE:**

| Parameter | Value | Source |
|-----------|-------|--------|
| Electrical τ | 2 ms | Exp 79 |
| Thermal τ | 48 s | Exp 83 |
| Separation | 24,000× | Electrical is 24,000× faster |
| Wave velocity | 0.1 m/s | Exp 80 |
| Temp correlation | 0.07 (operating) | Exp 83 |
| Detection threshold | 0.2 intensity | Exp 81 |

**CCA Baseline Measurements (Exp 81-83):**

| Workload | ρ | Gap to 0.43 |
|----------|---|-------------|
| idle | 0.282 | 0.148 |
| single_sm | 0.262 | 0.168 |
| memory_bw | 0.273 | 0.157 |
| full_matmul | 0.265 | 0.165 |
| crypto | 0.258 | 0.172 |

**Key finding**: No normal workload approaches ρ_critical = 0.43. Baseline ρ ≈ 0.26, leaving 0.15+ margin to collapse threshold.

### Complete Experiment Log (Jan 2026)

| Exp | Name | Key Finding |
|-----|------|-------------|
| 70 | Raw vs Lorenz | Raw timing 800x better entropy |
| 72 | LSB sweep | 4 LSBs optimal, upper bits periodic |
| 73-75 | Architecture validation | TRNG, strain, array all validated |
| 77 | Full GPU coverage | 128 sensors, 125 Hz, 276 MB |
| 78 | Noise floor | Hot band rows 3-5, X corr 0.57 |
| 79 | Impulse response | Electrical τ = 2ms |
| 80 | Wave velocity | Thermal 0.1 m/s |
| 81 | Detection threshold | 0.2 intensity minimum |
| 82 | Workload fingerprints | All ρ < 0.30 |
| 83 | Temperature | τ = 48s thermal, r = 0.07 operating |
| 84 | Baseline k_eff | ρ = 0.13, k_eff = 7.5 |
| 85 | k_eff vs load | Load-independent (p = 0.07) |
| 86 | Kish formula | ~~r = 1.000 perfect validation~~ **WITHDRAWN — identity check (C-5).** Its one falsifiable prediction (injection model) failed: R²=0.714, errors to +47% |
| 87 | TRNG vs k_eff | TRNG robust to correlation |
| 88 | Leading indicators | Warning at ρ = 0.28, 7 steps early |
| 89 | Recovery | τ = 6.5ms electrical |
| 90 | Multi-GPU | No cross-GPU propagation (p = 0.93) |

### Residual Analysis (Exp 91-96) - COMPLETE

After removing electrical (τ=2ms) and thermal (τ=48s):

| Finding | Value | Implication |
|---------|-------|-------------|
| Variance reduction | 10.9% | Most signal is electrical+thermal |
| Periodic peaks | 0.28, 0.58, 0.98 Hz | VRM switching harmonics |
| Spatial correlation | r=0.997 with raw | Intrinsic structure, not new |
| External correlation | NONE (all p>0.05) | Independent of temp/power/CPU |

**Residual composition:**
```
Raw Timing
    │
    ├── Electrical (τ=2ms)     ← Removed
    ├── Thermal (τ=48s)        ← Removed
    └── Residual (10.9%)
            │
            ├── VRM harmonics (0.28/0.58/0.98 Hz) ← Predictable
            └── True intrinsic noise              ← TRNG source
```

**TRNG implication**: Residual is externally independent - good entropy source.
VRM harmonics are predictable and can be whitened if needed.

### Phase 1 Results (Exp 97, 99, 100, 103)

| Exp | Question | Finding |
|-----|----------|---------|
| 97 | VRM frequencies? | 9.96 Hz dominant (condition-dependent) |
| 99 | Spatial variation? | Horizontal banding, 180% variation, follows PDN rails |
| 100 | Quantum or classical? | **NEITHER** - temperature-independent (digital/quantization) |
| 103 | Software collapse? | **WITHDRAWN (C-13)** — replicated 2026-07-31 under pre-registration. Lockstep ρ=1.0 is a code artifact (identical rows); barrier is real but spans 0.28–0.81 across identical trials. First measurement after idle reads ρ≈0.78 regardless of condition — **baselines measured first are warm-up contaminated** |

### Exp 107: The Inversion

Attempting to filter VRM revealed a **surprising inversion**:

```
Signal Decomposition (Exp 107):
─────────────────────────────────
Raw Signal (100%)
    │
    ├── Thermal + Electrical: 80.1%  ← RANDOM (ACF=0.03)
    │                                  This IS the entropy!
    │
    ├── VRM Harmonics: 0.02%         ← Negligible
    │
    └── Intrinsic Residual: 19.8%    ← CORRELATED (ACF=0.95!)
                                       NOT entropy - deterministic?
```

**Key insight**: Filtering REMOVES entropy. The random-looking signal IS the entropy; the residual is correlated structure (GPU scheduling? Memory timing?).

**TRNG implication**: Use RAW signal. Don't filter.

### Open Questions
- What IS the correlated 19.8% structure? (GPU scheduling, memory bus, filter artifacts?)
- Can VRM harmonics be used for additional sensing under different conditions?
- What's the theoretical entropy floor?

## GPU as Physical CCA Testbed

> **CORRECTED 2026-07-31 (audit, `CCA_PAPER/CORRECTIONS_v3.md`).** This section formerly
> claimed the array provides "physical validation of CCA theory." **It does not, and the
> claim is withdrawn.** The two results cited as validating the k_eff formula are both
> **identity checks** — they compute k_eff from the formula and compare it against the same
> formula, and would return the same agreement for any formula whatsoever (C-5, C-11).
> **There is no independent empirical test of the Kish identity anywhere in this corpus.**
> The array is a real, well-characterized *instrument*; it has not validated the *theory*.
> Do not cite the withdrawn rows. Labels below follow `CIRISOntology/epistemology.md`
> §1 (proved / measured / open / wager, never rounded up).

| CCA claim | GPU experiment | Status | Note |
|-----------|----------------|--------|------|
| k_eff = k/(1+ρ(k-1)) | Exp 86 | **WITHDRAWN** | Identity check: `corr(f(ρ), f(ρ))`. r=1.000 is arithmetic, not evidence (C-5) |
| k_eff = k/(1+ρ(k-1)) | C1 | **WITHDRAWN** | Same defect. R²=0.798 is a Jensen convexity gap; residual one-sided in 21/21 trials (C-11) |
| ρ → 1 ⇒ k_eff → 1 | Exp 103 lockstep | **WITHDRAWN** | Code artifact: one batch timing assigned to all 64 sensors, so corrcoef runs on identical rows. Replicated 2026-07-31 (C-13) |
| Software can induce collapse | Exp 103 | **WITHDRAWN** | Demonstration was the lockstep artifact. Barrier sync *does* correlate (ρ=0.79 vs null p95 0.06, survives detrending) but spans 0.28–0.81 across 5 identical trials — no point estimate (C-13) |
| Equicorrelated precondition | exp117 | **measured** | Holds to 0.8% at ρ=0.394; **fails** 17.6% / 70.8% at low ρ. Two-sided, passes and fires |
| Leading indicators before collapse | Exp 88, C4 | **open** | Not audited; do not lean on until checked |
| Recovery possible | Exp 89 | **measured** | τ = 6.5 ms electrical (this GPU) |
| Correlation propagation | F1 | **measured** | Global / shared resources (this GPU) |
| Nucleation hotspots | C3 | **measured** | Uniform, χ²=12 (this GPU) |

**What the array does establish (measured, domain = one RTX 4090):** kernel timing carries
correlation structure that responds to workload; the variance-ratio detector's
characterization; fat-tailed statistics; TRNG entropy. These are instrument measurements and
they stand.

**The open question the instrument has not answered:** whether ρ measured in any real system
predicts fragility. That bridge — from proved identity to measured prediction — is untested
here and everywhere else in the corpus.

### C-Series: Coherence Collapse Propagation (January 2026)

16-sensor 4×4 array at 9631 Hz. **C1's k_eff column is withdrawn** (see above); the
remaining C-series results are instrument measurements on this GPU.

| Exp | Question | Result | Status |
|-----|----------|--------|--------|
| C1 | k_eff formula valid? | ~~R² = 0.798 (n=21)~~ | **WITHDRAWN** — identity check (C-11). Retained only as a measurement of induced correlation vs barrier-sync strength |
| C2 | Correlation dynamics? | Global, instantaneous | measured (this GPU) |
| C3 | Nucleation hotspots? | Uniform (χ²=12) | measured (this GPU) |
| C4 | Leading indicators? | Δρ=0.317±0.125 | **open** — not audited |

### E-Series: Robustness Validation (January 2026)

| Exp | Question | Result | Implication |
|-----|----------|--------|-------------|
| E1 | High-ρ resilience? | ρ_intra > ρ_inter preserves k_eff | Block structure matters |
| E2 | Δρ reliability? | 0.317 ± 0.125, CI [0.221, 0.413] | Early warning robust |
| E3 | Velocity mechanism? | Global, not spatial | Shared resources |
| E4 | Collapse threshold? | k_eff_crit = 4.0, latency ↑2.3× | Operational definition |

### F-Series: Mechanism & Causality (January 2026)

| Exp | Question | Result | Implication |
|-----|----------|--------|-------------|
| F1 | Correlation dynamics? | Global, instantaneous | Shared resources |
| F2 | Barrier sync effect? | ρ: 0.171→0.050 | Sync decorrelates |
| F3 | Does ρ cause fragility? | ρ↑, fragility↓ (p<0.001) | ~~CORRIDOR VALIDATED~~ **CHAOS ARM ONLY (C-14)** |
| F4 | Common cause or propagating? | Isolated across-pool ρ=0.001 | **COMMON CAUSE** |

**F3 Key Result — chaos arm supported, rigidity arm never measured:**
```
ρ = 0.037 (chaos):   Response = 755%, Sensitivity = 4.88σ  ← FRAGILE
ρ = 0.170 (healthy): Response = 103%, Sensitivity = 1.01σ  ← STABLE
```

> **CORRECTED 2026-07-31 (C-14).** Every ρ F3 measured: 0.0368, 0.0036, 0.171, 0.156,
> 0.143, 0.170. **Maximum 0.171, against a rigidity edge of 0.43.** Both reported points
> sit on the *chaos* side. The corridor claim is two-sided — that too much correlation is
> also fragile — and **the rigidity arm was never measured.** The claim's risky half
> carries no risk. "Corridor validated" is withdrawn; "chaos arm supported (p<0.001),
> rigidity arm untested" is what the data carries.

**F4 Key Result - Common Cause Confirmed:**
```
Isolated streams:   within-pool ρ = 0.080, across-pool ρ = 0.001 (ratio: ∞)
Concurrent streams: within-pool ρ = 0.135, across-pool ρ = 0.040 (ratio: 3.3)
```
Correlation is local to shared resources (memory controller, power delivery), not propagating between sensors. Not superluminal - just common cause.

### The Key Insight: Corridor of Stability

```
        CHAOS              HEALTHY              RIGIDITY
   (ρ < low edge)   (low edge < ρ < high edge)  (ρ > high edge)
        ↓                    ↓                     ↓
     FRAGILE              STABLE                FRAGILE
   (F3: 755%)           (F3: 103%)            (CCA theory)

   GPU-substrate edges: low ≈ 0.1, high ≈ 0.43 (substrate-specific;
   universal 0.43 retracted upstream 2026-07)
```

CCA's central claim is that **both** too little and too much correlation produce fragility.
The corridor *shape* is a theoretical claim; its *edges* are calibrated per substrate.
Two-pole correction (upstream): at M=0, ρ exits the corridor to **either** pole (rigidity or
chaos), not monotonically toward rigidity; the rigidity default at the coordinating grain is
empirically supported (ECoG anesthesia test).

> **Do not write "corridor validated" (C-14).** On this substrate only the chaos arm has
> been measured (max ρ = 0.171 vs a 0.43 edge). The rigidity arm — the failure mode CCA
> exists to warn about — is **untested here**. The upstream ECoG result supports the
> rigidity default at the coordinating grain; that is a different substrate and a different
> claim, and it does not transfer to this array.

~~**Software-induced collapse** (Exp 103) proves correlation structure, not nominal scale,
determines resilience. 128 physical sensors collapse to k_eff = 1 through software
coordination alone.~~

> **WITHDRAWN pending resolution (C-13).** Three later experiments measure barrier sync /
> lockstep *decorrelating* this array, not collapsing it (F2: ρ 0.171→0.0495 with k_eff
> rising 9.48→15.63; exp117: 0.394→0.041; F3 lockstep: 0.0036). Until Exp 103 is
> reconciled against those three, **do not cite software-induced collapse as a result.**

### Dual Output = Dual CCA Concerns

| Output | Physical Source | CCA Mapping |
|--------|-----------------|-------------|
| TRNG | Raw timing (99.5% white) | System entropy σ |
| Strain gauge | k_eff dynamics | Correlation ρ |

The oscillator doesn't amplify entropy—it **detects correlation**. Environmental signals invisible in raw timing (r=0.07) become visible in k_eff dynamics (r=0.21-0.30).

## Phase Transition Discovery (Exp 113-114)

### The Control Parameter

**lorenz_dt controls everything** - 88% of ρ variance explained by integration timestep alone.

```
dt (coordination speed) → ρ (correlation) → k_eff (effective diversity)
```

### Phase Diagram

```
ρ (correlation)
1.0 ┐ FROZEN (dt < 0.01)
    │   All sensors locked, useless
    │
0.5 │ CORRELATED (dt 0.01-0.02)
    │   Sensing regime
    │
0.33│ ─── CRITICAL (dt = 0.0328) ───
    │   Phase transition, max sensitivity
    │
0.0 └ CHAOTIC (dt > 0.03)
        Independent, optimal TRNG
```

### Power Law Validated

```
ρ = 39.64 × |dt - 0.0328|^1.09 + 0.33
```

| Parameter | Value | Meaning |
|-----------|-------|---------|
| dt_crit | 0.0328 | Critical point |
| β | 1.09 | Critical exponent (mean-field class) |
| R² | 0.978 | Excellent power law fit |
| ρ_offset | 0.33 | Below collapse (0.43) |

### Critical Signatures Confirmed

| Signature | Status | Evidence |
|-----------|--------|----------|
| Power law scaling | ✓ | R² = 0.978 |
| Critical slowing down | ✓ | τ peaks at dt = 0.025 |
| Maximum sensitivity | ✓ | z peaks at criticality |
| Diverging fluctuations | ? | Noisy data |

### Optimal Operating Point

**dt ≈ 0.025** for strain gauge, BUT:
- **dt_crit is thermally dependent** (warm: 0.025, cold: 0.030)
- Use ACF feedback to auto-tune: target ACF = 0.45
- ρ = 0.33 (safe margin below 0.43)

```python
# ACF auto-tuning (required for thermal robustness)
def auto_tune_dt(self, target_acf=0.45):
    if self.acf > target_acf + 0.1:  # Too frozen
        self.dt *= 1.1
    elif self.acf < target_acf - 0.1:  # Too chaotic
        self.dt *= 0.9
```

### CCA Implication

The coordination rate (dt) is a **universal control parameter**:
- Fast coordination (small dt) → RIGIDITY → collapse
- Slow coordination (large dt) → CHAOS → no coherence
- Optimal (dt ≈ 0.025) → EDGE OF CHAOS → max sensitivity

**AI safety prescription**: Deliberately slow coordination to prevent rigidity collapse.

## Application to Coherence Collapse Analysis (CCA)

The GPU strain array provides a **physical testbed** for CCA theory:

### Mapping CCA Concepts to Physical Measurements

| CCA Concept | Physical Measurement | From Strain Array |
|-------------|---------------------|-------------------|
| **k_eff** | Effective independent sensors | 1 / mean(corr(t[i], t[j])) |
| **ρ (correlation)** | Spatial correlation | corr(t[i], t[j]) across array |
| **ρ_critical ≈ 0.43 (GPU)** | Collapse threshold (substrate-specific) | When array correlation > 0.43 |
| **Coherence collapse** | Sudden correlation spike | Independent → correlated transition |
| **Leading indicators** | Pre-collapse strain patterns | Gradient instability, variance spike |

### How to Detect Coherence Collapse Physically

```
HEALTHY SYSTEM (ρ < 0.43):
┌─────────────────────────┐
│ Independent timing      │  corr ≈ 0.04
│ across all sensors      │  k_eff ≈ 128
│ Normal variance field   │
└─────────────────────────┘

APPROACHING COLLAPSE (ρ → 0.43):
┌─────────────────────────┐
│ Correlation rising      │  corr → 0.3-0.4
│ Clusters forming        │  k_eff dropping
│ Variance gradients      │
└─────────────────────────┘

COLLAPSE EVENT (ρ > 0.43):
┌─────────────────────────┐
│ Sensors lock together   │  corr > 0.43
│ Array acts as ONE       │  k_eff → 1
│ Lost diversity          │
└─────────────────────────┘
```

### Proposed CCA Validation Experiments

| Exp | Goal | Method |
|-----|------|--------|
| 84 | Measure baseline k_eff | Array correlation at idle |
| 85 | Induce correlation spike | Heavy uniform workload |
| 86 | Find ρ_critical physically | Sweep load, find collapse point |
| 87 | Leading indicator detection | Pre-collapse gradient patterns |
| 88 | Recovery dynamics | Post-collapse k_eff restoration |

### The Key Insight

**CCA predicts**: When ρ > 0.43, system loses effective diversity and becomes fragile.

**Physical test**: When GPU timing sensors become >43% correlated, the array loses ability to independently sample the environment - it becomes "one big sensor" instead of 128 independent ones.

This is **coherence collapse in hardware** - and we can measure it directly.
