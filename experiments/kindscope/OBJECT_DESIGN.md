# OBJECT: how a "core shape" that traces one token's path could be built (design study)

Written 2026-12-08. A design study. **Nothing in it is new measurement.** It ran no model. Labels per
`CIRISOntology/epistemology.md` §1. A number marked *computed* is arithmetic from the tensor shapes in
`experiments/phone_engine/src/lib.rs` or from `path1.py`, under the stated bytes-per-weight assumption. A number marked
*given* is the project lead's phone budget, and nobody has measured it here. Every proposed mechanism is a *wager* until
it is staked.

## 0. The answer in one paragraph

Eric's idea has two parts. The first is to read only the path a token takes, which means skipping stored weights. The
second is to compute that path's weights live from a small core and the token's state, which means generating them.
Only the second is new, and it has a hard limit on the phone. A generator cheap enough to run on every weight is
structured: low-rank, dictionary-coded, seeded or trellis-coded. Applied to a token's state, such a generator folds
into the multiply, so it amounts to **compression**, and computed-code compression already exists (QTIP, SeedLM). The
part that cannot be folded away is **token-conditioned** generation, where the weights depend on the state. Written
out, that is a multiplicative layer: a hypernetwork, or fast weights. Qwen3.5-0.8B already does this in 18 of its 24
token mixers (the Gated DeltaNet state is a 128×128 fast-weight matrix per head, written per token).

The budget arithmetic (§2) bounds the gain. Generation can stretch each stored byte into about 2–3 effective weights,
not 10. To reach 180 MB per token, Qwen also needs skipping, and the skipping has to reach the output table and the
attention projections. At int4, those two parts alone are 275 MB, more than the whole budget, even if the MLPs cost
nothing (*computed*).

The ranked plan:
1. **GEN-1 on GoldWorm.** Does live, token-conditioned generation beat a static core of the same bytes? If not, the
   full idea reduces to compression, which is already done better elsewhere.
2. **QPATH-1 on Qwen.** How much can be skipped in the output table, the MLPs and the output side of attention, and
   what is left that would have to be generated?

## 1. What is measured (and what is not)

- **PATH-1** (*measured*: GoldWorm v6, 400 windows, `PATH1_RESULTS.md`).
  - At the generated position, one token's MLP path has a median width of 0.2 of the units within 0.01 nats.
    The lower quartile is 0.02 and the upper quartile 0.3. A random path needs 1.0.
  - A rank-32 linear predictor reading the state that enters each block finds a path of median width 0.3 (80th
    percentile 0.6), with recall 0.578 of the oracle's units at 0.2.
  - Heads are not narrow: 13 of 24 are needed.
  - Bytes read come to 0.81 of the full model: attention 0.885 M of 2.70 M parameters read in full, the MLP at 0.6,
    plus the predictor and the output table.
  - Units were zeroed, not regenerated.
- **READ-1** (*measured*, GoldWorm). What "drop the rest" means decides the answer. About the average state, one
  direction carries a word contrast for 13 of 13 pairs. About the origin (zero), it carries none. PATH-1 dropped units
  to zero. Nobody has measured skipped units filled with their mean (§5, line M in GEN-1).
- **FOLD-2** (*measured*, GoldWorm). A linear patch fitted to an already trained state cost 0.90 nats per byte, on a
  loss of 0.77, which is more than its random turns. The lesson for this design: predicting which units to read is
  cheap, while rewriting a trained state by fitted linear algebra is dear. The objects below are therefore fitted
  against the output (KL), not against the internals by least squares.
- **ORIGIN-1** (`PREREG_ORIGIN1.md`) is running and has no results yet. Its question matters here. If channel structure
  is made by training itself (its line L2), that part of the weights is generic and could come from a data-independent
  core, and only the data's part would need storing. This is *open* until it is scored.
- **CAL-Q1** (*measured*: one x86 processor, 215 positions, `CALQ1_RESULTS.md`). The float32 referee lane reproduces
  Qwen3.5-0.8B. Nothing about paths, sparsity or speed has been measured on Qwen.

## 2. The byte map and the budget arithmetic

**Qwen3.5-0.8B per decoded token** (*computed* from the shapes in `lib.rs`). Int4 is taken as 4.5 bits per weight with
group scales, 0.5625 bytes per weight; that is an assumption.

| part | parameters | share | int4 MB | can it be skipped per token? |
|---|---|---|---|---|
| output table (tied, 248,320 × 1024) | 254.3 M | 0.338 | 143.0 | yes, by screening rows (§7) |
| MLP (24 × 3 × 1024 × 3584, SiLU-gated) | 264.2 M | 0.351 | 148.6 | yes, by contextual sparsity (soft: SiLU is not ReLU) |
| Gated DeltaNet projections (18 × 10.54 M) | 189.8 M | 0.252 | 106.7 | output side only (z, out_proj: 4.2 M of 10.5 M per layer); see §7 |
| full attention projections (6 × 7.34 M) | 44.0 M | 0.059 | 24.8 | by head, using the shipped output gate |
| **total read** | **752.3 M** | 1 | **423.2** | |
| DeltaNet state (read and written) | 4.72 M values | | 9.4 at bf16, each way | no |
| full-attention cache, 4k context | 6,144 values per position | | 50.3 at bf16 | by head |

- Dense int4 decode at 11 GB/s (*given*) reaches 26 tokens/s.
- 180 MB per token at int4 is 320 M weights read.
- **Attention projections plus output table alone come to 274.6 MB at int4.** The budget cannot be met by thinning the
  MLPs, however narrow their path; the table and attention have to shrink too.

**GoldWorm v6** (*computed*, `path1.py`):

| part | parameters | share |
|---|---|---|
| attention | 0.885 M | 0.33 |
| MLP | 1.77 M | 0.66 |
| output table | 0.05 M | 0.02 |

It fits in any cache. GoldWorm is the place to test the mechanism, counted in parameters and operations, not a place
to time anything.

**The two inequalities every object must meet on the phone.** Let G be the weights generated per token, c the extra
operations per generated weight (beyond the multiply-add), and B the bytes read. Then:

- B ≤ 180 MB
- (c + 2)·G ≲ 1e9 operations of headroom (*given*: the lead's figure of about 1e9 idle operations per token)

At c = 2, G is at most about 250 M generated weights per token. Add 320 M read weights and the total is about 570 M
effective weights per token, **less than dense Qwen's 752 M**. Two things follow (*computed*, conditional on the given
figures):

1. On this budget, generation can at most roughly double the weights a token uses per byte read.
2. A Qwen-sized path at 60 tokens/s still needs about a quarter or more of the weights skipped.

For a skipped fraction (1 − p) with generation on the path only, the condition is p·c ≤ 1.33 for the whole model. At
p = 0.3, c can be up to about 4 operations per weight, the cost class of QTIP's computed codes.

## 3. Mechanisms: skipping stored weights against generating them

| mechanism | kind | what it does | source (checked 2026-12-08) |
|---|---|---|---|
| Contextual sparsity (Deja Vu) | **skip** | a cheap predictor per layer picks the heads and MLP units for this input | Liu et al., ICML 2023, arXiv 2310.17157 |
| PowerInfer-2 | **skip** | reads only the neurons that activate, on a phone; relies on sparsified (ReLU-converted) models | Xue et al., arXiv 2406.06282 |
| LLM in a flash | **skip** | loads predicted-active rows and columns from flash, bundled | Alizadeh et al., ACL 2024, arXiv 2312.11514 |
| CATS, TEAL | **skip** | thresholds SiLU/hidden activations, no ReLU needed; about 50% sparsity at small loss; TEAL reports 1.53–1.8× decode speed | arXiv 2404.08763; 2408.14690 |
| MoE; MoEfication | **skip** | routed experts; MoEfication splits a trained dense FFN into experts (10–30% of FFN parameters, about 95% of performance) | Shazeer et al. 2017, arXiv 1701.06538; Zhang et al., Findings ACL 2022, arXiv 2110.01786 |
| Product-key memory, PEER, memory layers | **skip**, from a huge stored table | top-k slots found in about √N comparisons; PEER's experts are single units | Lample et al., NeurIPS 2019, arXiv 1907.05242; He 2024, arXiv 2407.04153; Berges et al., ICML 2025, arXiv 2412.09764 |
| Output-table screening; frequency subsets | **skip** | a light screen picks candidate words, then exact softmax on those; FR-Spec drafts on a frequent subset | Chen et al., ICLR 2019, arXiv 1810.12406; Zhao et al., ACL 2025, arXiv 2502.14856 |
| Low-rank, tensor-train, weight sharing (ALBERT, recursive transformers) | **static generation** (compression) | the same weights for every token, rebuilt by a fixed rule from fewer numbers | Bae et al., ICLR 2025, arXiv 2410.20672 (recursive with layer-wise LoRA) |
| Codebooks and VQ (AQLM, QuIP#); QTIP | **static generation** | QTIP's codes are **computed** (≤ 4 instructions per weight, no stored codebook): bytes traded for arithmetic, per weight, the same for every token | Tseng et al., NeurIPS 2024, arXiv 2406.11235 |
| SeedLM; NOLA; HashedNets | **static generation** from seeds or hashes | SeedLM: each weight block is an LFSR seed plus a few coefficients, data-free, framed as compute-for-bandwidth; NOLA: coefficients over a frozen random basis; HashedNets: weights shared by a hash of their index | Shafipour et al., ICLR 2025, arXiv 2410.10714; Koohpayegani et al., ICLR 2024, arXiv 2310.02556; Chen et al., ICML 2015, arXiv 1504.04788 |
| Implicit representation of weights (NeRN) | **static generation** from coordinates | a small network maps a weight's coordinates to its value; unstable when the predictor is small | Ashkenazi et al., ICLR 2023, arXiv 2212.13554 |
| Weight-space generative models (G.pt) | **offline** generation | a diffusion transformer over checkpoints emits whole parameter sets | Peebles et al., arXiv 2209.12892 |
| Hypernetworks (dynamic HyperLSTM) | **live generation** | a small network emits (scalings of) the main network's weights at every step from its state | Ha, Dai, Le, ICLR 2017, arXiv 1609.09106 |
| Fast weight programmers, DeltaNet, Gated DeltaNet | **live generation** | the token mixer's weight matrix is written per token by outer products with a delta-rule correction; Qwen3.5 uses Gated DeltaNet in 18 of 24 layers | Schlag, Irie, Schmidhuber, ICML 2021, arXiv 2102.11174; Yang, Kautz, Hatamizadeh, ICLR 2025, arXiv 2412.06464 |

**Reading the table.** Only the last two rows generate weights from the token's state. Every static generator can be
folded into the multiply (W = U·V, so W·x = U·(V·x)): its byte saving is its compression ratio, the same for every
token. Eric's idea in full is therefore **route plus live generation**: a router picks the path, and a core plus the
state computes that path's weights. Written out (§6.2), live generation with a cheap generator is a multiplicative
interaction between the state and a code. It is new as a *combination* aimed at bytes read: product-key routing over
units that are generated, not stored. I found no published instance, but an unsuccessful search does not show absence
(*open*).

**The comparison any object must beat.** It must beat (a) int4 plus output-table screening plus a predicted MLP path,
all skipping, and (b) 2-bit computed codes. At 2.25 bits, all of Qwen comes to 211 MB with no path at all (*computed*).
The quality cost of 2-bit codes on a 0.8B model is unmeasured here. Speculative decoding with the shipped MTP head
(Leviathan et al. 2022, arXiv 2211.17192) is a third comparison: it reads the weights once for several tokens and keeps
the output exact, and it can be combined with any object.

## 4. The kernel (`~/CIRISHolon/engine/kernel`): what it is and whether it can host this

What it is (read from `SPEC.md`, `SPEC_L1.md`, `SPEC_L2.md` and `../SCAFFOLD.md`):

- A hand-written WebAssembly text module.
- Core f64/i64 instructions. S0 allows no SIMD; the scaffold permits fixed-width `v128` later and never relaxed SIMD.
- No imports. Memory is fixed: 499 pages, about 32.7 MB, at L2.
- Pinned bit for bit to a Rust referee, with plants that the gates must catch.
- Its "core shape" is a known law plus a few constants:
  - a 1-D quantum walk with coin `a = cos θ` on 601 cells (the fine law);
  - Konno's closed-form limit density as the coarse law;
  - one-loop self-energy integrands (L1, L2), where "the loop" is a physics loop integral.
- "Acuity" spends a viewer's budget on which holons run fine (stepped exactly) and which coarse (closed form). Every
  change between the two posts a ledger row with its price.
- L2 makes each integration point "a pure function of (direction index, radial index)" on the fly, so the memory never
  grows.
- Nothing in it is learned.

**Can it host the object?** At GoldWorm scale, yes, as a referee lane. 2.7 M parameters is 10.8 MB in f32, which fits
the fixed memory. A GoldWorm-scale object could be written to the kernel's rules and pinned bit-exact.

At Qwen scale, no:
- 423 MB at int4 does not fit the declared memory.
- The idea's whole bet is spending idle arithmetic. On a phone that arithmetic is native NEON int8 dot products.
  WebAssembly's int8 dot product is a relaxed-SIMD instruction, which the kernel forbids by design (determinism).
  Scalar f64 is several times further off (*wager*: this comes from the specs and was not measured).

**What transfers is the method**, and it maps cleanly:
- *A weight as a pure function of its index* is L2's on-the-fly point (static generation; SeedLM and HashedNets in §3).
- *Acuity* is the per-token allocation: units **fine** (read exactly), **coarse** (generated, or filled with their
  mean) or skipped.
- *The ledger* posts each token's KL price for the coarse choices.
- *The referee and plants* are the bit-exact f32 lane (`phone_engine`) and planted faults each stake must catch.

## 5. The object, in general

Per block, the object O = (C, R, G):
- **C**, the core: the stored numbers.
- **R**, the router: it reads the state entering the block, before any of the block's weights, and names the path.
- **G**, the generator: it produces the path's weights from C and, in the full form, from the state.

Each unit gets one of three tiers:
- **fine**: its stored row is read;
- **coarse**: it is generated, or filled with its mean contribution (READ-1's lesson: drop about the average);
- **off**.

The per-token cost is the bytes of R, of the touched part of C and of the fine rows, plus the operations of R, of G on
the coarse units and of applying the path. A stake prices the object by bytes and operations at a KL bar, against the
§3 comparisons.

## 6. Four origins

### 6.1 From Qwen3.5-0.8B (weights and a calibrated reference in hand)

**Object.**
- **Output-table screen:** 1,024 clusters of the tied table's rows. The router is the 1,024 × 1,024 centroid matrix
  (1.05 M weights, 0.6 MB). Read the rows of the top clusters, up to about 5% of the table (12.7 M weights). The tail
  mass is estimated per cluster from its centroid and size.
- **MLP path:** a rank-64 predictor per layer (64 × (1024 + 3584) × 24 = 7.1 M weights), with skipped units filled by
  their mean.
- **DeltaNet:** k, v, β and the decay are always read (§7), and z and out_proj are skipped by head.
- **Full attention:** skipped by head, using the output gate.
- **Generation on Qwen** comes only after GEN-1: the parts that cannot be skipped (DeltaNet in_proj k/v at 4.2 M per
  layer, the remaining MLP path) are coded with computed codes, or generated live if GEN-1 shows that pays.

**Build.**
- Cluster the table with no data.
- Fit predictors on teacher states from the referee lane (FIT text).
- Calibrate mean fills on FIT text.
- No retraining at first; a short KL fine-tune of the fills and predictors second.

**Per-token cost** (*wager*: an illustration, not a measurement):

| part | weights |
|---|---|
| table | 1 M router + 13 M rows |
| MLP at a 40% path (the TEAL/CATS range for SiLU) | 106 M + 7 M predictor |
| DeltaNet with half the heads' output side | 190 M − 18 × 2.1 M ≈ 152 M |
| full attention | 44 M |
| **total** | about 323 M |

That is about 182 MB at int4: on the budget's edge, with no margin, all of it skipping. Computed codes at 2–3 bits on
the 196 M weights of attention would bring it to about 120–135 MB. Operations: the predictor and router add about 1e7,
well within the headroom.

**What is lost.** Exactness: every tier costs KL. Tail probabilities of the output table are only estimated, which
matters for sampling at temperature and not for greedy decoding. SiLU paths are soft, so expect wider paths than
GoldWorm's GELU.

**How it fails.**
- MLP paths wider than about 60% at the 80th percentile, which TEAL's figures suggest is plausible at 0.01 nats.
- Rare-token screen misses (multilingual text, code).
- Skipped DeltaNet inputs corrupting future state, which is why they are never skipped.
- Errors compounding over generated sequences, where per-token KL understates the harm.

**Cheapest stake.** QPATH-1, §8.

### 6.2 From GoldWorm (the place to test first)

**Object (token-conditioned generation, the full idea).** Per block b:

  MLP_b(x) ≈ Σ_{n∈R(x)} gelu( z_n · (s_b(x) ⊙ U_bᵀ x̂) ) · V_b (y_n ⊙ s'_b(x)) + Σ_{n∉R(x)} μ_n

- U_b and V_b are 192 × q (q = 32), shared by the block.
- z_n and y_n are q-codes per unit, 64 numbers per unit.
- s_b(x) = 1 + S_b x̂ and s'_b(x) = 1 + S'_b x̂ are the live modulation (S: q × 192).
- μ_n is the unit's FIT mean contribution.
- R is PATH-1's rank-32 router.

Per block, the core is about 37 k shared numbers plus 49 k unit codes, against 295 k MLP weights. Remove the
modulation (s ≡ 1) and it becomes a static rank-q coded MLP. That is the control, and the difference between the two
is the idea.

**Build.**
- Distil block by block against GoldWorm's own block outputs on FIT text (bytes 0–16 M, already read), then a
  whole-model KL fine-tune with the attention frozen.
- NumPy only, under 2 GB, `nice -n 19`, `OPENBLAS_NUM_THREADS=2`.
- A closure gate: with q = 192, U = I, the codes set to the true rows and s ≡ 1, the object equals GoldWorm.

**Per-token cost** (counted in parameters, PATH-1's way):

| part | parameters |
|---|---|
| attention, read in full | 0.885 M |
| output table | 0.05 M |
| router | 0.18 M |
| U, V, S, S′ | 6 × 4 × 6.1 k = 0.15 M |
| codes for a 0.6 path | 0.18 M |
| **total** | about 1.45 M = 0.54 of full |

Operations are about 6 × (4 × 192 × 32 × 2 + 460 × 64 × 2) ≈ 0.65 M multiply-adds, under the dense MLP's 3.5 M.

**What is lost.** Rank: at q = 32, each unit lives in a 32-dimensional span per block, modulated by the state.

**How it fails.**
- Live modulation adds nothing over static codes: the full idea reduces to compression.
- The object does not train (block-wise distillation into a multiplicative form is non-convex).
- It meets the KL bar only at q ≥ 96, where it saves nothing.

**Cheapest stake.** GEN-1, §8.

### 6.3 From scratch: the network is a core plus a tracing rule

**Object.** GoldWorm's architecture with each MLP replaced by a **routed generated-unit layer**:
- N = 16,384 virtual units per block.
- A product-key router: two sub-key sets of 128 × 96, about √N comparisons.
- Top k = 32 units.
- Unit u's input and output vectors are generated: each is Σ_{j=1..4} σ_j(u) · a_{h_j(u)}, with fixed hashes h_j and
  signs σ_j of the index u, over atom pools of 512 × 192 for each side.

The core per block is the keys (24.6 k) plus the atoms (197 k), about 0.75 of a dense MLP. Units are not stored. A unit
is a pure function of its index, as L2's points are.

**Build.** Train from scratch on ORIGIN-1's recipe (same text, schedule and starts), with a hand-written NumPy gradient
for the new layer and a gradient check.

**Per-token cost.**
- Router: 24.6 k reads and 49 k operations.
- Touched atoms: at most 32 × 4 × 2 × 192 = 49 k.
- MLP reads: about 74 k against 295 k dense, **about 4× fewer**.
- Generation: about 0.1 M operations.

**What is lost.** Capacity is the core's size, not N. Generation creates no information: a 0.75-MLP core is a
0.75-MLP model at best, read sparsely.

**How it fails.**
- Hash collisions make units that cannot specialise; HashedNets loses accuracy as sharing grows.
- Product-key routers collapse onto a few keys (the product-key memory paper normalises its queries against this; not re-checked).
- Training on CPU is slow.

**Prior result to watch (*open*).** If ORIGIN-1 credits channels to `noise`, some structure is generic and the atom
pool could start from it.

**Cheapest stake.** SCRATCH-1:
- **Line:** bits per byte on ORIGIN-1's scoring slice ≤ (ORIGIN-1 `full` mean) + 0.05, at MLP bytes read ≤ 0.3 of
  dense.
- **Controls:** ORIGIN-1's two `full` models, already trained to the same recipe; a PEER layer with stored units at the
  same bytes per token.
- **Plant:** at evaluation, replace the hash seed. Bits per byte must rise by at least 1.0. This catches a layer whose
  units do not depend on their index, such as one where the router learned to bypass them.
- **Gate:** gradient-check relative error below 0.01.

### 6.4 From a large model (its paths distilled into the object)

**Object.** As in 6.3 (or 6.2), trained on a teacher's outputs and, as an extra term, its paths: the router is
supervised to rank units the way the teacher's oracle path does, through a learned map. Two models share no
coordinates, so a path only transfers through such a map. ORIGIN-1's CKA between independently trained models (*open*)
says how much state agreement there is to map.

**Build.** Needs teacher logits, top-64, on tens of millions of tokens. The referee lane runs at about 0.36 s per token
(*computed*: 154 s for two runs of 215 positions), so a Qwen-scale teacher on this box is out of reach. A real Qwen
teacher is GPU or paid work, and that is Eric's call.

**Per-token cost.** That of the student object.

**What is lost.** Whatever the student's capacity cannot hold: the known capacity gap in distillation.

**How it fails.**
- Path supervision adds nothing over output distillation (likely at a 4× capacity gap).
- The student copies the teacher's top-1 and loses its spread.

**Cheapest stake.** DISTIL-1, on the box:
- **Teacher:** GoldWorm v6 (8,000 steps). **Student:** the SCRATCH-1 object at ≤ 0.25 of the teacher's bytes per token.
- **Arms:** text only; output KL; output KL plus path supervision.
- **Line:** path supervision lowers bits per byte by at least 0.02 against output KL alone.
- **Control:** the output-KL arm.
- **Plant:** shuffle path labels across positions. The gain must vanish (within the seed spread).

Run it only after SCRATCH-1 trains.

## 7. The output table and attention, on their own

PATH-1 found the saving dies in attention (GoldWorm's attention is a third of its weights, and heads are not narrow).
On Qwen the table is a third too.

**Output table (Qwen, 143 MB at int4).**
- Skipping is the only lever that reaches below about 10%.
- Generating rows does not pay. A row generated from the token's spelling by a small network costs more operations per
  candidate (about 1e5) than reading it (1,024 weights), and the full table cannot be generated in the headroom.
- So: screen. Clustered rows and a centroid router (Learning to Screen), a frequent-subset fallback (FR-Spec), and the
  tail's mass estimated per cluster.
- Greedy decoding needs only the top-1 to be right; sampling needs the tail. Stake both.
- The input side is a single row lookup and costs nothing.

**DeltaNet layers (107 MB).** Read from `lib.rs`:
- The k, v, β and decay inputs write the recurrent state that every later token reads. Skipping them for a head
  corrupts the future, not just this token. They are read always.
- q also passes through the causal convolution's 3-token window, which is cached as raw qkv. Skipping q at token t
  corrupts q at t + 1 to t + 3 unless it is recomputed, and recomputing costs the read it saved. So q is read always
  too.
- Only z and out_proj (4.2 M of 10.5 M per layer, 40%) can be skipped exactly by head.
- Everything else here can only be compressed (static generation): computed codes.
- The generating these layers already do live (the 16 × 128 × 128 state per layer) is Eric's idea already working.
  The fixed projections are the bytes.

**Full attention (25 MB of weights, plus a cache of 12 KB per position).**
- The output gate, sigmoid of half of each head's q_proj rows, comes before the cache read. A head whose gate is near
  zero can skip its cache read. That saves cache bytes, which grow with context (50 MB at 4k, bf16), not weight bytes.
- Heads are few (8 query heads, 2 cache heads), so there is little to skip.

**GoldWorm attention (0.33 of bytes).** Heads are not narrow (13 of 24, *measured*), so only static compression of
qkv and proj is left: GEN-1 arm A.

## 8. Ranked recommendation

### Stake 1: GEN-1 on GoldWorm (CPU, NumPy, cheap)

Does live generation pay over a static core of the same bytes, and does a mean fill narrow the path?

**Text.** FIT as PATH-1. Score on a 2 MB slice of TinyStories-train not yet read (for example bytes 84,000,000 to
85,999,999), named and hashed at the freeze. 400 windows, last position, as PATH-1.

**Arms.** Each is fitted by distillation, at q ∈ {16, 32, 64}:

| arm | what it is |
|---|---|
| live | §6.2 |
| static | s ≡ 1, same q, same fitting |
| skip | PATH-1's predictor, zero fill |
| skip-mean | PATH-1's predictor, mean fill |
| A (optional) | static rank-q coding of attention qkv and proj |

Bytes are counted as in PATH-1.

**Lines** (odds to be stated at the freeze):

| line | bar |
|---|---|
| L1 (the idea) | at equal bytes per token, the live arm's median KL ≤ 0.7 × the static arm's, for at least 2 of the 3 q values |
| L2 | the live arm reaches median KL ≤ 0.01 nats with bytes ≤ 0.6 of full, and bits per byte +0.03 at most |
| M (READ-1's lesson) | skip-mean's predicted width median ≤ 0.2, against skip's 0.3 |
| A1 | the best arm's bytes at the 80th-percentile path ≤ 0.6 of full; PATH-1 measured 0.81 |

**Gates.**
- G1: the forward matches the engine within 1e-4.
- G2: closure: at q = 192 with the true rows, U = I and s ≡ 1, the object reproduces GoldWorm within 1e-4.

**Plants** (each must be caught).
- P1: permute the unit codes z_n and y_n across units in the trained live object. KL must rise at least 10×. This
  catches an object that bypasses its units through U and V.
- P2: feed s(x′) from another window. KL must rise above the static arm's. This catches a modulation that does
  nothing.

**Kill.** If L1 fails with P2 caught, token-conditioned generation adds nothing on this model. The "core shape"
becomes compression, where computed codes (QTIP, SeedLM) are already the state of the art. Generation then drops out
of the plan, and the phone work reduces to skipping plus codes.

### Stake 2: QPATH-1 on Qwen3.5-0.8B (Rust referee lane, under `grace-sched`)

What is the skipping ceiling on Qwen? It also says how much would still have to be generated.

**Text.** 2,000 positions over six kinds of text (as CAL-Q1's, but longer and unread). FIT on separate text.

**Lines.**

| line | bar |
|---|---|
| T1 (the table) | a 1,024-cluster screen reading ≤ 5% of the rows gives median KL ≤ 0.01 nats (tail mass estimated) and top-1 agreement ≥ 0.99 |
| M1 | the oracle MLP path's median width at 0.01 nats is ≤ 0.4 |
| M2 | the rank-64 predicted path with mean fill has an 80th-percentile width ≤ 0.6 |
| H1 | the median DeltaNet heads needed on the output side (z, out_proj) is ≤ 10 of 16 per layer |
| A1 | int4 bytes per token from T1, M2 and H1 ≤ 0.6 of dense (254 MB), reported against 180 MB |

**Controls.** Random clusters of the same sizes (T1); random units at the same width (M1).

**Plants.** Shuffle the row-to-cluster map: T1 must fail. Remove the rotary turn (CAL-Q1's planted fault): the
keep-everything path must show it.

**Gate.** CAL-Q1's six texts are reproduced unchanged. Keeping everything costs KL ≤ 1e-9.

**Cost.** About 13 widths × 2,000 positions × 0.36 s ≈ 2.6 h per path kind on one core.

**Kill for the phone target.** The phone target dies if, after QPATH-1, the part that cannot be skipped is more than
320 M weights at int4, and the generation needed to cover the rest breaks p·c ≤ 1.33 (§2) at the KL bar. Then no path
object brings Qwen3.5-0.8B to 60 tokens/s on this budget. What is left is 2–3-bit codes plus speculative decoding with
the MTP head, which do not need the idea.

### After those, in order

1. SCRATCH-1 (§6.3), the idea in its purest form, once GEN-1 says live generation pays.
2. Generation on Qwen's non-skippable remainder.
3. DISTIL-1 (§6.4).

## Sources (all checked by search on 2026-12-08)

- [Deja Vu, arXiv 2310.17157](https://arxiv.org/abs/2310.17157)
- [PowerInfer-2, arXiv 2406.06282](https://arxiv.org/abs/2406.06282)
- [LLM in a flash, arXiv 2312.11514](https://arxiv.org/abs/2312.11514)
- [CATS, arXiv 2404.08763](https://arxiv.org/abs/2404.08763)
- [TEAL, arXiv 2408.14690](https://arxiv.org/abs/2408.14690)
- [MoEfication, arXiv 2110.01786](https://arxiv.org/abs/2110.01786)
- [Product keys, arXiv 1907.05242](https://arxiv.org/abs/1907.05242)
- [PEER, arXiv 2407.04153](https://arxiv.org/abs/2407.04153)
- [Memory layers at scale, arXiv 2412.09764](https://arxiv.org/abs/2412.09764)
- [Learning to Screen, arXiv 1810.12406](https://arxiv.org/abs/1810.12406)
- [FR-Spec, arXiv 2502.14856](https://arxiv.org/abs/2502.14856)
- [Relaxed recursive transformers, arXiv 2410.20672](https://arxiv.org/abs/2410.20672)
- [QTIP, arXiv 2406.11235](https://arxiv.org/abs/2406.11235)
- [SeedLM, arXiv 2410.10714](https://arxiv.org/abs/2410.10714)
- [NOLA, arXiv 2310.02556](https://arxiv.org/abs/2310.02556)
- [HashedNets, arXiv 1504.04788](https://arxiv.org/abs/1504.04788)
- [NeRN, arXiv 2212.13554](https://arxiv.org/abs/2212.13554)
- [G.pt, arXiv 2209.12892](https://arxiv.org/abs/2209.12892)
- [HyperNetworks, arXiv 1609.09106](https://arxiv.org/abs/1609.09106)
- [Fast weight programmers, arXiv 2102.11174](https://arxiv.org/abs/2102.11174)
- [Gated DeltaNet, arXiv 2412.06464](https://arxiv.org/abs/2412.06464)

Cited from memory and not re-checked this session: Shazeer et al. 2017 (arXiv 1701.06538) and Leviathan et al. 2022
(arXiv 2211.17192).
