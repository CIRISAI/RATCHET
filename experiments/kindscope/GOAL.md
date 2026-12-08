# Kindscope — goal and grounding

Series opened 2026-11-12 under [RATCHET#31](https://github.com/CIRISAI/RATCHET/issues/31) (hand-over from a CIRISAgent
session; its bundle is `/home/emoore/kindscope-handoff-2026-11-11/`). Labels per `CIRISOntology/epistemology.md` §1:
proved / measured / open / wager.

## Goal

Build a **calibrated, layer-by-layer map of how a model carries identifiable categories** — gross vocabulary first
(byte and token classes, parts of speech, nouns and verbs), then the 11+1 kinds — such that the map predicts what an
edit, ablation or fine-tune will do. **Every prediction that fails becomes a named misfit with its reason**, kept in a
registry patterned on `CIRISHolon/conformance/gravity/MISFITS.md`. Progress is measured by how much behaviour stays
unexplained (the residual) and whether it shrinks.

Understanding and use are one goal here, not two: if the structure that carries meaning is the structure that chooses
the action, then mapping the categories *is* the path to a small model that chooses ASPDMA verbs well (logos).

## Grounding (what is already measured, and what it forces)

From the hand-over on Gemma-4-E2B (all *measured*, one model, one quantisation, curated items):

1. **The structure exists only in use.** A linear read of the layer-16 state names the kind at 0.82 held-out while the
   model says it at 0.46; the static weights show no kind subspace. ⇒ Images must show weights *acting on inputs*
   (states, writes, attributions), never raw weights alone.
2. **The instrument was uncalibrated.** `scope.py`'s attribution failed its own additivity check (relative error 1.19):
   structure between the taps (output scales, gates, per-layer embeddings) was unaccounted for. This is the SEM
   parallax problem: raw readings are unintelligible until the frame is corrected. ⇒ **Nothing is imaged or ranked until
   the frame closes** (writes sum to steps; linearised attributions sum to logits).
3. **Failed predictions were the richest results** (closure killed by a shuffled-label null; no single suppressor block;
   the weight edit ≈ logit recalibration). ⇒ Make that the method: predict, measure, register the reason.

## Model ladder

1. **GoldWorm v6** (`Uuuuuuniiiiiii/goldworm-v6`, MIT): 2.76M-parameter byte-level pre-LN transformer, 6 layers ×
   192, trained on TinyStories. Fully specified, unquantised, published evaluation protocol with a target number
   (1.007349 bpb on 129,429 fixed positions). The base is the **gross-vocabulary control**: English parts of speech are
   free labels from a tagger, and at byte level a word is never one token, so a category must be *assembled across
   positions* — closer to "the kind is carried, not stored".
2. **The 27 GoldWorm v6 harnesses** (`Uuuuuuniiiiiii/goldworm-v6-harnesses`; MIT base, some data GFDL 1.2): each a
   ~400-step fine-tune of the same base onto one code or data format. **27 natural, labelled weight edits from one
   origin**, toward domains whose categories a lexer labels exactly (keyword, identifier, operator, literal, comment,
   string). Predicted vs realised effect of each fork is the ratchet ledger at a scale where statistics work.
   Caveats from their card: single seed, under-trained, validation sets rebuilt after training, synthetic formats.
3. **Back up to the kinds** with the calibrated instrument: Gemma-4-E2B (hand-over state) and a small model on
   ASPDMA-shaped text. Requires the fresh, blind-authored labelled set the hand-over lists as missing.

## Series

| step | name | question | state |
|---|---|---|---|
| 1 | **CAL-1** | Does our port reproduce the published model exactly, and does the frame close? | PASS (`CAL1_RESULTS.md`) |
| 2 | VOCAB-1 | Where across layers are parts of speech carried in the base, against a shuffled-label null? | run; **provisional**: every reader stopped unconverged, so no cell is scored (`VOCAB1_RESULTS.md`) |
| 2a | MLP0-1 | Is mlp0 a lexical lookup at a word's last byte? | P1–P3 hold (`MLP0_1_RESULTS.md`) |
| 2b | MLP0-2 | Is that lookup keyed on the word's final bytes (H-SUFFIX vs H-PREFIX)? CONFIRM split | P1 holds, P2 void; restaked as MLP0-3 (void) and MLP0-4 (holds) (`EDIT_RESULTS.md`) |
| 3 | EDIT-1 | One category shift (more ADJ after DET, a **Manner** change) by rank-one surgical edit at each MLP vs full fine-tune vs readout-only map — what does each change, and where? | P1 fails, P2 void; EDIT-2: P1 fails, P2 holds (`EDIT_RESULTS.md`) |
| 3b | READ-1 | The read about a span (keep a direction, drop the rest) beside its removal, with a dose and matched controls; and a state moved between steps by a fitted rotation (the one-model form of Plato's Key) | **scored 2026-12-07** (`READ1_RESULTS.md`): about the average state the reading direction is needed and is enough for 13 of 13 word pairs, rank 1 for 12; about the origin for none; 2 of 10 lines hold; the key-transfer measure was defective and a second reading is open |
| 3c | FOLD-2 | Many choices in one state after step 12: 41 story scenarios declared in the register with their joints counted from the text; what a reader loses when the scenarios decided apart from it, or with it, are dropped or swapped; linear patches at a price; the turn on held-out scenarios; the mirror | **scored 2026-12-08** (`FOLD2_RESULTS.md`): 13 of 18 lines hold; swap harm does not follow the stories' joints (0.0247 held, 0.0244 independent) and does follow obliqueness (0.21); the exact patch costs 0.90 nats per byte on 0.77, dearer than its random turns; mirror passes zero for 89 of 89; owed: the scale after step 12 held fixed |
| 3d | FOLD-2b | FOLD-2's swap with only the value varied: another scenario's value is its last word in the 128-byte window; donors at the reader's own places (other value, two same-value sets, none); the scenario's answer span beside a span fitted from the window label and a drawn span; read against the window's own text joint | **scored 2026-12-08** (`FOLD2B_RESULTS.md`): 13 of 15 lines hold; FOLD-2's swap measured presence (0.035 nats against 0.0010 for the value); through the answer span the reader takes 0.04 of the text's dependence, through the fitted span 0.18, with the text's sign in 72% of window-held cells; F1 (clean where the window says apart, fitted span) fails narrowly |
| 4 | EDIT-K | **One edit per kind of change** (CIRISConstitution CC 1.13.4: Facts, Rules, Manner, Identity; Priorities, Confidence, Circumstances, Process, Structure, Model, Premises) — does each kind land in a different place and shape in the weights? The theory-of-mind axis: which H3ERE reasoning stage an edit acts on | design after EDIT-1 |
| 5 | FORK-1 | The 27 harness forks and the safety-battery green/non-green fine-tunes: predict each fork's weight change from the map, measure, register misfits | after EDIT-K |
| 6 | IMAGE | Every series ships images of the progression (states, writes, weight trajectories during fine-tunes), each stating its frame | continuous (`figs/`) |
| 7 | KIND-1 | Carry the instrument to the 11+1 kinds and ASPDMA verbs | fresh blind-authored set (coordinate with cirisholon-d7) |

**Every stake and its read, as checked statements (2026-12-07).** The table above lists the designed steps only. All
eighteen preregistrations, with the digest each was frozen under, the branches read and a quoted line of each result,
are declared in the HSL register (`experiments/claims_registry/hsl/registry/kindscope.*.json`; check with
`experiments/claims_registry/hsl/check.py`). The declarations add no measurement. They state what the record never
measured: every result is one reader alone, and the joint of the reading direction and the writing direction is
`not_measured`. That joint, staked on unseen text, is the first test owed when the work resumes. EXIT-G2 was read on the
agent's prompt of 2026-11-12 (four evaluators); it has not been repeated on the two-evaluator pipeline.

## Map and motion (the owner's framing, 2026-11-12)

**The category stakes are the map; change-tracing is motion across it.** Token categories (parts of speech and, later,
finer types) chart where things are carried, site by site — that is what the loop's stakes and VOCAB-1 build. A *kind*
is a type of CHANGE, not a type of token: real one-word pairs, edits, and agent-block regimes are traced as movement
over that chart, to see how a response is formed from its input. The purpose is optimisation: a small purpose-built
model that can run the agent's reasoning on a phone. Change-tracing results are expressed in the map's coordinates where
possible (a change's difference projected onto the mapped category directions, per layer).

## Logic against training (2026-11-12, exploratory)

The owner's direction after the map-and-motion work: do not remove layers; edit weights in concert to make or repair
curves in the map, and see the curve the logic obeys against the curve the weights encode (vocab against grammar).
The session's measurements, readings and what is not done are in `TORQUE_NOTES.md`. Kindscope is paused there.

## Misfits and the loop (principled exploration)

A misfit is a **named defect of method** born from one diagnosed failure, not a statistical finding; it carries a rule
and the obligations every later stake must meet (`loop/registry.ks`, rendered to `MISFITS.md`). The loop (`ks.py`,
`loop/README.md`) proposes stakes deterministically, audits them against the registry, runs them behind a plant and a
power check, and sends unexplained misses to a diagnoser whose candidate misfit is registered only if its own test
stake hits on the unread CONFIRM split. Theories formed by looking at EXPLORE are tested on CONFIRM.

## Running

GoldWorm-scale runs are stateless and CPU-sized, so they run locally from frozen, committed scripts with outputs
committed beside them; anything that boots an agent still goes through CI.
