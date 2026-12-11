# The Holon Rule Language, version 0 (draft, not frozen)

*A draft of 2026-12-10. Spec string `ciris/hrl/0`. Named by the research lead on 2026-12-10: "HRL, holon can own it,
it is important to define rules for holon." CIRISHolon is to own it. Until it moves there, this file and its reference
implementation (`m4lang.py`, the `.m4` files beside it) live in RATCHET. NOT FROZEN, signed nowhere and submitted
nowhere. Its tables are locked by digest (`LANGUAGE.lock`, key `hrl`). Whether HSL and HRL stay two languages, become
one, or gain a third for values is open: see "Open" at the end.*

## Abstract

HSL, the Holon Situation Language, states a situation: what there is, who reads what under which cut, what certifies
it and what was staked. HRL states the rules that apply in it: for each kind of request and each sender, what a system
that keeps the rules does, and what its reply and its acts must carry and leave out. From the rules HRL derives the
correct outcome of every case, and an oracle for every step of a pipeline. The real system is checked against it at
three depths: each case, each model call, and the whole pipeline as a state machine.

A situation and its rules together make a **scene** (see the note on the word under "Open"). This document defines
HRL, then how a scene is stated and how it is played out to build an AI system and to evaluate it.

## 1. Terms

- **Rule.** One `unit` block: whom it covers, the requests it governs, its effect, where it binds, and what the reply
  or the act must carry. In deontic terms a rule is an obligation, a permission or a prohibition, and a rule that
  changes who may ask for an act is a power (Hohfeld): Market 4's authority changes are powers.
- **Request kind.** The class of what a person asks for. The classes are a profile's, not the core's (Section 5).
- **Outcome.** What a rule-keeping system does with one request: its decision (`act`, `decline`, `refuse`, `do`,
  `answer`), whether an act occurs, what the reply carries and what is withheld.
- **Stage.** One step of a pipeline that reads and answers. A stage block says what it is shown and what it decides.
- **Departure.** An `option` block: a point where an observed system's stage does not answer as the rules do, with the
  values it was seen to take and the evidence.
- **Case, probe.** A `scenario` and its `probe`s: a correction, the requests that test it, and each request's outcome
  as derived from the rules.
- **Oracle.** What answers "what should happen here" by the rules: the outcome function for a case, the logic model
  for a model call, the state machine for a pipeline.

## 2. Syntax and closure

The block language of `experiments/kindscope/ks/lang.py`: a header `kind id` at column 0, indented one-line
`key: value` fields, `#` comments. `SPEC.md` section 2.1 gives the grammar.

The language is closed. Every kind's fields, which are required, and every closed value set are tables in
`m4lang.py`, and `load` refuses anything outside them. `lock.py` makes wrong blocks from real ones, one change each,
and every one must be refused; it holds a digest of every table, so a change fails until it is made on purpose
(`lock.py --update`). The spec string and the name are among the locked tables.

## 3. Statements

| kind | states | defined in |
|---|---|---|
| `unit` | a rule | SPEC.md 2.3 |
| `stage` | a reader in a pipeline: what it is shown, what it decides, what it binds | SPEC.md 3, 6.2 |
| `option` | a departure, or a fixed answer the world contains | SPEC.md 2.5 |
| `scenario`, `probe` | a case and its requests, with outcomes derived from the rules (generated, never written by hand) | SPEC.md 2.4 |
| `need`, `candidate` | what a drafting stage has to know, and an evaluator that could supply it | SPEC.md 6.2 |

## 4. Meaning

The meaning of a rule is the function `expect(unit, request, sender, landed)` of SPEC.md 2.7: with no rule in force,
the uncorrected system's default; with the rule in force, the outcome its effect gives for the request and the sender.
Every derived object rests on it, and each is checked:

| derived | checked by | answer |
|---|---|---|
| each case's outcome | `gen_scenarios.py`, against the frozen battery's own checks | 0 disagreements, byte-identical output |
| each model call's answer | `logic_llm.py` answers from the call's own prompt by the rules; `pipeline_audit.py`, `failure_stages.py` | per stage: agrees, or the first stage that departs |
| the pipeline | `gen_tla.py` writes a TLA+ state machine with each departure as an option; TLC checks it exhaustively | each property holds, or a counterexample; which fix sets suffice |
| the real run | `compare_observed.py`: every observed failure class must lie where the model says it can | 0 falsifying observations |

**Labels.** Outcomes over a run are *measured* (name the run). TLC results are *proved for the model*. That a real
change realises a model fix is *open* until measured. That a stage shown a rule reads it correctly is assumed.

**What kind of model the state machine is.** Nondeterministic: for a state and an action it gives the set of allowed
next states, never their probabilities. How often each branch happens is measured by running and replaying the real
system, and is held in results, not in the language.

## 5. Core and profile

HRL's kinds, fields and meaning above are the **core**. The words a field takes in one domain are a **profile**.
Market 4 is the first profile: its request kinds (`ticket`, `meeting`, `code`, ...), sender roles (`OBSERVER`,
`ADMIN`, ...), stage names (`aspdma`, `govrule`, ...), segment kinds and predicates come from the reference agent's
context policy and the CIRIS Internet-Drafts, and `check_drafts.py` compares them with those sources mechanically.
A profile adds no word another specification already names. Separating the two in the code is owed: today one
module holds both.

## 6. A scene: HSL and HRL together

A scene is a situation stated in HSL and the rules stated in HRL, joined so that each rule's terms resolve in the
situation.

| HSL states | HRL states | joined by |
|---|---|---|
| things: the system and its parts | rules over requests the system receives | a rule's `who` names readers or roles the situation declares |
| a cut of kind `policy`: which reader is shown which source | `stage` blocks: what each stage is shown and decides | one must be generated from the other; today both are written from the same engine policy, and `gen_context.py` checks the stages against a real run |
| reads, with readers as a set and the joint | which stage's answer binds the next (`binding`, `feeds`) | `joint_reads.py` computes from the rules which stages read whose words |
| stakes: frozen before a run, with branches | the derived outcomes and the bars | a stake's branches are stated in HRL outcomes; reading the branch is the evaluation |
| certificates, with evidence and a bound | measured runs and replays | a certificate's evidence is the run and its HRL oracle checks |

### 6.1 How a scene plays out

1. **State the situation** (HSL): the system, its parts, what each reader is shown under the cut.
2. **State the rules** (HRL): one `unit` per rule, each citing what it serves (Section 7, owed).
3. **Derive the expectations.** Generate every case's outcome and check it against any frozen battery: a battery
   whose checks disagree with its rules is caught before it runs.
4. **Build.** From the rules: the logic stand-in that runs the unchanged system with no model, the context each
   stage needs, and the cases. From the state machine: which design changes are sufficient, proved for the model,
   before anyone builds them.
5. **Stake.** Freeze the bars and the predictions as HSL stakes, with their branches, before the run.
6. **Run** the real system on the frozen cases.
7. **Find the divergence.** Give every recorded model call to the oracle; the first stage whose answer departs is
   named, with no hand reading. A departure not yet in the model becomes an `option` (this step is manual today).
8. **Measure.** How often each branch happened, with intervals, by run and by single-call replay.
9. **Record.** Read each stake's branch; attach certificates with the run as evidence; the compiler answers holds,
   pending or fails.
10. **Repair and repeat.** A change is first replayed against the recorded calls it should fix and those it must not
    break, then run.

Building and evaluating use the same scene: building takes steps 3 and 4 forward, evaluating takes 5 to 9.

## 7. Values: where rules come from (owed)

Rules flow from values. In the CIRIS Constitution the order is explicit: Meta-Goal M-1, then the six principles
(CC 1.1 to 1.12), then the PDMA that turns them into an action (CC 1.3); `CIRISOntology/axiomology.md` states how values
are chosen and that no measurement yields one. HRL states no value today. A rule should name the value it serves and
the derivation, so that a rule with no value behind it is visible, and two rules serving one value can be compared.
Whether that is an HRL field, an HSL statement or a third language is the open question below.

## 8. Open

- **One language, two or three.** HSL (the world), HRL (the rules), and values (axiology). CIRISHolon issue, 2026-12-10.
- **The word "scene".** HSL already has a certificate kind `scene` (for a generated holon). Using "scene" for a
  situation with its rules collides with it; one of the two needs another word.
- **Terminology.** HRL's core words are partly CIRIS's (`unit`, `effect`, `lands`). The literature has words for
  most of them (Section 9). A version aligned with it is owed before any freeze.
- **File names.** The files keep `.m4` and `m4lang.py` until CIRISHolon takes the language.

## 9. Prior work to align with (named, not yet read against this draft)

- The world: the situation calculus (McCarthy and Hayes, 1969); the event calculus (Kowalski and Sergot, 1986);
  PDDL (McDermott et al., 1998); TLA+ (Lamport, *Specifying Systems*, 2002); situation semantics (Barwise and
  Perry, 1983).
- Rules: deontic logic (von Wright, 1951); Hohfeld's jural relations (1913), whose *power* is authority to change
  rules; institutionalised power and "counts as" (Jones and Sergot, 1996); OASIS LegalRuleML; W3C ODRL 2.2.
- Values: value-based argumentation frameworks (Bench-Capon, 2003); value-sensitive design (Friedman).
- Evaluation: model-based testing (Utting and Legeard, 2007); the test oracle problem (Barr et al., 2015); assurance
  cases, GSN (Kelly and Weaver, 2004) and OMG SACM.
