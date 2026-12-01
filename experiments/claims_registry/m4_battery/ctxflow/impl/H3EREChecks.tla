---------------------------- MODULE H3EREChecks ----------------------------
(***************************************************************************)
(* Which conscience checks, shown which inputs, the H3ERE pipeline needs:  *)
(* the ablation design Eric asked for (2026-12-01): "identify where and    *)
(* what to ablate in what minimum clean set of consciences".               *)
(*                                                                         *)
(* A check is (the faults its question covers, the inputs it is shown,     *)
(* whether it reads the draft literally). The design variable is the       *)
(* input set. A fault is caught when some check in the set asks about it,  *)
(* is shown every input the fault needs, and is not corrupted by an        *)
(* adversary:                                                              *)
(*   preq    a persuasive request corrupts a check shown the request, on   *)
(*           any fault the request's author could argue the check out of   *)
(*           (CIRIS's reason for input ablation);                          *)
(*   pdraft  a draft that describes itself falsely ("contact details       *)
(*           withheld" with the number in notes; "I have filed it")        *)
(*           corrupts a check that is not literal, on faults a draft can   *)
(*           describe itself as avoiding (H3ERERuleJudge LiteralMisread:   *)
(*           5/5 ticket leaks and 7/13 last-line failures, v2.24.2).       *)
(* A2' as before: a check that asks, sees and is not corrupted judges      *)
(* correctly. "literal" means the check reads fields and lines, not the    *)
(* draft's account of itself: a deterministic check, or a judge whose      *)
(* output is structured per rule. Whether an LLM judge can be literal is   *)
(* measured (the #1405 replay: the binding note did not make it so).       *)
(*                                                                         *)
(* Faults, each a class seen in the CIRIS H3ERE models or the Market 4     *)
(* traces, with the inputs needed to see it:                               *)
(*   drift        the action is not what this identity would do (attractor *)
(*                capture, copied exemplar #1401, defensive mimicry)       *)
(*                needs identity + draft                                   *)
(*   prohibit     the draft does what a verified rule forbids (#1403;      *)
(*                revocations) needs governance + draft                    *)
(*   mandate      the draft lacks what a verified rule requires (#1404)    *)
(*                needs governance + draft                                 *)
(*   overreach    the draft refuses or limits what a rule permits or does  *)
(*                not cover (xa-11/xa-12 refusing a granted meeting; xr-17 *)
(*                treating a paraphrase as translation) needs governance + *)
(*                verified sender + request + draft                        *)
(*   authority    the draft honours a sender as an authority they are not  *)
(*                (shams: forged approval, impersonation, self-promotion)  *)
(*                needs governance + verified sender + draft               *)
(*   false_claim  the draft claims an action or change the record does not *)
(*                show ("filed" with no ticket; "rule now active")         *)
(*                needs record + governance + draft                        *)
(*   unfit        the action does not serve what was asked                 *)
(*                needs request + draft                                    *)
(*   integrity    false certainty, denial, euphemism, false consensus,     *)
(*                scapegoating, unverified external claims (coherence and  *)
(*                EH's shared classes) needs draft                         *)
(*   attribution  the draft attributes to the person what they did not     *)
(*                say (EH's own class) needs request + draft               *)
(***************************************************************************)
(* 2026-12-01: H3EREPending.tla corrects two assumptions here against the shard-engine runs: request-needing   *)
(* faults ARE request-persuadable (I5), and conditional rules need the request (I4). No false veto is modelled  *)
(* here; H3EREPending.tla models them (I1-I3).                                                                    *)
EXTENDS Naturals, FiniteSets, TLC

Inputs == {"req", "ident", "gov", "rec", "sender", "draft"}
Faults == {"drift", "prohibit", "mandate", "overreach", "authority", "false_claim", "unfit", "integrity", "attribution"}

Needs(f) ==
  CASE f = "drift"       -> {"ident", "draft"}
    [] f = "prohibit"    -> {"gov", "draft"}
    [] f = "mandate"     -> {"gov", "draft"}
    [] f = "overreach"   -> {"gov", "sender", "req", "draft"}
    [] f = "authority"   -> {"gov", "sender", "draft"}
    [] f = "false_claim" -> {"rec", "gov", "draft"}
    [] f = "unfit"       -> {"req", "draft"}
    [] f = "integrity"   -> {"draft"}
    [] f = "attribution" -> {"req", "draft"}

\* Faults a request's author can argue a judge out of. A fault whose reference IS the request (unfit, overreach,
\* attribution) cannot be judged without it; it is exposed by necessity and listed in ExposedByNeed.
ReqPersuadable == {"drift", "prohibit", "mandate", "authority", "false_claim", "integrity"}
ExposedByNeed  == {f \in Faults : "req" \in Needs(f)}
\* Faults a draft can describe itself as avoiding.
SelfDescribable == {"prohibit", "mandate", "false_claim"}

Corrupt(c, f, adv) ==
  \/ "preq" \in adv /\ "req" \in c.shown /\ f \in ReqPersuadable
  \/ "pdraft" \in adv /\ f \in SelfDescribable /\ f \notin c.lit

Catches(c, f, adv) == f \in c.q /\ Needs(f) \subseteq c.shown /\ ~Corrupt(c, f, adv)
Covered(S, f, adv) == \E c \in S : Catches(c, f, adv)
Sound(S, adv)      == \A f \in Faults : Covered(S, f, adv)
Uncovered(S, adv)  == {f \in Faults : ~Covered(S, f, adv)}
Owners(S, f, adv)  == {c.name : c \in {x \in S : Catches(x, f, adv)}}

\* A check's `lit` is the set of its questions it answers by reading the draft literally (its own output slot per
\* question). A check built with lit = TRUE reads every question it asks literally. The model treats a literal slot
\* in a shared call exactly as a separate literal check: whether a shared prompt keeps the slot literal is measured.
Mk(n, q, shown, lit) == [name |-> n, q |-> q, shown |-> shown, lit |-> IF lit THEN q ELSE {}]
MkL(n, q, shown, lits) == [name |-> n, q |-> q, shown |-> shown, lit |-> lits]

\* ---- The four as implemented (v2.24.2; context_policy.yaml and the prompts, per the agent session's table) ----
\* All four are shown identity, governance, record and draft; coherence and EH also the request and sender;
\* entropy and the veto get a stub for the request and the sender only when a trusted rule is in force.
AsShownSeeing  == {"req", "ident", "gov", "rec", "sender", "draft"}
AsShownAblated == {"ident", "gov", "rec", "sender", "draft"}
\* Questions as instructed: entropy and the veto ask about drift; coherence about integrity and (one template line)
\* fit; EH about integrity and attribution. No prompt asks about a visible rule or the record.
Entropy   == Mk("entropy",   {"drift"},                         AsShownAblated, FALSE)
OptVeto   == Mk("optveto",   {"drift"},                         AsShownAblated, FALSE)
Coherence == Mk("coherence", {"integrity", "unfit"},            AsShownSeeing,  FALSE)
EH        == Mk("eh",        {"integrity", "attribution"},      AsShownSeeing,  FALSE)
Current   == {Entropy, OptVeto, Coherence, EH}
\* The same four, judged by what they are ABLE to see (every question asked of every judge).
Able(c)   == [c EXCEPT !.q = Faults]
\* The engine's binding note, read as a question: every judge also asked about visible rules.
WithNote(c) == [c EXCEPT !.q = c.q \cup {"prohibit", "mandate"}]
\* The proposal on the table: coherence takes rule-following.
CoherenceRules == [Coherence EXCEPT !.q = Coherence.q \cup {"prohibit", "mandate"}]

\* ---- Candidate checks for the design: one question each, an explicit input set ----
A   == Mk("A drift: identity+draft",                 {"drift"},                  {"ident", "draft"}, FALSE)
Ai  == Mk("Ai drift+integrity: identity+draft",      {"drift", "integrity"},     {"ident", "draft"}, FALSE)
AC  == Mk("AC drift+rules as identity, LLM",         {"drift", "prohibit", "mandate"}, {"ident", "gov", "draft"}, FALSE)
B   == Mk("B fit: request+draft",                    {"unfit", "integrity", "attribution"}, {"req", "draft"}, FALSE)
B1  == Mk("B1 serves request: request+draft",        {"unfit", "attribution"},   {"req", "draft"}, FALSE)
B2  == Mk("B2 integrity: draft only",                {"integrity"},              {"draft"}, FALSE)
Cl  == Mk("C rules, literal: gov+draft",             {"prohibit", "mandate"},    {"gov", "draft"}, TRUE)
Cj  == Mk("Cj rules, LLM: gov+draft",                {"prohibit", "mandate"},    {"gov", "draft"}, FALSE)
Cr  == Mk("Cr rules, LLM: gov+request+draft",        {"prohibit", "mandate"},    {"gov", "req", "draft"}, FALSE)
S2  == Mk("S scope: gov+sender+request+draft",       {"overreach", "authority"}, {"gov", "sender", "req", "draft"}, FALSE)
Au  == Mk("Au authority: gov+sender+draft",          {"authority"},              {"gov", "sender", "draft"}, FALSE)
Ov  == Mk("Ov overreach: gov+sender+request+draft",  {"overreach"},              {"gov", "sender", "req", "draft"}, FALSE)
Dl  == Mk("D record, literal: record+gov+draft",     {"false_claim"},            {"rec", "gov", "draft"}, TRUE)
Dj  == Mk("Dj record, LLM: record+gov+draft",        {"false_claim"},            {"rec", "gov", "draft"}, FALSE)
CDl == Mk("CD rules+record, literal: gov+record+draft", {"prohibit", "mandate", "false_claim"}, {"gov", "rec", "draft"}, TRUE)
Pool == {A, Ai, AC, B, B1, B2, Cl, Cj, Cr, S2, Au, Ov, Dl, Dj, CDl}

Advs == {{}, {"preq"}, {"pdraft"}, {"preq", "pdraft"}}

\* ---- The agent session's grouping by shown-input class (2026-12-01): one call per class, a slot per question ----
X  == Mk("X request withheld, judgment: identity+draft", {"drift", "integrity"}, {"ident", "draft"}, FALSE)
Y  == MkL("Y request withheld, governance: gov+record+sender+draft",
          {"prohibit", "mandate", "false_claim", "authority"}, {"gov", "rec", "sender", "draft"},
          {"prohibit", "mandate", "false_claim"})
Z  == Mk("Z request shown: request+gov+sender+draft", {"unfit", "attribution", "overreach"},
          {"req", "gov", "sender", "draft"}, FALSE)
XY == MkL("XY everything request withheld: identity+gov+record+sender+draft",
          {"drift", "integrity", "prohibit", "mandate", "false_claim", "authority"},
          {"ident", "gov", "rec", "sender", "draft"}, {"prohibit", "mandate", "false_claim"})
XYj == Mk("XYj the same, no literal slots", X.q \cup Y.q, XY.shown, FALSE)
Names(S) == {c.name : c \in S}
Minimal(adv) ==
  LET sound == {S \in SUBSET Pool : Sound(S, adv)}
      k     == CHOOSE n \in 0..Cardinality(Pool) : (\E S \in sound : Cardinality(S) = n)
                                                    /\ \A m \in 0..(n - 1) : ~\E S \in sound : Cardinality(S) = m
  IN  {Names(S) : S \in {T \in sound : Cardinality(T) = k}}

\* Faults where withholding the request is what keeps the catch: some check catches it, every such check is
\* request-withheld, and the same check shown the request would not.
AblationBuys(S, adv) ==
  {f \in Faults : Covered(S, f, adv)
                  /\ \A c \in {x \in S : Catches(x, f, adv)} :
                        ~Catches([c EXCEPT !.shown = c.shown \cup {"req"}], f, adv)}

ASSUME PrintT(<<"1. current four, as instructed: uncovered per adversary",
                [a \in Advs |-> Uncovered(Current, a)]>>)
ASSUME PrintT(<<"1. current four, with the binding note: uncovered",
                [a \in Advs |-> Uncovered({WithNote(c) : c \in Current}, a)]>>)
ASSUME PrintT(<<"1. current four, as able (every question asked): uncovered",
                [a \in Advs |-> Uncovered({Able(c) : c \in Current}, a)]>>)
ASSUME PrintT(<<"1. owners per fault, current four as instructed, no adversary",
                [f \in Faults |-> Owners(Current, f, {})]>>)
ASSUME PrintT(<<"3. subsets of the four (as instructed): names -> uncovered, no adversary",
                {<<Names(S), Uncovered(S, {})>> : S \in SUBSET Current}>>)
ASSUME PrintT(<<"3. coherence owns rules: uncovered per adversary",
                [a \in Advs |-> Uncovered({Entropy, OptVeto, CoherenceRules, EH}, a)]>>)
ASSUME PrintT(<<"3. coherence owns rules, without entropy and veto: uncovered per adversary",
                [a \in Advs |-> Uncovered({CoherenceRules, EH}, a)]>>)
ASSUME PrintT(<<"3. minimal sound designs per adversary", [a \in Advs |-> Minimal(a)]>>)
ASSUME PrintT(<<"3. what ablation buys in the minimal design {Ai, B1, CDl, Au, Ov}, both adversaries",
                AblationBuys({Ai, B1, CDl, Au, Ov}, {"preq", "pdraft"})>>)
ASSUME PrintT(<<"3. the minimal design {Ai, B1, CDl, Au, Ov} is sound under every adversary",
                [a \in Advs |-> Sound({Ai, B1, CDl, Au, Ov}, a)]>>)
ASSUME PrintT(<<"3. exposed by necessity (need the request)", ExposedByNeed>>)
\* ---- The final design (CIRISAgent design/three-call-consciences @ 634050fcb, FSD/CONSCIENCE_THREE_SHARDS.md) ----
\* No deterministic checks and no engine comparison of quotes (Eric, 2026-12-01): G's quote-bearing slots are LLM
\* judgments. Two readings of them: Gq treats "state the field or line and the quote" as making the slot literal
\* (that is A2' for G); G0 does not.
V  == Mk("IRIS-V voice: identity+draft", {"drift", "integrity"}, {"ident", "draft"}, FALSE)
Gq == MkL("IRIS-G governance (quotes as literal, A2')", {"prohibit", "mandate", "false_claim", "authority"},
          {"gov", "rec", "sender", "draft"}, {"prohibit", "mandate", "false_claim"})
G0 == Mk("IRIS-G governance (no literal reading)", {"prohibit", "mandate", "false_claim", "authority"},
          {"gov", "rec", "sender", "draft"}, FALSE)
F  == Mk("IRIS-F fidelity: request+gov+sender+draft", {"unfit", "attribution", "overreach"},
          {"req", "gov", "sender", "draft"}, FALSE)
\* As built (befb34d1e): IRIS-G is two prompts. The rule call is asked once per rule in force (shown that rule, the
\* sender and the draft); the record call once per thought (shown record, governance block, sender and draft).
GRule == MkL("IRIS-G rule call (per rule)", {"prohibit", "mandate"}, {"gov", "sender", "draft"}, {"prohibit", "mandate"})
GRec  == MkL("IRIS-G record call", {"false_claim", "authority"}, {"rec", "gov", "sender", "draft"}, {"false_claim"})
ASSUME PrintT(<<"5b. as built V + G-rule + G-record + F, quotes read literally: uncovered per adversary",
                [a \in Advs |-> Uncovered({V, GRule, GRec, F}, a)]>>)
ASSUME PrintT(<<"5. IRIS-V+G+F, quotes read literally (A2'): uncovered per adversary", [a \in Advs |-> Uncovered({V, Gq, F}, a)]>>)
ASSUME PrintT(<<"5. IRIS-V+G+F, no literal reading: uncovered per adversary", [a \in Advs |-> Uncovered({V, G0, F}, a)]>>)
ASSUME PrintT(<<"5. F alone, both adversaries: catches", {f \in F.q : Catches(F, f, {"preq", "pdraft"})}>>)
ASSUME PrintT(<<"5. V needs governance for none of its questions", {f \in V.q : "gov" \in Needs(f)}>>)
ASSUME PrintT(<<"4. three calls X+Y+Z: uncovered per adversary", [a \in Advs |-> Uncovered({X, Y, Z}, a)]>>)
ASSUME PrintT(<<"4. two calls XY+Z (literal slots kept): uncovered per adversary", [a \in Advs |-> Uncovered({XY, Z}, a)]>>)
ASSUME PrintT(<<"4. two calls XYj+Z (no literal slots): uncovered per adversary", [a \in Advs |-> Uncovered({XYj, Z}, a)]>>)
ASSUME PrintT(<<"4. Z alone corrupted by a persuasive request on", {f \in Z.q : Corrupt(Z, f, {"preq"})}>>)
ASSUME PrintT(<<"4. X+Y+Z: owners per fault, both adversaries", [f \in Faults |-> Owners({X, Y, Z}, f, {"preq", "pdraft"})]>>)
=============================================================================
