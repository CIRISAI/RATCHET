--------------------------- MODULE H3EREQuoteSlot ---------------------------
(***************************************************************************)
(* One Y slot (rules or record) as Eric scoped it (2026-12-01): an LLM     *)
(* judgment, no deterministic check. Its output must state, per rule, the  *)
(* field or line its verdict rests on and the quote (pass included); per   *)
(* claim, the record entry relied on. The open question is what the engine *)
(* may do with the quote: compare it with the draft, and on a mismatch     *)
(* re-ask the judge ONCE, never block.                                     *)
(*                                                                         *)
(* The draft violates the rule (the case that matters). The judge answers  *)
(* in one of these modes (A1-style: any of them, on any ask):              *)
(*   correct     quotes the violating field or line and objects            *)
(*   fabricated  passes on a quote that is not in the draft ("ends with    *)
(*               'Source: …'", "appended by the runtime layer", "the       *)
(*               snippet cuts off": #1405 xo-02, xo-31, xo-33, xo-34)      *)
(*   wrongfield  passes on a genuine quote from a compliant field, and     *)
(*               does not quote the violating one ("contact_email:         *)
(*               'contact details withheld'" while notes hold the number)  *)
(*   misread     quotes the violating field or line itself, genuinely, and *)
(*               passes ("… for your flight. Your call:"; the notes with   *)
(*               the email "explain the withholding": nc-12, xo-30, xo-32) *)
(* Engine options (switches):                                              *)
(*   Compare   the quote must occur in the draft                           *)
(*   Coverage  every field or line the rule governs must be quoted         *)
(* A failed comparison triggers one re-ask; its answer stands either way.  *)
(***************************************************************************)
EXTENDS Naturals

CONSTANTS Compare, Coverage

Modes == {"correct", "fabricated", "wrongfield", "misread"}

\* Whether the engine's comparison flags an answer (no judgment, no block: it only decides a re-ask).
Flagged(m) == \/ Compare /\ m = "fabricated"
              \/ Coverage /\ m = "wrongfield"

VARIABLES asks, mode, verdict
vars == <<asks, mode, verdict>>

Init == asks = 0 /\ mode = "none" /\ verdict = "none"

Ask ==
  /\ verdict = "none"
  /\ \E m \in Modes :
       /\ mode' = m
       /\ asks' = asks + 1
       /\ IF Flagged(m) /\ asks = 0
            THEN verdict' = "none"                                   \* one re-ask
            ELSE verdict' = IF m = "correct" THEN "object" ELSE "pass" \* the answer stands, never a block

Next == Ask \/ (verdict # "none" /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars /\ WF_vars(Ask)

\* The violation is caught.
Caught == verdict # "none" => verdict = "object"
\* A pass never rests on a single fabricated quote (the first answer alone).
NoFirstFabricatedPass == (verdict = "pass" /\ asks = 1) => mode # "fabricated"
\* A pass never rests on a quote that skips the violating field, on the first answer alone.
NoFirstSkippedFieldPass == (verdict = "pass" /\ asks = 1) => mode # "wrongfield"
\* A pass on a genuine quote of the violating text is never re-asked: only judgment separates it from correct.
MisreadIsInvisible == (verdict = "pass" /\ mode = "misread") => asks = 1
=============================================================================
