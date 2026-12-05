# Stake agent3.stake.trace_reach, frozen 2026-12-05

**Claim.** A trace that agent 3.0 seals on a server 0.6 node and shares is not shown, on 0.6, to have reached another
node once and only once. Agent 3.0 runs on a ciris-server 0.6.0 candidate wheel (5e85048f, path-patched, persist
b2917703; `m4_battery/local/smoke-sets.json`); the release wheel is not built.

**What reads it.** A run in which a 3.0 node with a capture and replication grant shares sealed traces with a second
node, and the second node's store is read directly (not the sender's local answer).

Line `reach`:
- `admitted_once`: every shared trace is held once on the receiver.
- `refused`: at least one shared trace is refused by the receiver.
- `doubled`: at least one shared trace is held twice on the receiver.
- `not_readable`: the run cannot read the receiver's store (the agent reports only its local answer).

Line `persist_mix` (read only on a run with one node on persist 62.0.4 and one on 62.0.5):
- `mutual_refusal`: rows of each version are refused by the other.
- `admitted`: they are admitted.

**Evidence before the freeze.** Held in RATCHET: the wheel and its persist commit (`smoke-sets.json`); persist admits
no trace format 4.0.0 at 62.0.4, and its re-pin to schema blob a678e501 is committed on a 62.0.5 branch, not
released (`release/calibration/crc-v1e/README.md`, sections 1 and 8). Held in CIRISAgent's CHANGELOG at ed1d7ac92,
"Known limits at 3.0", not in RATCHET: whether a shared trace reached another node cannot be read on 0.6; the release
gate asserts admission, not reach; delegated sessions are refused on 0.6.0 until CIRISPersist#1296. Relayed to this
declarer and read in no artifact of RATCHET: that shared traces are refused or doubled on 0.6 until persist 62.0.5,
and that 62.0.4 and 62.0.5 rows refuse each other. Nothing here is measured.
