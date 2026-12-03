# The composite language

A way to write down a whole system, not one agent's pipeline: who is in it, what can reach what, what may change,
and what is claimed about it. It is the layer the registry's other markets read; Market 4's own language
(`../m4_battery/spec/`) describes what happens inside one part.

## Four layers, one question each

| layer | kind | the question | directory |
|---|---|---|---|
| 1 | `part` | what is in it? | `parts/` |
| 2 | `route` | what can reach what? | `routes/` |
| 3 | `change` | what may change, and on whose word? | `changes/` |
| 4 | `claim` | what is said about it, and what backs that? | `claims/` |

A `system` block puts them together by id (`systems/`). Each layer only names things in the layers before it: a route
runs between parts, a change is of a part and cites a route, a claim is about a part and is made by a part.

```
part agent                      route answer                       change amend                claim battery-result
  occurrence_role: primary        from: wa                           row: identity_amendment     about: agent
  stages: ...stages-v2.24.4.m4    to: agent                          of: agent                   by: runner
                                  carries: deferral:response:{outcome}   cites: answer           status: measured
                                  scope: resolve_deferral

system m4
  parts: agent, wa, sender, runner
  routes: chat, wa-chat, guidance, defer, answer
  changes: amend
  claims: battery-result, runner-view
```

An agent part points at its stage file with `stages:`. That is the one join to the Market 4 language.

## Where the words come from

`vocab.tsv` lists every field and value with the text it is taken from, and `check.py` finds each one in that text.
The language refuses a word that is not listed.

- **cc**: CIRISConstitution at branch `rc23` (row families, envelope members, scopes, refusal tokens, capabilities).
- **holon-draft**: the holon declaration, version 0 (draft): `plain`, `parts`, `below`, `status`, `certificate`,
  `regime`, `evidence`, `pin`, `kill`, `plants`, `owed`.
- **trace-context**: rule provenances, as Market 4's language takes them.
- **language**: eleven structure words of this language (`from`, `to`, `carries`, `row`, `of`, `cites`, `about`, `by`,
  `refused_as`, `stages`, `gap`). They join blocks; none stands for a thing a text names.

web4 (draft 0.6) gives no word. It makes no rule, and the one market that would read it has nothing to read.

## Holes

`gaps.comp` holds nine `gap` blocks: things a registry market needs that no text states. Each is a row of
CIRISAI/CIRISConstitution#246. A block that would need one says so with `gap: <id>`. The language does not fill a hole
with a word of its own; when the text states it, the word goes into `vocab.tsv` and the `gap:` line comes out.

`markets.comp` says which layer each market reads and which hole it waits on. Its `reading` column (STRONG, PARTIAL,
NONE) is the Constitution session's reading of how far the text's names reach for that market, given 2026-12-03. It is
a reading, not a measurement.

## Check

```
python3 check.py            # --cc and --holon default to ~/CIRISConstitution and ~/CIRISHolon
```

It checks the words against their texts, the blocks against the words, every reference, and every hole's issue, then
prints the system layer by layer and the markets against their holes. Expected last line: `0 errors`.

## What is here and what is not

- `systems/m4.comp` is the Market 4 deployment: four parts, five routes, one change, two claims. It is a description.
  Nothing in it is measured except what `claims/m4.comp` cites.
- Fifteen fields have no use in any system here yet (`check.py` lists them): `capability`, `oversight_mode`,
  `owner_binding`, `differs_in`, `pin`, `plants`, `kill` and others. They are in the language because the texts name
  them and markets 05, 06, 09, 12, 13 and 15 read them. No system that uses them has been written.
- No market other than Market 4 has a system description, a battery or a run. That a market's contract can be scored
  from a description in this language is open for every one of them.

## Adding to it

1. A new system: one file per layer under the four directories, then a `system` block naming the ids.
2. A new word: a row in `vocab.tsv` with its text and file. If no text has it, it is a hole, not a word.
3. Run `check.py`.
