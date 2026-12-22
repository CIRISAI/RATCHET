# NAME-1: the question in one line (preregistration). DRAFT, not frozen

DRAFT, not frozen. Committed alone, before any code (`PROCESS.md`, a registration's life, step 1).

```
task: RATCHET RT0 (or an issue: issue #NN, question K)
experiment: area.name1
status: DRAFT
rule.MAIN.answers: MAIN-UP | MAIN-NONE | MAIN-DOWN
rule.CTRL.answers: CTRL-CAUGHT | CTRL-MISSED
expected: MAIN-NONE; CTRL-CAUGHT
chance.MAIN-UP: 0.15
chance.MAIN-NONE: 0.70
chance.MAIN-DOWN: 0.15
rule.CTRL.chance: missing: a planted fault, no chance is staked on it
runs: 3 seeds
rerun: python3 experiments/AREA/name1.py --seeds 3
frozen at: not frozen
```

## 0. What is on record, read first

What is proved (and so not staked), what is measured and on which domain, and who got there first. Name each Study
record by its id.

## 1. The question

## 2. The thing studied

## 3. The rules

For each rule: the quantity, every answer with its region, and why each bar sits where it does. Exactly one answer can
come true. No bar is set from the reading it will grade.

## 4. The three relational rows

| | answer | by what proof or measurement |
|---|---|---|
| one thing or the set | | |
| which reader, kept or fresh | | |
| the joint measured or not | | |

## 5. Labels

What each possible result would be: proved, measured (on which domain), open or wager. Never rounded up.

## 6. Gates and their plants

| gate | numeric criterion | the planted fault it must catch, by an error in what it breaks |
|---|---|---|

## 7. The second instrument

The sheet: the box of quantities, the parameters, the output names and formats. No value, and not the rule under test.
Where the instrument is a model used as a judge, the second instrument is a second judge or a person, and its prompt is
the sheet.

## 8. Lessons that apply

## 9. What would stop the run, and what goes back to the research lead
