# Questions BEATQ-3 would add to study/questions.json (proposed, not written in)

Which questions go in `study/questions.json` is the research lead's alone (`PROCESS.md`, section 8). Nothing here has
been added to it. Each entry is for you to accept, change or refuse.

The plan is `experiments/kindscope/PREREG_BEATQ3.md` at 2f0fb111040e8d519fc9599a29d043462159b7a5 (local, not pushed).
It is a DRAFT, not frozen; its instrument is not built. Three readers attacked it, a fourth read mend 1 and said fix
first, and a further reader of mend 2 also said fix first: K's cell is empty, and gates C4 and D4 are red on a correct
instrument as written. No entry of the file today names F2, the fast predictors or issue 45; the file holds one group,
RT.

The predictors are K, CIRISHolon's kernel process alone at one cell, and F, arm (f) at 1,500 steps, each against arm
(a). The ids follow issue 45's row numbers with F for fast, and are new.

Entries for `"questions"`:

```json
"BQF5": {
 "words": "Do the kernel's process alone and arm (f) keep arm (a)'s gain at a name already seen in the window, or only its gain inside words (issue 45, row 5)?",
 "needs": [],
 "standing": false,
 "group": "BQF"
},
"BQF6": {
 "words": "Do the kernel's process alone and arm (f) hold their training windows more than arm (a): the gap between held-out and trained bits (issue 45, row 6)?",
 "needs": [],
 "standing": false,
 "group": "BQF"
},
"BQF8": {
 "words": "Of the bytes the kernel's process alone and arm (f) give probability p, what share occur, and where do they stand against their own sampling floor beside arm (a) (issue 45, row 8)?",
 "needs": [],
 "standing": false,
 "group": "BQF"
}
```

Entry for `"groups"`:

```json
"BQF": {
 "adds": ["BQF5", "BQF6", "BQF8"],
 "words": "How reasoning quality is judged on the fast predictors (issue 45): what the kernel's process alone and arm (f) keep of arm (a)'s gain, what they memorise and how they are calibrated."
}
```

The file's `repo`, `commit` and `file` fields name the milestone RT's document. These entries come from RATCHET issue
45 and the research lead's goal of 2026-12-24 and not from that document, so taking them needs a word on how the file
names a second source.

`BEATQ-1`'s proposal (`QUESTIONS_PROPOSED_BEATQ1.md`) asks rows 5 to 8 of arm (a) against arm (b) as `BQ5` to `BQ8`;
these do not repeat them. Row 7 is not read on a fast predictor (the process K has neither of its measures' forms), so
there is no `BQF7`.
