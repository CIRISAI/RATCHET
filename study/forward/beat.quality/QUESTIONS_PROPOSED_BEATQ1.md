# Questions BEATQ-1 would add to study/questions.json (proposed, not written in)

Which questions go in `study/questions.json` is the research lead's alone (`PROCESS.md`, section 8). Nothing here has
been added to it. Each entry is for you to accept, change or refuse.

The plan is `experiments/kindscope/PREREG_BEATQ1.md` at 3d6053da06bf145174e6a7838889b6bac2733127 (local, not pushed).
It is a DRAFT, not frozen; nothing has been run. Three readers attacked it, a fourth read mend 1 and said fix first,
and a further reader of mend 2 also said fix first. No entry of the file today names F2 or issue 45; the file holds one
group, RT.

Entries for `"questions"` (ids `BQ5` to `BQ8` follow issue 45's row numbers, and are new):

```json
"BQ5": {
 "words": "Does arm (a) save more bits than arm (b) at a name it has already seen in the window (issue 45, row 5)?",
 "needs": [],
 "standing": false,
 "group": "BQ"
},
"BQ6": {
 "words": "Does arm (a) hold its training windows more than arm (b): the gap between held-out and trained bits (issue 45, row 6)?",
 "needs": [],
 "standing": false,
 "group": "BQ"
},
"BQ7": {
 "words": "Does training make the seeds of arm (a) agree more than the seeds of arm (b), and does arm (a) make stronger w-channels (issue 45, row 7)?",
 "needs": [],
 "standing": false,
 "group": "BQ"
},
"BQ8": {
 "words": "Of the bytes each arm gives probability p, what share occur, and is either arm nearer its own sampling floor (issue 45, row 8)?",
 "needs": [],
 "standing": false,
 "group": "BQ"
}
```

Entry for `"groups"`:

```json
"BQ": {
 "adds": ["BQ5", "BQ6", "BQ7", "BQ8"],
 "words": "How reasoning quality on F2's arms is judged (issue 45): what the arms put out and how alike their seeds are."
}
```

The file's `repo`, `commit` and `file` fields name the milestone RT's document. These entries come from RATCHET issue
45 and not from that document, so taking them needs a word on how the file names a second source.

Rows 1 to 4 and the claim's clauses are BEATQ-2's and are not proposed here.
