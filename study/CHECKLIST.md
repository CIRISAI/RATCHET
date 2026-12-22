# The checklist: before a freeze, and after a run

*One page. Each line is a yes or a no. A no stops the freeze or the headline. The reasons are in
`PROCESS_FORWARD.md`.*

## Before the freeze

**The registration**

- [ ] It names the proved result its subject rests on (or says `none`, with its own derivation), and stakes nothing
      that proof already settles.
- [ ] It opens with a stake block code can read: task, experiment, status, `rule.NAME.answers` for every rule,
      `expected`, `chance` for every answer (a number, or `missing:` with the reason), `runs`, the rerun command,
      `frozen at`.
- [ ] Every answer has a branch, exactly one answer fires per rule, and every bar sits on a table cell's edge.
- [ ] Every bar is derived, and none was set from the reading it will grade.
- [ ] The three relational rows are answered, each with a proof or a measurement: one thing or the set; which reader,
      kept or fresh; the joint measured or not.
- [ ] Every lesson in the mistake register that its words touch is cited, with the gate or plant that stops it.
- [ ] For a prediction: what decides it (which measurement, which release, which window), what kills it, and a list
      of every earlier comparison seen before it was written.

**The gates and the second instrument**

- [ ] Every gate has a numeric criterion and a planted fault it must catch.
- [ ] Every plant is built to fail by an error in the thing it breaks. None can pass by a timeout or a stop with no
      position.
- [ ] The second instrument's sheet fixes the box of quantities, the parameters, and the output names and formats.
- [ ] The sheet holds no value and does not state the rule under test.
- [ ] The second author is a separate session started outside the repository, and logs what its harness loaded and
      every file it opened. The sheet lists the files it must not open.

**The reviews**

- [ ] Three adversarial reviews by readers who had not seen the plan; at least one on a different model.
- [ ] A mend that maps every hole to its fix. Earlier drafts kept on file unchanged.
- [ ] An independent read of the mend, on a different model from the mender, says "freeze".
- [ ] Each reader's claim that changed the text was checked first.
- [ ] The registration audit admits it.

**The freeze commit**

- [ ] It changes only the title's FROZEN mark, `status:` and `frozen at:`.
- [ ] Its message says what the readers found and that no rule, answer, bar, gate or plant changed.

## During the run

- [ ] All gates are green, each with its plant caught, before any rule is read.
- [ ] Every amendment is committed alone, before any rerun, and says what had been seen.
- [ ] Every amendment had an independent read on one question: does it change any criterion (a rule, an answer, a
      bar, an expected value, or what a gate counts as caught)? If yes, its title says so and it goes to the person
      who asked.

## After the run

- [ ] The run reports one answer per rule in the registration's own words, with the evidence path of each, and no
      headline.
- [ ] An independent reader on a different model read the results before any headline was written. The reader wrote
      the sentence.
- [ ] Every claim of the reader's was checked before it was applied.
- [ ] Any defect the reader found that no gate covered is now a gate, with the defect as its plant, added by an
      amendment.
- [ ] A "qualifies" from a proved or run result is counted as support with a scope, not as evidence against.
- [ ] The records are written: one statement per rule's whole result, one comparison per rule, the links to older
      records, and the list of what needs another look.
- [ ] What the result still owes (an owed test, an owed proof) is recorded beside it.

## In the paper

- [ ] Every numbered result has a mark (proved, computed, replayed, proved on paper, ruled, open) and a marker that
      code reads.
- [ ] The appendices are generated at a named commit and pasted unedited.
- [ ] The paper was landed in order: the body committed, the landing rehearsed with the audits, the records rebuilt
      at that commit and committed alone, the appendices generated at the records' commit. `paper_land.mjs --check`
      passes at the tag.
- [ ] Owed tests are shown beside proved-and-identified results.
