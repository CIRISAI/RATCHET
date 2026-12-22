export const meta = {
  name: 'study-forward',
  description: 'CIRISStudy eleven steps as a workflow: each handoff is a ciris/study/0 record, checked by code and written to a store as the work goes',
  whenToUse: 'New research on a GANTT task. args.stage is plan (steps 1-4, ends at the freeze), run (5-8), conclude (9, ends at the ruling) or learn (11).',
  phases: [
    { title: 'Read', detail: 'step 2: prior records, proofs and lessons for the task, by code first' },
    { title: 'Validate', detail: 'before any stake: is everything it would stand on still sound, by code first' },
    { title: 'Associate', detail: 'tie the new records to the old ones, and list what needs another look' },
    { title: 'Stake', detail: 'step 3: the plan, with every answer written before a look' },
    { title: 'Attack', detail: 'step 4: a different model looks for holes, once', model: 'opus' },
    { title: 'Mend', detail: 'step 4: fix the holes, write the records, check them' },
    { title: 'Build and check', detail: 'steps 5-6: instrument, second instrument, planted faults' },
    { title: 'Run and score', detail: 'steps 7-8: the planned runs, then one answer per rule' },
    { title: 'Conclude', detail: 'step 9: say only what was earned' },
    { title: 'Challenge', detail: 'step 9: a different model, shown only the sealed answers, facts and conclusion', model: 'opus' },
    { title: 'Learn', detail: 'step 11: diagnose what went wrong and test the guess' },
    { title: 'Record', detail: 'write records to the store and run the checker' },
  ],
}
// The research lead's rule of 2026-12-19: agents run on Opus or Sonnet, never on the session's own model.
const A = (p, o = {}) => agent(p, { ...o, model: o.model || (o.effort === 'low' ? 'sonnet' : 'opus') })

// ---------- the handoff templates: ciris/study/0, from format/study.schema.json ----------
const TEXT = { type: 'string', minLength: 1 }
const ID = { type: 'string', pattern: '^[a-z0-9_]+(\\.[a-z0-9_]+)*$', maxLength: 128 }
const MISSING = { type: 'object', required: ['missing'], properties: { missing: TEXT } }
const REF = { type: 'object', description: 'exactly one of {record: id}, {file: {alg:"sha-256", value}, at?}, {place: {repo, commit (40 hex), path, at?}}, {row: digest}' }
const GROUND = { type: 'object', required: ['role', 'ref'], properties: {
  role: { enum: ['proof', 'run', 'source', 'control', 'rests_on', 'case_of', 'mentions'] }, ref: REF, how: TEXT } }
const STATEMENT = { type: 'object',
  required: ['spec', 'type', 'id', 'author', 'held', 'kind', 'says', 'about', 'when', 'grounds'],
  properties: {
    spec: { const: 'ciris/study/0' }, type: { const: 'statement' }, id: ID, author: TEXT,
    held: { enum: ['asserted', 'reported'] },
    kind: { enum: ['fact', 'proof', 'conclusion', 'lesson', 'definition', 'choice', 'question'] },
    field: { enum: ['nature', 'method'] }, found: TEXT, says: TEXT,
    about: { type: 'object', required: ['what', 'name'], properties: {
      what: { enum: ['world', 'model', 'instrument', 'record', 'method', 'value'] }, name: TEXT } },
    when: TEXT, strength: { enum: ['proved', 'measured', 'open', 'wager'] },
    grounds: { type: 'array', minItems: 1, items: GROUND }, wrong_if: TEXT,
    numbers: { type: 'array', items: { type: 'object', required: ['name', 'value', 'unit'],
      properties: { name: TEXT, value: TEXT, unit: TEXT, low: TEXT, high: TEXT, out_of: TEXT } } },
    reads: { type: 'array', items: { type: 'object', required: ['readers', 'joint'], properties: {
      readers: { type: 'array', items: TEXT }, joint: { enum: ['single', 'held', 'nothing', 'not_measured'] },
      shown: TEXT, kept_from: TEXT } } },
  } }
const COMPARISON = { type: 'object',
  required: ['spec', 'type', 'id', 'author', 'statement', 'stake', 'clause', 'expected', 'chance', 'sealed', 'runs', 'state'],
  properties: {
    spec: { const: 'ciris/study/0' }, type: { const: 'comparison' }, id: ID, author: TEXT,
    statement: REF, stake: REF, clause: TEXT, expected: TEXT,
    chance: { description: 'a decimal string in (0,1], or {missing: reason}' },
    sealed: { enum: ['before', 'after', 'unknown'] }, sealed_by: { type: 'array', items: REF },
    runs: { type: 'object', required: ['planned', 'finished'], properties: { planned: { type: 'integer' }, finished: { type: 'integer' } } },
    state: { enum: ['scored', 'void', 'not_run', 'unfinished'] },
    match: { enum: ['met', 'missed', 'unclear'] }, effect: { enum: ['found', 'none', 'unclear'] },
    verdict: TEXT, why: TEXT } }
const USE = { type: 'object', required: ['spec', 'type', 'id', 'author', 'statement', 'task', 'method', 'role', 'why'],
  properties: { spec: { const: 'ciris/study/0' }, type: { const: 'use' }, id: ID, author: TEXT, statement: REF, task: TEXT,
    method: MISSING, role: { enum: ['premise', 'test', 'limit', 'lesson', 'background'] }, why: TEXT } }
const LINK = { type: 'object', required: ['spec', 'type', 'id', 'author', 'from', 'relation', 'to', 'because'],
  properties: { spec: { const: 'ciris/study/0' }, type: { const: 'link' }, id: ID, author: TEXT, from: REF, to: REF,
    relation: { enum: ['tests', 'supports', 'contradicts', 'qualifies', 'corrects', 'repeats', 'same_evidence', 'led_to', 'part_of', 'spoils', 'credits', 'related'] },
    because: TEXT } }
const RECORDS = { type: 'array', items: { type: 'object', required: ['spec', 'type', 'id', 'author'] } }

// step 2's handoff
const PRIOR = { type: 'object', required: ['prior', 'gaps'], properties: {
  prior: { type: 'array', items: { type: 'object', required: ['ref', 'says', 'role', 'standing'], properties: {
    ref: { type: 'string', description: 'a Study record id, or repo path:line at a full commit' },
    says: TEXT, role: { enum: ['premise', 'test', 'limit', 'lesson', 'background', 'proof'] },
    standing: { type: 'string', description: 'measured / proved / open; its comparison (sealed, met or missed); whether disputed or waiting for a person; what speaks against it' } } } },
  missed_rules: { type: 'array', items: TEXT }, lessons: { type: 'array', items: TEXT },
  gaps: { type: 'array', items: TEXT }, tools_run: { type: 'array', items: TEXT } } }

// step 3's handoff: the plan, carrying the seven things bank.py looks for
const PLAN = { type: 'object',
  required: ['experiment', 'task', 'goal', 'why', 'thing', 'based_on', 'settled_by_proof', 'instrument', 'second_instrument', 'checks', 'rules', 'runs', 'surprise', 'readers', 'bars', 'cost', 'rerun', 'not_claimed', 'stake_path'],
  properties: {
    experiment: ID, task: TEXT, goal: TEXT, why: TEXT, thing: TEXT,
    based_on: { type: 'array', items: { type: 'object', required: ['ref', 'how'], properties: { ref: TEXT, how: TEXT } } },
    settled_by_proof: { type: 'array', items: TEXT, description: 'what a proof already settles, so it is not tested again' },
    instrument: TEXT, second_instrument: TEXT,
    checks: { type: 'array', items: { type: 'object', required: ['gate', 'planted_fault'], properties: { gate: TEXT, planted_fault: TEXT } } },
    rules: { type: 'array', minItems: 1, items: { type: 'object', required: ['clause', 'quantity', 'answers', 'expected'], properties: {
      clause: TEXT, quantity: TEXT,
      answers: { type: 'array', minItems: 2, items: { type: 'object', required: ['name', 'when', 'means', 'chance'], properties: {
        name: TEXT, when: TEXT, means: TEXT, chance: { type: 'string', description: 'a decimal in (0,1], or "missing: <reason>"' } } } },
      expected: { type: 'string', description: 'the answer the plan expects, or "none favoured"' } } } },
    runs: { type: 'object', required: ['planned', 'varied'], properties: { planned: { type: 'integer' }, varied: TEXT } },
    surprise: TEXT, readers: TEXT,
    bars: { type: 'array', items: { type: 'object', required: ['bar', 'value', 'derivation'], properties: {
      bar: TEXT, value: TEXT, derivation: { type: 'string', description: 'file:line of the derivation, or "underived"' } } } },
    cost: { type: 'object', required: ['hours', 'over_one_hour'], properties: { hours: TEXT, over_one_hour: { type: 'boolean' } } },
    rerun: TEXT, not_claimed: { type: 'array', items: TEXT }, stake_path: TEXT } }

// the soundness handoff: one row per thing the plan would stand on
const SOUND = { type: 'object', required: ['checked', 'tools_run'], properties: {
  checked: { type: 'array', items: { type: 'object', required: ['ref', 'what', 'checks', 'standing', 'why'], properties: {
    ref: TEXT, what: { enum: ['study record', 'proof', 'derivation', 'evidence file', 'result', 'instrument'] },
    checks: { type: 'array', items: { type: 'object', required: ['check', 'by', 'result'], properties: {
      check: TEXT, by: { enum: ['code', 'reading'] }, result: TEXT } } },
    standing: { enum: ['sound', 'sound with a limit', 'changed', 'missing', 'disputed', 'unchecked', 'unsound'] },
    why: TEXT, limit: TEXT } } },
  tools_run: { type: 'array', items: TEXT }, could_not_check: { type: 'array', items: TEXT } } }
// the association handoff: how the new work bears on each older record
const ASSOC = { type: 'object', required: ['links', 'needs_another_look'], properties: {
  links: { type: 'array', items: LINK },
  needs_another_look: { type: 'array', items: { type: 'object', required: ['record', 'because', 'falls'], properties: {
    record: TEXT, because: TEXT, falls: { type: 'array', items: TEXT, description: 'what study.py falls lists under it' } } } },
  tasks_touched: { type: 'array', items: TEXT } } }

const HOLES = { type: 'object', required: ['holes', 'missing', 'verdict'], properties: {
  holes: { type: 'array', items: { type: 'object', required: ['what', 'where', 'fix', 'blocks_freeze'], properties: {
    what: TEXT, where: TEXT, fix: TEXT, blocks_freeze: { type: 'boolean' } } } },
  missing: { type: 'array', items: TEXT }, verdict: { enum: ['freeze', 'fix first', 'redraft', 'do not run'] } } }

const WRITTEN = { type: 'object', required: ['written', 'check', 'commits'], properties: {
  written: { type: 'array', items: TEXT }, check: { type: 'object', required: ['holds', 'pending', 'fails'], properties: {
    holds: { type: 'integer' }, pending: { type: 'integer' }, fails: { type: 'integer' }, failures: { type: 'array', items: TEXT } } },
  commits: { type: 'array', items: TEXT }, other_checks: { type: 'array', items: TEXT }, notes: TEXT } }

// steps 5-8's handoff: the report, carrying the rest of the seven things
const REPORT = { type: 'object', required: ['gates', 'runs', 'scores', 'kept_files', 'commit', 'command', 'started', 'ended', 'amendments', 'records'], properties: {
  gates: { type: 'array', items: { type: 'object', required: ['gate', 'green', 'plant_convicted'], properties: { gate: TEXT, green: { type: 'boolean' }, plant_convicted: { type: 'boolean' }, log: TEXT } } },
  runs: { type: 'object', required: ['planned', 'finished', 'agree'], properties: { planned: { type: 'integer' }, finished: { type: 'integer' }, agree: TEXT } },
  scores: { type: 'array', items: { type: 'object', required: ['clause', 'answer', 'numbers'], properties: { clause: TEXT, answer: TEXT, numbers: TEXT, match: { enum: ['met', 'missed', 'unclear', 'none favoured'] } } } },
  kept_files: { type: 'array', items: { type: 'object', required: ['path', 'sha256'], properties: { path: TEXT, sha256: TEXT } } },
  commit: TEXT, command: TEXT, started: TEXT, ended: TEXT,
  amendments: { type: 'array', items: TEXT }, stopped: TEXT,
  records: { type: 'object', required: ['statements', 'comparisons'], properties: {
    statements: { type: 'array', items: STATEMENT }, comparisons: { type: 'array', items: COMPARISON }, links: { type: 'array', items: LINK } } } } }

const CONCLUSION = { type: 'object', required: ['conclusion', 'rests_on', 'against', 'left_to_do'], properties: {
  conclusion: STATEMENT, rests_on: { type: 'array', items: TEXT }, against: { type: 'array', items: TEXT }, left_to_do: { type: 'array', items: TEXT } } }
const CHALLENGE = { type: 'object', required: ['stands', 'objections', 'left_out'], properties: {
  stands: { type: 'boolean' }, objections: { type: 'array', items: TEXT }, left_out: { type: 'array', items: TEXT } } }

// ---------- shared words ----------
const a = args || {}
const need = ['stage', 'task', 'experiment', 'repo', 'store', 'study', 'now']
for (const k of need) if (!a[k]) throw new Error('args.' + k + ' is needed')
const J = x => JSON.stringify(x, null, 1)
const HOUSE = `
Where things are:
- The work is in the git worktree ${a.repo} (CIRISHolon). Work there, commit locally, never push.
- Forward Study records go in ${a.store}/${a.experiment}/records/, one JSON file per record, named <id>.json, in the format ciris/study/0.
- CIRISStudy is at ${a.study}: READ ONLY. format/FORMAT.md and format/study.schema.json define the records; PROCESS.md defines the steps. Its harvested records for CIRISHolon are in ${a.study}/fields/nature/holon/store/records and ../holon-documents/store/records; the brief for each task is fields/nature/holon/brief/M4/<TASK>.md.
- The checker: python3 ${a.study}/format/study.py check <folder>. It answers holds, pending or fails for each record. Never run anything in ${a.study}/harness that spends money (flow, batch, uses, stakes, links, again, conclude).
- Scratch files only under /private/tmp/claude-501/s/948155736116/scratchpad/study-fwd/${a.experiment}/.
- The time now is ${a.now}. Use the shell's date for later times.
- A statement says what was found, in its conditions. "met" never says a claim is true. A record written from a draft that no one has reviewed says so in "when".
- The evidence tool: node ${a.tool}/graph.mjs <view> --tree ${a.repo} --store ${a.study}/fields/nature/holon --forward ${a.store} --no-write. Views: --path (the route to M4 and what the graph ties to each task), --claim <steelman line or id> --down (claim, proof, evidence, experiments), --clusters (the same finding told more than once, and near duplicates with their spread of conditions), --weak (legs not green, with what would help, from ${a.store}/weak_links.json), --help for the rest. Use it FIRST to gather what is on record; open files only for what it names. If it cannot answer something this step needs, say exactly what query is missing in your return under gaps, so the tool can be extended.
- The research lead's rule for this work: lean on a statement's veracity as it stood when generated; build first, strengthen after. Check that a cited thing EXISTS where named; do not re-derive or re-judge it. Anything taken this way is marked "taken as generated, not re-checked" where it is used, so a later pass finds it.
- WHY THIS WORK, top down (Study's chain, https://cirisai.github.io/CIRISStudy/): Meta-Goal M-1, "Promote sustainable adaptive coherence enabling diverse sentient beings to pursue flourishing"; the mission of CIRISHolon, in its README's words as Study holds them: "when two walkers meet and separate, how much of their shared history do we need to predict what happens next?"; under it Study's ten studies (this lane is study holon-unify unless the task says otherwise: "Does one rule of the walk give the particles' masses and the strengths of the forces?"); under that the publication milestone the task serves and the evidence GANTT.md says it requires; then this task. The tool's brief and pictures open with this block for the task: read it, and say in your return, in one sentence, how your part serves the level above it. The arrows mean serves, not scientifically depends on; M-1 is not a quantity to maximise.
- Work from an earlier attempt at this step may already be on disk (a stake draft, a Lean file, records, a second instrument under conformance/unify/*_runs/): look first, and continue from it instead of starting again; say what you found.
- Author of every record: "CIRISHolon forward study, Claude Fable 5.2".
The task: ${a.task}
The question: ${a.question || '(as recorded in the plan)'}
Why it is asked: ${a.why || '(as recorded in the plan)'}
`
const clerk = (what, records, extra) => A(`${HOUSE}
You are the record clerk. Write these to the store, as they are, one file per record:
${J(records)}
${what}
Then: (1) run the checker on ${a.store}/${a.experiment}/records and mend only the SHAPE of a record that fails (never its meaning; if the meaning would have to change, leave it failing and say so); every ref by place needs a full 40-hex commit of a commit that holds that path, and every ref by file needs the sha256 of the file's bytes: compute them, never guess; (2) ${extra || 'run nothing else'}; (3) commit locally in ${a.repo} with a message that says which step of the process wrote these records, ending with the two lines
Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01A6v8R763WyUhHoYvtPEZSQ
Return what was written, the checker's counts, and the commit hashes in full.`, { phase: 'Record', label: 'clerk', schema: WRITTEN, effort: 'low' })

const associate = (newWhat, older) => A(`${HOUSE}
Associate. New records were just written in ${a.store}/${a.experiment}/records (${newWhat}). Older records this work stands on or bears on:
${J(older)}
(1) For each older record or result that the new work bears on, write one link record from the new record to the old: repeats, supports, tests, qualifies, corrects or contradicts, or led_to from old to new, each with "because" in one or two sentences that quote both. Use corrects only where the new record shows the old one wrong, qualifies where it narrows the old one's conditions, contradicts only when both reports have been read and cannot both hold. A link says how two records stand to each other; it never edits the old record.
(2) Make sure every new statement that depends on an older record names it in a ground of role rests_on (by record id for a Study record, by place for anything else): that tie is what makes a later change to the old record reach this one. Add what is missing to the new records' files.
(3) Copy every older Study record cited into ${a.store}/${a.experiment}/cited/ byte for byte (they are in ${a.study}/fields/nature/holon/store/records or ../holon-documents/store/records), so the checker can see them; find out from the checker's code how it reads a folder and lay the folders out so that it sees records and cited together.
(4) For each older record that got a qualifies, corrects or contradicts link, run python3 ${a.study}/format/study.py falls <folder> <id> over the cited records AND, read-only, over ${a.study}/fields/nature/holon/store/records, and list everything that rests on it: those need another look. Also list, by reading uses, which GANTT tasks the old record is tied to. Write the list to ${a.store}/${a.experiment}/NEEDS_ANOTHER_LOOK.tsv (record, relation, by which new record, what falls, tasks) and regenerate it from the link files each time, by a small script kept beside it (bash or node, no Python) so that it is made by code.
Return the links, and the list.`, { phase: 'Associate', label: 'associate', schema: ASSOC })

// ====================================================================== PLAN: steps 1-4
if (a.stage === 'plan') {
  phase('Read')
  const TID = String(a.task).split(/[ ,:]/)[0]
  const SCR = '/private/tmp/claude-501/s/948155736116/scratchpad/study-fwd/' + a.experiment
  const orient = await A(`${HOUSE}
Step 2, Read, first: draw the picture every reader of this task starts from. Run, from ${a.tool}/.. (the tool's worktree):
  mkdir -p ${SCR}
  node ${a.tool}/graph.mjs --picture-pair ${TID} --out ${SCR} --tree ${a.gantt_tree || a.repo} --store ${a.study}/fields/nature/holon --forward ${a.store} --no-write
It writes big-${TID}.png (the big picture: the whole route to M4 with this task marked "you are here"), task-${TID}.png (the double click: this task, what it stands on, what waits on it, what is already on record) and task-${TID}.brief.txt.
(see --help if an option's name differs). Then READ the two PNGs with the Read tool and the brief. Return: the three paths (big picture first); whether every label and the key are readable to you; and in under 200 words what the picture shows for this task: what it stands on and how strong that is (green, amber, red), what is already on record that bears on it, what is against, and which lessons are listed. If a command fails, return the error and the paths that did get written; the readers go on without the picture.`,
    { phase: 'Read', label: 'read:picture', effort: 'low', schema: { type: 'object', required: ['paths', 'shows'], properties: { paths: { type: 'array', items: TEXT }, readable: TEXT, shows: TEXT, error: TEXT } } })
  const PIC = orient ? `
START HERE: two pictures and a brief were drawn from the graph: the big picture (the whole route to M4, this task marked "you are here") and the double click on this task. Look at the big picture first for where this work sits and what around it is already green, then the double click for what bears on it directly. Read them first, the PNGs with the Read tool: ${orient.paths.join(', ')}. Red, amber and green on them mean only strength of evidence (green: proved, or proved and identified; amber: thin, amended or with something against; red: owed or nothing on record); the key on the image gives the rest. What the picture shows: ${orient.shows}
If the picture or the brief lists something already done that bears on your part, pull it in full with the command the brief's "To request" section gives, and use it: do not redo it. In your return, under gaps, list each thing you REQUEST that the picture names but the store does not hold in full, and each thing you expected to see on the picture and did not (so the tool can be extended).` : ''
  const reads = await parallel([
    () => A(`${HOUSE}
${PIC}
Step 2, Read, part one: what is already on record. Code before reading: start with the evidence tool (--path for this task's row and its neighbours, --weak for its legs, --claim --down for each steelman claim tied to it, --clusters for duplicates), then ${a.study}/fields/nature/holon/brief/M4/ (the files for ${a.task_files || 'the task and the tasks it needs first'}), ledger.tsv, bank.tsv and sealed.tsv, then open the records they name. Find every harvested statement, comparison and link that bears on the question: as a premise it can stand on, a test already made, a limit, or a lesson. For each give the record id, what it says, its role, and its standing: strength, its comparison (sealed before or after; met, missed or unclear), whether it is on a disputed list or waits for a person, and what speaks against it (qualifies, corrects, contradicts links). List the rules MISSED on this task's path. "met" counts are the most they could be. List what the harvest does not cover (reports newer than CIRISHolon fd430a56). ${a.read_also || ''}`,
      { phase: 'Read', label: 'read:records', schema: PRIOR }),
    () => A(`${HOUSE}
${PIC}
Step 2, Read, part two: what a proof has already settled, so that it is not tested again (the lesson M-SPINE-UNREAD). Read the Lean spine under ${a.repo}/lean/CIRISHolon/ for every theorem that bears on the question, and state each with file:line and exactly what it assumes and concludes. Say what the proofs do NOT reach. Lean 4.14.0 with the pinned Mathlib IS installed on this machine since 2026-12-18: export PATH=/Users/macmini/.elan/bin:$PATH; cd ${a.repo}/lean; nice -n 19 lake build CIRISHolon.<Module> checks one file and what it imports (the whole library takes about 7 minutes of build the first time; Mathlib is prebuilt and shared, never rebuild it and never run lake update or lake exe cache). One build at a time in a worktree: if lake reports a lock, wait and retry. Say for each theorem whether it is in the checked tree or in a draft, and for a draft, build it and say what the compiler said. ${a.proofs_also || ''}`,
      { phase: 'Read', label: 'read:proofs', schema: PRIOR }),
    () => A(`${HOUSE}
${PIC}
Step 2, Read, part three: lessons and the latest work not yet harvested. (a) Read ${a.repo}/conformance/gravity/MISFITS.md and ${a.study}/harness/lessons.json and the "Lessons for the work ahead" in ${a.study}/fields/nature/holon/brief/README.md: name each lesson that applies to this question BY ITS MISFIT ID (M-...), with the registry line, what went wrong the first time, how a plan for this question would repeat it, and the gate or wording that would stop it. Include the lessons the weak-links file and ${a.store}/*/NEEDS_ANOTHER_LOOK.tsv raise for this task. (b) Read the stakes, amendments and results of the experiments this question follows from, in ${a.repo} and in the places given here: ${a.latest || '(none given)'}. Report what each found, in its conditions, with file:line. Mark anything unreviewed as unreviewed.`,
      { phase: 'Read', label: 'read:lessons+latest', schema: PRIOR }),
  ])
  const prior = reads.filter(Boolean)
  if (prior.length < 3) log('Read: ' + (3 - prior.length) + ' of 3 readers returned nothing; the plan is drafted on what there is')

  phase('Validate')
  const sound = await A(`${HOUSE}
Before any stake is written: check that everything this work would stand on is sound today. What step 2 found:
${J(prior)}
For EACH item, by code wherever code can do it, and say for each check whether code or reading made it:
- a Study record: it holds under the checker; every evidence digest it names (see ${a.study}/fields/nature/holon/store/files.jsonl) still matches a file in ${a.repo} or on origin/main (recompute sha256; "changed" or "missing" otherwise); its comparison's sealed and match; whether it is on a disputed list (${a.study}/harness/runs/holon_*/disputed.tsv and the "again" and "settle" runs) or waits for a person; whether any link qualifies, corrects or contradicts it; whether its experiment was run again and what came (store/experiments/ID.json); whether its numbers were found in a kept file (traced.tsv).
- a proof: the theorem exists at the cited file:line with the stated hypotheses and conclusion; the file is in the tree on origin/main (so CI's lake build has checked it) or is a draft no checker has run; it has no sorry, no axiom beyond the spine's declared ones (grep); what it assumes is discharged or carried as a hypothesis. Lean 4.14.0 with the pinned Mathlib IS installed on this machine since 2026-12-18: export PATH=/Users/macmini/.elan/bin:$PATH; cd ${a.repo}/lean; nice -n 19 lake build CIRISHolon.<Module> checks one file and what it imports (the whole library takes about 7 minutes of build the first time; Mathlib is prebuilt and shared, never rebuild it and never run lake update or lake exe cache). One build at a time in a worktree: if lake reports a lock, wait and retry. Say a draft checks only if you built it here and it did.
- a derivation: every step cites a proof or a measured number at file:line; recompute its arithmetic with a short node script; say which inputs are proved, which measured and which chosen; whether it was made with a result in view; whether a review of it is on record and what it found.
- a result already read: its stake was frozen before the read (git history: the freeze commit is an ancestor of the run's commit); its gates and planted faults are in committed logs; its numbers are in kept files whose digests match; the repository's own checks pass where they are cheap to run (python3 -B Audit/prereg_audit.py on the stake; no cargo builds).
- an instrument: the kernel or binary it used is the one its record names (digest).
The research lead's rule applies here: do the checks code can do in a few minutes (the checker, digests, existence at file:line, git ancestry of freeze before run), and take the CONTENT of each item as it stood when generated. Do not re-derive, re-read at length or re-judge. Standing: sound; sound with a limit (say the limit); taken as generated (exists where named, content not re-checked: this may be stood on, and is listed for the strengthening pass); changed; missing; disputed; unsound (say why, only on a concrete contradiction in the record). Write the table to ${a.store}/${a.experiment}/SOUNDNESS.tsv with the script that made the code checks beside it (bash or node), so that it can be run again.`,
    { phase: 'Validate', label: 'validate', schema: SOUND })
  if (!sound) throw new Error('the soundness check returned nothing: no stake is written on unchecked ground')
  const shaky = sound.checked.filter(c => c.standing !== 'sound' && c.standing !== 'sound with a limit' && c.standing !== 'taken as generated')
  log('Validate: ' + sound.checked.length + ' checked, ' + shaky.length + ' not sound: ' + shaky.map(c => c.ref + ' (' + c.standing + ')').slice(0, 12).join('; '))

  phase('Stake')
  const plan = await A(`${HOUSE}
Step 3, Stake. Write the plan for this question: what is tested, why, how, and on what prior results.${PIC} What step 2 found:
${J(prior)}
What the soundness check found for each of those:
${J(sound)}
The plan may STAND ON (based_on, settled_by_proof) what is sound, sound with a limit that the plan carries as a condition, or taken as generated (list these in a section "Taken as generated, for the strengthening pass"). Anything changed, missing, disputed, unchecked or unsound is listed under not_claimed as "not stood on: <ref>, <standing>", and if the plan cannot be made without it, the plan says what has to be checked first and stakes nothing that depends on it.

Write the stake as a markdown file in the repository's own form (read two recent stakes beside where yours will go, and the campaign rules in CLAUDE.md), at ${a.stake_path || 'a path beside the experiment it follows'}. It must carry, in a headed block at the top that code can read (one "key: value" per line), the seven things: task (the GANTT id), experiment id, every rule with every answer, the answer expected or "none favoured", a chance for each answer or "missing: <reason>", runs planned and what is varied between them, the command to run it again, and the full commit it is frozen at (left as "at freeze").
Rules of the stake:
- Say exactly what thing is studied and where its edges are, so that the thing measured is the thing named.
- Write every possible answer before any look, so that exactly one comes true. Name a branch for "the instrument could not answer".
- Every quantity read must be one the proofs speak about, or the stake says plainly that no proof does. A quantity that needs a window, a stopping time or a threshold must derive it.
- Every bar and tolerance is derived, with file:line of the derivation, or is listed as underived for the research lead. None is taken from a number already seen. Say what HAS been seen that bears on each answer.
- Every gate has a planted fault it must convict. Name a second instrument made separately.
- Three runs when the question is truly open, changing something that should not matter each time; fewer with a reason. For a deterministic computation say what is varied (threads, build, machine, order).
- Say what would be a surprise large enough to run again.
- Estimate the cost. If any run takes more than an hour, say so: it returns to the research lead.
- ${a.chance_rule || 'Chances: the research lead removed chances from HAND-CARRIER-1 ("lets find out what is true"). Give "missing: the research lead rules no chances on this lane" unless the plan is a prediction, and then say which answer is expected.'}
- LESSONS REGISTERED: a section of that name, one row per misfit that applies (id as in conformance/gravity/MISFITS.md; the lesson in a sentence; how this plan would have repeated it; the rule, gate or planted fault in THIS stake that stops it, by its name in the stake). A lesson with no stopping rule is a hole: add the rule. THREE ROWS ARE REQUIRED IN EVERY STAKE, never "does not apply" without a proof or a measurement cited: the relational misfits registered 2026-12-16, which retired three lanes of earlier work.
  M-LONE-READ-FOR-A-JOINT: before the freeze, show that ONE thing alone can hold the quantity staked (cite the theorem or measurement), or stake the SET. Say what the set is here (which walkers, copies, words, readers, frames together), and check RelationalEndToEnd.lean's no-gos (frame_boundary_schedule_one_class, stationary_mixing_requires_distinct_reductions, rank_one_no_CP, heavyDoublet_comm_det) against the plan: a plan that searches a one-body or external-schedule space for something those theorems say it cannot hold is refused.
  M-READER-LEFT-OUT: name the reader; say whether it is kept or fresh, across what (hop, frame, beat); say what is dropped with its record (ReadStack.lean kept_three_thirds against fresh_three_thirds; KeptLeak.lean). For a derivation or theorem: say where the reader is in the state space or the statement, or prove that it does not enter.
  M-JOINT-NOT-MEASURED: take three reads, each with its reader, order or setting changed, and measure the joint, unless a proof or a measurement shows fewer are enough; where nobody measured it, the stake says so in not_claimed. For a derivation: state the joint object (what the parts hold together that no part holds), and whether the theorem speaks of it.
  End the section with the misfits considered and judged not to apply, each with a reason in a few words.
- The repository's own audit must admit the stake: run python3 -B Audit/prereg_audit.py on it and fix the form until it is admitted (its footer and witness lines); say the result.
- If the task is a derivation or a Lean theorem and not a kernel read: the stake states the intended statement exactly (as a Lean signature where it is a theorem), the candidates where a choice is open, and the outcomes written beforehand: proved as stated; proved only with an added hypothesis (name the kinds); refuted (what a counterexample would look like); not decided. Its gates are CI's Lean build with the axiom audit, a planted false variant that must fail to check, and a statement of what the theorem must NOT assume (so that the conclusion is not put in by hand). Say which later tasks take which outcome. Lean 4.14.0 with the pinned Mathlib IS installed on this machine since 2026-12-18: export PATH=/Users/macmini/.elan/bin:$PATH; cd ${a.repo}/lean; nice -n 19 lake build CIRISHolon.<Module> checks one file and what it imports (the whole library takes about 7 minutes of build the first time; Mathlib is prebuilt and shared, never rebuild it and never run lake update or lake exe cache). One build at a time in a worktree: if lake reports a lock, wait and retry. So for a derivation or Lean task the stake's first gate is a local build, and before the stake is returned the intended statements are written as a Lean file of SIGNATURES with full proofs where a proof is short, or as a separate draft file kept out of the root import where proofs are owed, and that file is BUILT here: a statement that does not typecheck is not staked. CI's build with the axiom audit stays the gate of record.
- Say what is not claimed.
Do not run the experiment. Do not open any sealed record. Return the plan in the template.`, { phase: 'Stake', label: 'stake', schema: PLAN })
  if (!plan) throw new Error('no plan came back')

  phase('Attack')
  const lenses = [
    ['holes', 'Look for holes in the design: a confound, a branch that cannot be reached, two answers that can both come true, an answer with no branch, a thing measured that is not the thing named, a gate that cannot fail, a planted fault that cannot convict. Ask what is missing as well as what is wrong.'],
    ['relational', 'The relational misfits (conformance/gravity/MISFITS.md: M-LONE-READ-FOR-A-JOINT, M-READER-LEFT-OUT, M-JOINT-NOT-MEASURED, registered 2026-12-16) retired three lanes of this project: one thing was studied alone to find what only a set can hold; the reader was left outside the system or replaced fresh; readers were recorded one at a time and the joint never asked. Read those three rows and RelationalEndToEnd.lean, ReadStack.lean and KeptLeak.lean. Then read the stake for exactly this failure: is the quantity staked one that a single walker, cell, word, copy, schedule or reader can hold, and where is that shown? Is the reader named, kept or fresh, inside the state or outside it? Is a joint staked or measured, or only parts? Does the plan search a space a no-go theorem already closes? Also check the stake against every other misfit its LESSONS REGISTERED section names: does the named rule really stop it? A stake that repeats a relational misfit blocks the freeze.'],
    ['bars', 'Check every number. For each bar, tolerance, window, grid, threshold and count in the stake: open the derivation it cites and say whether it derives that number; say whether the number could have been chosen with a result in view (the stake lists what was seen). Check each prior result the plan stands on against its record: does the record say what the plan says it says, and is it disputed, missed or sealed after?'],
  ]
  const attacks = (await parallel(lenses.map(([k, lens]) => () => A(`${HOUSE}
Step 4, Attack. You have not seen this plan being written.${PIC} Read the stake at ${plan.stake_path} in ${a.repo} and this summary of it:
${J(plan)}
${lens}
Read the files; trust no summary. One pass. For each hole: what, where (file:line), the fix, and whether it blocks the freeze.`,
    { phase: 'Attack', label: 'attack:' + k, schema: HOLES, model: 'opus' })))).filter(Boolean)

  phase('Mend')
  const mended = await A(`${HOUSE}
Step 4, mend. Two readers who had not seen the plan attacked it:
${J(attacks)}
Fix each hole in the stake at ${plan.stake_path}, or keep the text and say why with evidence. Do not weaken a rule to answer an objection. Then return the plan again in the template, as it now stands. List under not_claimed anything a hole showed cannot be claimed. If a reader's verdict is "do not run" or "redraft" and you agree, say so in "surprise" beginning with the word STOP, and mend nothing.`, { phase: 'Mend', label: 'mend', schema: PLAN })
  const final = mended || plan

  const recs = await A(`${HOUSE}
Write the Study records for this plan, as JSON, in the format ciris/study/0 (read ${a.study}/format/FORMAT.md and two files in ${a.study}/format/examples first). The plan:
${J(final)}
What it stands on:
${J(prior)}
Records to write, ids all beginning "${a.experiment}.":
- one statement of kind "question" (strength open): the goal;
- one statement of kind "definition": the thing studied and its edges;
- one statement of kind "choice" for each choice the plan makes that a proof does not force (instrument, runs, what is varied), each with wrong_if left out and grounds naming the stake by place;
- one statement of kind "proof" (held reported, strength proved) for each theorem the plan stands on, with a ground of role proof by place; say in "when" if the theorem is in an unchecked draft;
- one "use" for each prior Study record the plan stands on: statement {record: id}, task "${a.task}", method {missing: "no signed method yet"}, its role, and why;
- no comparison yet: nothing has been run.
Refs by place need repo "CIRISAI/CIRISHolon", a full commit that holds the path (find it with git), and the path.`, { phase: 'Mend', label: 'records', schema: { type: 'object', required: ['records'], properties: { records: RECORDS } } })

  const written = await clerk('These are the plan\'s records (steps 1 to 4).', recs ? recs.records : [],
    `run python3 -B ${a.repo}/Audit/prereg_audit.py on the stake ${final.stake_path} if that tool exists and report its last line; commit the stake ALONE first, then the records in a second commit`)
  phase('Associate')
  const assoc = await associate('the plan: a question, a definition, choices, proofs and uses', { stood_on: final.based_on, soundness: sound.checked, prior })
  return { stage: 'plan', plan: final, attacks, prior_counts: prior.map(p => p.prior.length), sound, shaky, written, assoc,
    next: 'The freeze is the research lead\'s. After it, run stage "run" with args.freeze_commit.' }
}

// ====================================================================== RUN: steps 5-8
if (a.stage === 'run') {
  if (!a.freeze_commit || !a.stake_path) throw new Error('stage run needs args.freeze_commit and args.stake_path: nothing runs before the freeze')
  phase('Build and check')
  const built = await A(`${HOUSE}
Steps 5 and 6. The stake ${a.stake_path} was frozen at ${a.freeze_commit}. Confirm that commit holds the stake and that the file is unchanged since; if not, stop and say so. Build the instrument the stake names and the second one, separately; they must agree. Run every gate with its planted fault. A gate that fails or a plant that is not convicted is fixed only by an amendment committed alone before anything is rerun, saying what had been seen. Run long jobs under nice -n 19, one at a time, with a bounded thread count; keep 5 GB of disk free. Keep every log in a committed file. Do not take a read. Return the gates.`,
    { phase: 'Build and check', label: 'build+check', schema: { type: 'object', required: ['gates', 'ready'], properties: { gates: REPORT.properties.gates, ready: { type: 'boolean' }, amendments: { type: 'array', items: TEXT }, stopped: TEXT } } })
  if (!built || !built.ready) return { stage: 'run', stopped: 'gates not green', built, next: 'A check failed: it returns to the research lead if nobody can see why.' }
  phase('Run and score')
  const report = await A(`${HOUSE}
Steps 7 and 8. Gates: ${J(built)}. Make the runs the stake ${a.stake_path} (frozen at ${a.freeze_commit}) plans, changing what it says to change. Note the time each starts and ends. If a run would take more than an hour, or the result is not one of the staked answers, stop and return with "stopped" saying why. Then score: for each rule exactly one answer, from the stake's words alone. Write the results file in the repository's form, with a headed block code can read: experiment, task, the full commit run, the command, start and end times, each rule's answer, and each kept file with its sha256. Every number in the report must be in a kept, committed file. Commit locally.
Then give the Study records: one statement of kind fact (held asserted, strength measured) per rule's whole result, with numbers[], grounds of role run by file digest and role control for the gates, and wrong_if; and one comparison per rule: stake by place at ${a.freeze_commit}, sealed "before", sealed_by that commit, runs planned and finished, state, and match (left out where the stake favoured no answer, with verdict and why). effect only for a rule about the thing studied.`,
    { phase: 'Run and score', label: 'run+score', schema: REPORT })
  if (!report) throw new Error('no report came back')
  const written = await clerk('These are the results\' records (steps 7 and 8).', [...report.records.statements, ...report.records.comparisons, ...(report.records.links || [])],
    `if ${a.study}/harness/.venv exists run its bank.py on nothing; otherwise say which of the seven things the stake and report now carry, by reading their headed blocks`)
  phase('Associate')
  const assoc = await associate('the results: one fact and one comparison for each rule', { note: 'Read the plan\'s records and its cited/ folder for what this work stands on; and search the harvested store for statements about the same thing (same experiment family, same quantity) that these results repeat, support, qualify or correct.' })
  return { stage: 'run', built, report, written, assoc, next: 'Run stage "conclude". Anything in needs_another_look goes to the research lead with it.' }
}

// ====================================================================== CONCLUDE: step 9
if (a.stage === 'conclude') {
  phase('Conclude')
  const c = await A(`${HOUSE}
Step 9. Read the records in ${a.store}/${a.experiment}/records and the files they name. Draw the conclusion: say only what was earned, with the conditions it holds under, how sure, and what is left to do. Every point names the records it rests on (grounds of role rests_on), and what speaks against it is listed too. A statement of kind conclusion, held asserted, strength measured, open or wager, with wrong_if.`,
    { phase: 'Conclude', label: 'conclude', schema: CONCLUSION })
  if (!c) throw new Error('no conclusion came back')
  phase('Challenge')
  const ch = await A(`You have not seen this work. You are given only the sealed answers, the facts and the conclusion of an experiment. Records are in ${a.store}/${a.experiment}/records (JSON, format described in ${a.study}/format/FORMAT.md); read them and the stake they name, and nothing else of the experiment's working. The conclusion:
${J(c)}
Try to knock the conclusion down. Does every point rest on a fact that was measured under a rule sealed before? Are the conditions carried? What was left out: a rule that missed, a run that died, a number quoted without its regime? Default to "does not stand" if unsure.`,
    { phase: 'Challenge', label: 'challenge', schema: CHALLENGE, model: 'opus' })
  let both = null
  if (ch && !ch.stands) both = await A(`Two readers disagree about a conclusion. Set out both sides fairly, each in its strongest form, without picking a winner, in under 300 words, for the person who will rule. The conclusion: ${J(c)} The objection: ${J(ch)}`, { phase: 'Challenge', label: 'both sides' })
  const written = await clerk('This is the conclusion (step 9). In its "reads" say who challenged it (a different Claude model, not a different maker) and whether it stood.', [c.conclusion], '')
  return { stage: 'conclude', conclusion: c, challenge: ch, both_sides: both, written, next: 'The ruling is the research lead\'s: tell people, try again or stop. A ruling cannot turn a guess into a fact.' }
}

// ====================================================================== LEARN: step 11
if (a.stage === 'learn') {
  phase('Learn')
  const l = await A(`${HOUSE}
Step 11. Something went wrong: ${a.what_went_wrong || '(read the records and amendments of this experiment and find what did)'}. Guess why, then TEST the guess against the record (a second case, or a planted mistake of the same kind). If the guess holds, write it as a statement of kind lesson (with lesson: {spot, fix, refuses}) and each case as a fact with a ground of role case_of. Compare it with the misfits already in ${a.repo}/conformance/gravity/MISFITS.md: if it is one of them, the record is a new case, not a new lesson. Change no root document.`,
    { phase: 'Learn', label: 'diagnose', schema: { type: 'object', required: ['records', 'tested', 'proposed_change'], properties: { records: RECORDS, tested: TEXT, proposed_change: TEXT } } })
  const written = await clerk('These are the lesson\'s records (step 11).', l ? l.records : [], '')
  return { stage: 'learn', lesson: l, written, next: 'A change to the steps is the research lead\'s.' }
}
throw new Error('args.stage must be plan, run, conclude or learn')
