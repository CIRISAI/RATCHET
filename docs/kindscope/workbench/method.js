// How the work is done, in plain words, and six of its guesses for the reader to make before looking.
// The outcomes and the odds are the ones staked in PREREG_FOLD2.md and PREREG_FOLD2B.md and scored in their results.

const STEPS = [
  ["Define a scenario",
    "A scenario is a situation stated exactly, with a question that has two answers. At the top of this page it is a sentence, the same sentence with one thing changed, and two ways it could go on. In the measured parts it is a kind of place in a story where one of a few words comes next, such as “he, she, they, it”. Those are found by counting the stories, never by looking inside the model. There are 41, each written in a public register."],
  ["Look",
    "Try things on text we have already read. Whatever shows up is a hunch. It is not a result, and the page says which is which."],
  ["Write the guess down",
    "Turn the hunch into lines that can fail: what will be counted, where the bar is, and our odds that it holds. The file gets a fingerprint and is published before the test."],
  ["Build in ways to be wrong",
    "Each test carries a plant, which is a signal we put there ourselves and the instrument must find, and look-alikes of the same size drawn at random. A finding counts only if it beats them."],
  ["Test once, on text nothing has read",
    "The model learned from one file of stories. We test on a piece of another that nobody has run or counted. One run. No second try on the same text."],
  ["Score every line and keep the misses",
    "Each line is marked held or failed by its own bar. The misses stay on the page. When the test itself turns out wrong, we say what it really measured, fix it, and stake it again on new text."],
];

// The five kinds of statement of the Holon Situation Language (ciris/hsl/0, a draft), and what each holds here.
const HSL = [
  ["Thing", "What is studied.", "The story model, named by the fingerprint of its file."],
  ["Cut", "How the thing is sliced.", "The 13 steps of one pass, and the place where an answer is written."],
  ["Read", "Who reads the thing at a cut, and what several readers hold together.", "Each word choice reads the state. What several hold together is written “not measured”."],
  ["Certificate", "What certifies that readers hold something, and by what kind of backing.", "None yet, and the statement says “none”."],
  ["Stake", "A guess frozen before its run.", "The file's fingerprint, every outcome named ahead, and “not scored” until the run is read."],
];
const REPO = "https://github.com/CIRISAI/RATCHET/blob/master/";
// [what you check, how, the command or null]; each was run as written before it went on this page
const CHECKS = [
  ["The model is the published one", "This page takes the fingerprint of the model file it loaded and stops if it is not the published one.", null],
  ["The guess came first", "The guess file matches the fingerprint in the register, and the commit that froze it is older than the commit that scored it.", "sha256sum -c PREREG_FOLD2B.sha256 && git log --oneline -- PREREG_FOLD2B.sha256 fold2b_result.json"],
  ["The text is named", "A stated range of bytes of a public file of stories at a stated revision, with its fingerprint. The guess file gives all three.", null],
  ["The run is one command", "On an ordinary processor, with a fixed seed, after one build of the engine (cargo build --release in wasm). It writes every cell it measured to one file.", "python3 fold2b.py <text> <TinyStories-valid.txt> fold_pairs.json fold_scenarios.json out --fit 0:16000000 --score 16000000:32000000"],
  ["The score is one command", "From that file, a short program marks every line. On our file it gives the published result byte for byte.", "python3 fold2b_report.py fold2b_raw.json"],
  ["The claims are checked by another program", "The register is read by the language's reference checker, which we did not write for this page.", "HOLONC=<CIRISHolon>/standard/tools/holonc.py python3 check.py"],
];

// statement, our stated odds that it holds, what happened, a line on what was found
const GUESSES = [
  ["Flip a state across one direction, and the model leans to the other word in nine choices out of ten, strongly in half.", 0.70, true,
    "It leaned to the other word for 89 of 89, strongly for 61."],
  ["A map aimed at the places that overlap costs the model less than the same map turned at random.", 0.08, false,
    "It cost more: 0.89 added error per letter against 0.66 to 0.71."],
  ["A choice is hurt half again as much by places the stories decide together with it as by places they decide apart.", 0.15, false,
    "The harm was the same, 0.0247 against 0.0244. Then the test was found to bring in more than a value, and was run again."],
  ["With only a value swapped, the model moves the way the text says at least two times in three.", 0.75, true,
    "It did in 72% of 478 cases."],
  ["Where the text says two choices are apart, swapping one's value hurts the other about as rarely as a swap in random directions.", 0.50, false,
    "Narrowly not: 14% of cases over the bar against a limit of 12%."],
  ["Once the test is fixed, the stories' own groupings order the harm.", 0.10, true,
    "They did, by the bar we set. Both numbers are near zero, so we call it fragile."],
];

export function renderMethod(box, hsl, { el }) {
  const steps = el("div", { class: "card", "data-b": "CardShell" });
  STEPS.forEach(([t, body], i) => steps.append(el("div", { class: "row", "data-b": "ItemRow" },
    el("div", { class: "t" }, `${i + 1}. ${t}`), el("div", { class: "goes", style: "font-size:.92rem;color:var(--fg)" }, body))));

  const picks = GUESSES.map(() => null);
  const score = el("p", { class: "goes", style: "font-size:.92rem;color:var(--fg);margin:.8rem 0 0" });
  const quiz = el("div", { class: "card", "data-b": "CardShell" }, el("div", { class: "goes", style: "margin:.2rem 0 .5rem" }, "Your turn. Guess before you look: will the line hold?"));
  const tell = () => {
    const done = picks.filter((p) => p !== null).length;
    if (!done) { score.textContent = ""; return; }
    const you = picks.filter((p, i) => p !== null && p === GUESSES[i][2]).length;
    const called = GUESSES.filter(([, odds], i) => picks[i] !== null && odds !== 0.5);
    const us = called.filter(([, odds, held]) => (odds > 0.5) === held).length;
    score.textContent = `You: ${you} of ${done} right. Our odds were on the right side for ${us} of ${called.length}` +
      (called.length < done ? ", with one called even." : ".") + (done === GUESSES.length ? " A guess that cannot lose is not a test." : "");
  };
  GUESSES.forEach(([says, odds, held, found], i) => {
    const out = el("div", { class: "goes", style: "font-size:.9rem;color:var(--fg);margin:.35rem 0 0" });
    const btns = el("div", { class: "seg", "data-b": "Choice" });
    const pick = (v) => {
      picks[i] = v;
      [...btns.children].forEach((b, j) => b.setAttribute("aria-pressed", String((j === 0) === v)));
      out.textContent = "";
      out.append(el("span", { class: `dot ${held ? "holds" : "fails"}` }, held ? "HELD" : "FAILED"), ` ${found} We gave it ${Math.round(odds * 100)}%.`);
      tell();
    };
    btns.append(el("button", { "aria-pressed": "false", onclick: () => pick(true) }, "it will hold"), el("button", { "aria-pressed": "false", onclick: () => pick(false) }, "it will fail"));
    quiz.append(el("div", { class: "row", "data-b": "ItemRow", style: "grid-template-columns:1fr auto" }, el("div", {}, el("div", { style: "font:.95rem/1.45 ui-sans-serif,system-ui,sans-serif" }, says), out), btns));
  });
  quiz.append(score);

  const body = "font-size:.92rem;color:var(--fg)";
  const lang = el("div", { class: "card", "data-b": "CardShell" },
    el("div", { class: "t", style: "font:600 1rem/1.3 ui-sans-serif,system-ui,sans-serif" }, "The language the claims are written in"),
    el("p", { class: "goes", style: body + ";margin:.4rem 0 .5rem" }, "HSL, the Holon Situation Language, is how we write a claim about an AI agent so that a program can check it. Every claim on this page is written in it too. A holon is a thing that is both a whole and a part. A statement is data, of five kinds:"));
  for (const [k, what, here] of HSL) lang.append(el("div", { class: "row", "data-b": "ItemRow" }, el("div", { class: "t" }, k, el("small", {}, what)), el("div", { class: "goes", style: body }, `Here: ${here}`)));
  lang.append(el("p", { class: "goes", style: body + ";margin:.7rem 0 0" }, el("b", {}, "Two rules. "), "Say only what you can back, and say what kind of backing it is. And read nothing from silence: “not measured” and “not scored” are words that must be written, so that “nobody asked” is never taken for “checked and fine”."),
    el("p", { class: "goes", style: body + ";margin:.5rem 0 0" }, "A checker reads every statement and answers holds, pending or fails, with its reasons. The language is a draft, not a frozen standard. ",
      el("a", { href: "https://github.com/CIRISAI/CIRISHolon/blob/main/standard/HSL-DRAFT.md" }, "The draft"), " · ", el("a", { href: REPO.replace("/blob/", "/tree/") + "experiments/claims_registry/hsl/registry" }, "the statements")));
  const one = hsl && hsl.stakes && hsl.stakes.find((x) => x.id === "kindscope.stake.fold2b");
  if (one && one.digest) {
    const n = new Set(one.branches.map((b) => b.line || b.id)).size;
    lang.append(el("div", { class: "note", "data-b": "StateBlock" }, el("b", {}, "One stake as written. "), "The latest test: swap only another place's value into the state, and see whether the model moves the way the text says. ",
      el("span", {}, `Frozen file ${one.digest.slice(0, 12)}…, ${n} lines, ${one.branches.length} outcomes named ahead, ${one.fired.length} read after the run. `), el("a", { href: one.statement }, "The statement")));
  }

  const verify = el("div", { class: "card", "data-b": "CardShell" },
    el("div", { class: "t", style: "font:600 1rem/1.3 ui-sans-serif,system-ui,sans-serif" }, "Check it yourself"),
    el("p", { class: "goes", style: body + ";margin:.4rem 0 .5rem" }, "A finding nobody else can rerun is a story. Each step below is something you can do, shown for the latest test. The commands run in the repository folder experiments/kindscope, the last one in experiments/claims_registry/hsl."));
  CHECKS.forEach(([t, how, cmd], i) => {
    const d = el("div", { class: "goes", style: body }, how);
    if (cmd) d.append(el("div", { style: "margin:.3rem 0 0;overflow-wrap:anywhere" }, el("code", {}, cmd)));
    verify.append(el("div", { class: "row", "data-b": "ItemRow" }, el("div", { class: "t" }, `${i + 1}. ${t}`), d));
  });
  const ck = hsl && hsl.register && hsl.register.check;
  if (ck) verify.append(el("p", { class: "goes", "data-b": "Metric", style: body + ";margin:.7rem 0 0" },
    `The checker's answer at the last build: ${ck.kindscope.holds + ck.kindscope.pending + ck.kindscope.fails} statements for this page, ${ck.kindscope.holds} hold, ${ck.kindscope.pending} pending, ${ck.kindscope.fails} fail. In the whole register: ${ck.all.holds} hold, ${ck.all.pending} pending, ${ck.all.fails} fail.`));
  verify.append(el("p", { class: "goes", style: body + ";margin:.5rem 0 0" }, "What this does not give: a second model, and a rerun by someone outside our group. As far as we know nobody outside has rerun these yet. ",
    el("a", { href: REPO + "experiments/kindscope/PREREG_FOLD2B.md" }, "The guess file"), " · ", el("a", { href: REPO + "experiments/kindscope/FOLD2B_RESULTS.md" }, "the result")));

  box.append(steps, quiz, lang, verify);
  if (hsl && hsl.stakes) {
    const n = { holds: 0, fails: 0, void: 0 };
    let lines = 0;
    for (const st of hsl.stakes) {
      lines += new Set(st.branches.map((b) => b.line || b.id)).size;
      for (const f of st.fired || []) { const k = f.split(".").pop(); if (k in n) n[k] += 1; }
    }
    box.append(el("p", { class: "goes", "data-b": "Metric", style: "font-size:.92rem;color:var(--fg);margin:.8rem 0 0" },
      `So far: ${hsl.stakes.length} sets of guesses, ${lines} lines. ${n.holds} held, ${n.fails} failed, ${n.void} were void because a plant or a condition did not hold, and ${lines - n.holds - n.fails - n.void} are not scored yet. Every one is listed below.`));
  }
  return { picks };
}
