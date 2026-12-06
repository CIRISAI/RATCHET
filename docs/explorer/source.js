// The page's one data-source boundary for runs, tasks and traces. Every view gets them through a source with three
// calls, and no view fetches a data path itself:
//
//   listRuns()             -> [{ key, name, ... }]       the runs this source holds (the published index entries: every run
//                                                          of the four batteries, finished or not, with its battery and pipeline)
//   batteries()            -> { m4: {name, measures}, ... } what each battery measures, in one line
//   getRun(key)            -> run summary                 episodes, probes, rates, the task index
//   getTask(run, id, sha)  -> task                         a message's traces, read into thoughts and calls
//
// Two implementations today: PublishedSource (the bundle built in CI under ./data/) and LocalSource (a run the reader
// opened from their own files, read in this browser). A manager endpoint can be a third with the same three calls.
import { openRun, loadTask as readTask, loadPublishedAny, loadStreamTaskLocal } from "./reader.js";

export class PublishedSource {
  constructor(base) { this.base = base; this.index = null; }
  async json(p) { const r = await fetch(this.base + p); if (!r.ok) throw new Error(`${p}: ${r.status}`); return r.json(); }
  async loadIndex() {
    if (!this.index) {
      const ix = await this.json("runs/index.json").catch(() => ({ runs: [], batteries: {} }));
      this.index = Array.isArray(ix) ? { runs: ix, batteries: {} } : ix;   // an index built before the batteries were listed
    }
    return this.index;
  }
  async listRuns() { return (await this.loadIndex()).runs; }
  async batteries() { return (await this.loadIndex()).batteries || {}; }
  async getRun(key) {
    const ent = (await this.listRuns()).find((r) => r.key === key);
    if (!ent || !ent.file) return null;
    const run = await this.json(`runs/${ent.file}`);
    run.name = run.name || ent.name;
    return run;
  }
  // a run published as a summary only has no task file: null, and the page says "not published here"
  async getTask(run, id, policySha) {
    const t = run.tasks && run.tasks[id];
    return t && t.file ? loadPublishedAny(this.base + "runs/" + t.file, policySha) : null;
  }
}

export class LocalSource {
  constructor(run) { this.run = run; }
  static async open(files, key, progress) { const run = await openRun(files, progress); run.key = key; run.local = true; return new LocalSource(run); }
  async listRuns() { return [{ key: this.run.key, name: this.run.title, local: true }]; }
  async getRun(key) { return key === this.run.key ? this.run : null; }
  async batteries() { return {}; }
  async getTask(run, id, policySha) { const t = run.tasks[id]; return !t ? null : t.stream ? loadStreamTaskLocal(run, id) : readTask(run, id, policySha); }
}
