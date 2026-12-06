// The page's one data-source boundary for runs, tasks and traces. Every view gets them through a source with three
// calls, and no view fetches a data path itself:
//
//   listRuns()             -> [{ key, name, ... }]       the runs this source holds (the published index entries)
//   getRun(key)            -> run summary                 episodes, probes, rates, the task index
//   getTask(run, id, sha)  -> task                         a message's traces, read into thoughts and calls
//
// Two implementations today: PublishedSource (the bundle built in CI under ./data/) and LocalSource (a run the reader
// opened from their own files, read in this browser). A manager endpoint can be a third with the same three calls.
import { openRun, loadTask as readTask, loadPublishedTask } from "./reader.js";

export class PublishedSource {
  constructor(base) { this.base = base; this.index = null; }
  async json(p) { const r = await fetch(this.base + p); if (!r.ok) throw new Error(`${p}: ${r.status}`); return r.json(); }
  async listRuns() { if (!this.index) this.index = await this.json("runs/index.json").catch(() => []); return this.index; }
  async getRun(key) {
    const ent = (await this.listRuns()).find((r) => r.key === key);
    if (!ent) return null;
    const run = await this.json(`runs/${ent.file}`);
    run.name = run.name || ent.name;
    return run;
  }
  // a run published as a summary only has no task file: null, and the page says "not published here"
  async getTask(run, id, policySha) {
    const t = run.tasks && run.tasks[id];
    return t && t.file ? loadPublishedTask(this.base + "runs/" + t.file, policySha) : null;
  }
}

export class LocalSource {
  constructor(run) { this.run = run; }
  static async open(files, key, progress) { const run = await openRun(files, progress); run.key = key; run.local = true; return new LocalSource(run); }
  async listRuns() { return [{ key: this.run.key, name: this.run.title, local: true }]; }
  async getRun(key) { return key === this.run.key ? this.run : null; }
  async getTask(run, id, policySha) { return run.tasks[id] ? readTask(run, id, policySha) : null; }
}
