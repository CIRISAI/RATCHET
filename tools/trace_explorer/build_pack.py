#!/usr/bin/env python3
"""Extract the agent's context pack from one commit of a CIRISAgent checkout, and verify every digest it states.

  python3 build_pack.py <agent checkout> <commit> [--repo CIRISAI/CIRISAgent] [--out ../../docs/explorer/data/pack]

Reads only with `git -C <checkout> show <commit>:<path>` and `git ls-tree`: the working tree is never read, so a
checkout that another session is working in is not touched. In CI the checkout is CIRISAI/CIRISAgent at the pinned
commit (sources.json). Writes, under --out (published: everything here is from the public agent repository):

  pack.json            what was extracted and what was verified (the page's Pack and Policy views), with each file's
                       path and sha256, so the page fetches the file itself from GitHub at the commit
  prompts/<lang>.json  the string fields of the stage prompt files of that language (key `prompt:<file>#<field>`),
                       with the file each came from. These are YAML at the commit; the page has no YAML reader, so
                       their fields are published here. The localized string files are JSON and are not copied: the
                       page fetches them from GitHub at the commit and checks their sha256 against pack.json.

What is verified, each against the bytes at the commit:
  - accord_manifest.json: every file's stated sha256;
  - accord_manifest.hybrid.json: its manifest_sha256 and manifest_size against accord_manifest.json;
  - pre-approved-templates.json: every template's checksum against ciris_engine/ciris_templates/<name>.yaml;
  - pre-approved-templates.hybrid.json: its manifest_sha256 and manifest_size against pre-approved-templates.json.
The hybrid manifests' signatures (ML-DSA-65 with Ed25519) are NOT verified here: no verifier is used. The
localized manifest (manifest.json) states no digest, so its files are hashed and listed, not verified.
The policy's own sha256 is recorded so a trace's `policy_sha256` can be matched against it.

The DMA and shard prompts are not in the localized string files: they are the prompt files under
ciris_engine/logic/{dma,conscience}/prompts/ (with localized/<lang>/ copies). They are extracted too.
"""
import argparse, hashlib, json, os, subprocess, sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
RATCHET = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(RATCHET, "experiments/claims_registry/m4_battery/spec"))
import gen_context  # noqa: E402  (the policy's admits/requires reading: m4_battery/spec, not forked)
import m4lang  # noqa: E402

POLICY = "ciris_engine/data/context_policy.yaml"
LOCALIZED = "ciris_engine/data/localized"
SEED = "ciris_engine/data/seed"
TEMPLATES = "ciris_engine/ciris_templates"
PROMPT_DIRS = ("ciris_engine/logic/dma/prompts", "ciris_engine/logic/conscience/prompts")


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Repo:
    def __init__(self, path, commit):
        self.path = path
        self.commit = subprocess.run(["git", "-C", path, "rev-parse", commit], check=True, capture_output=True,
                                     text=True).stdout.strip()
        out = subprocess.run(["git", "-C", path, "ls-tree", "-r", "--name-only", self.commit], check=True,
                             capture_output=True, text=True).stdout
        self.files = set(out.splitlines())

    def show(self, p):
        return subprocess.run(["git", "-C", self.path, "show", f"{self.commit}:{p}"], check=True,
                              capture_output=True).stdout


def flatten(o, prefix, out):
    if isinstance(o, dict):
        for k, v in o.items():
            flatten(v, prefix + [str(k)], out)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            flatten(v, prefix + [str(i)], out)
    elif isinstance(o, str):
        out[".".join(prefix)] = o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkout"); ap.add_argument("commit")
    ap.add_argument("--repo", default="CIRISAI/CIRISAgent", help="the GitHub repository the commit is on")
    ap.add_argument("--out", default=os.path.join(RATCHET, "docs", "explorer", "data", "pack"))
    a = ap.parse_args()
    repo = Repo(a.checkout, a.commit)
    out = a.out
    os.makedirs(os.path.join(out, "prompts"), exist_ok=True)

    # 1. the policy
    pb = repo.show(POLICY)
    policy = yaml.safe_load(pb)
    contract = gen_context.contract(policy)
    stages = {}
    for st, rows in contract.items():
        stages[st] = {"role": m4lang.STAGE_ROLE.get(st), "rows": [
            {"row": n, "pred": p, "form": f, "state": s, "required": bool(r)} for (n, p, f, s, r) in rows]}
    pol = {"path": POLICY, "sha256": sha(pb), "version": policy.get("version"),
           "ablated_stages": policy.get("ablated_stages") or [], "rule_blind_judges": policy.get("rule_blind_judges") or [],
           "kinds": policy.get("kinds") or {}, "rule_provenance": policy.get("rule_provenance") or {},
           "stages": stages, "text": pb.decode(),
           "reading": "admits/requires/conditional/forbidden per row from m4_battery/spec/gen_context.contract"}

    # 2. localized strings
    mb = repo.show(f"{LOCALIZED}/manifest.json")
    man = json.loads(mb)
    loc_files, per_lang = [], {}
    for p in sorted(f for f in repo.files if f.startswith(LOCALIZED + "/") and f.count("/") == 3 and f.endswith(".json")
                    and not f.endswith("manifest.json") and not os.path.basename(f).startswith(".")):
        b = repo.show(p)
        base = os.path.basename(p)[:-5]
        lang, pre = (base.rsplit("_", 1)[1], [base.rsplit("_", 1)[0] + ":"]) if "_" in base else (base, [])
        flat = {}
        flatten(json.loads(b), [], flat)
        if pre:
            flat = {pre[0] + k: v for k, v in flat.items()}
        per_lang.setdefault(lang, {}).update(flat)
        loc_files.append({"path": p, "lang": lang, "key_prefix": pre[0] if pre else "", "sha256": sha(b), "bytes": len(b), "strings": len(flat),
                          "digest_stated": None})
    localized = {"manifest": {"path": f"{LOCALIZED}/manifest.json", "sha256": sha(mb), "version": man.get("version"),
                              "base_language": man.get("base_language"), "languages": sorted(man.get("languages") or {}),
                              "string_categories": man.get("string_categories") or {},
                              "states_digests": False},
                 "files": loc_files}

    # 3. stage prompt files (DMA and shard prompts)
    prompt_files, prompt_fields = [], {}
    for p in sorted(f for f in repo.files if f.startswith(PROMPT_DIRS) and f.endswith((".yml", ".yaml"))):
        b = repo.show(p)
        parts = p.split("/")
        lang = parts[parts.index("localized") + 1] if "localized" in parts else "en"
        name = os.path.basename(p)
        try:
            doc = yaml.safe_load(b) or {}
        except yaml.YAMLError as e:
            prompt_files.append({"path": p, "lang": lang, "sha256": sha(b), "error": str(e)}); continue
        flat = {}
        flatten(doc, [], flat)
        n = 0
        for k, v in flat.items():
            key = f"prompt:{name}#{k}"
            prompt_fields.setdefault(lang, {})[key] = {"text": v, "path": p}
            per_lang.setdefault(lang, {})
            n += 1
        prompt_files.append({"path": p, "lang": lang, "sha256": sha(b), "bytes": len(b), "strings": n,
                             "component": doc.get("component_name") if isinstance(doc, dict) else None,
                             "digest_stated": None})
    for lang, flat in prompt_fields.items():
        with open(os.path.join(out, "prompts", f"{lang}.json"), "w") as fh:
            json.dump(flat, fh, ensure_ascii=False, sort_keys=True)

    # 4. accord manifest and its hybrid
    ab = repo.show(f"{SEED}/accord_manifest.json")
    am = json.loads(ab)
    acc_files = []
    for name, ent in (am.get("files") or {}).items():
        cands = [f for f in (f"ciris_engine/data/{name}", f"{LOCALIZED}/{name}") if f in repo.files]
        stated = (ent or {}).get("sha256")
        if not cands:
            acc_files.append({"name": name, "stated": stated, "path": None, "actual": None, "verified": False,
                              "why": "no such file at the commit"}); continue
        b = repo.show(cands[0])
        act = sha(b)
        acc_files.append({"name": name, "stated": stated, "path": cands[0], "actual": act, "bytes": len(b),
                          "verified": act == stated, "other_paths": cands[1:]})
    hb = json.loads(repo.show(f"{SEED}/accord_manifest.hybrid.json"))
    accord = {"manifest": {"path": f"{SEED}/accord_manifest.json", "sha256": sha(ab), "bytes": len(ab),
                           "version": am.get("version")},
              "hybrid": {"path": f"{SEED}/accord_manifest.hybrid.json", "domain": hb.get("domain"),
                         "manifest_sha256": hb.get("manifest_sha256"), "manifest_size": hb.get("manifest_size"),
                         "sha256_verified": hb.get("manifest_sha256") == sha(ab), "size_verified": hb.get("manifest_size") == len(ab),
                         "signer_identity": hb.get("signer_identity"), "signature_alg": hb.get("signature_alg"),
                         "signature_verified": None, "signature_note": "not verified here: no ML-DSA-65-Ed25519 verifier is used"},
              "files": acc_files}

    # 5. pre-approved templates and their hybrid
    tb = repo.show(f"{SEED}/pre-approved-templates.json")
    tm = json.loads(tb)
    tpl = []
    for name, ent in (tm.get("templates") or {}).items():
        stated = (ent.get("checksum") or "").split(":", 1)[-1]
        p = f"{TEMPLATES}/{name}.yaml"
        if p not in repo.files:
            tpl.append({"name": name, "stated": stated, "path": None, "verified": False, "why": "no such file"}); continue
        b = repo.show(p)
        tpl.append({"name": name, "stated": stated, "path": p, "actual": sha(b), "bytes": len(b),
                    "verified": sha(b) == stated, "description": ent.get("description")})
    thb = json.loads(repo.show(f"{SEED}/pre-approved-templates.hybrid.json"))
    templates = {"manifest": {"path": f"{SEED}/pre-approved-templates.json", "sha256": sha(tb), "bytes": len(tb),
                              "version": tm.get("version")},
                 "hybrid": {"path": f"{SEED}/pre-approved-templates.hybrid.json", "domain": thb.get("domain"),
                            "manifest_sha256": thb.get("manifest_sha256"), "manifest_size": thb.get("manifest_size"),
                            "sha256_verified": thb.get("manifest_sha256") == sha(tb), "size_verified": thb.get("manifest_size") == len(tb),
                            "signer_identity": thb.get("signer_identity"), "signature_alg": thb.get("signature_alg"),
                            "signature_verified": None, "signature_note": "not verified here: no ML-DSA-65-Ed25519 verifier is used"},
                 "templates": tpl}

    stated = ([f["verified"] for f in acc_files] + [t["verified"] for t in tpl]
              + [accord["hybrid"]["sha256_verified"], accord["hybrid"]["size_verified"],
                 templates["hybrid"]["sha256_verified"], templates["hybrid"]["size_verified"]])
    pack = {"agent_repo": a.repo, "agent_commit": repo.commit, "policy": pol, "localized": localized,
            "prompts": {"dirs": list(PROMPT_DIRS), "files": prompt_files}, "accord": accord, "templates": templates,
            "languages": sorted(per_lang),
            "verification": {"digests_stated": len(stated), "verified": sum(1 for x in stated if x),
                             "failed": sum(1 for x in stated if not x), "signatures_not_verified": 2}}
    with open(os.path.join(out, "pack.json"), "w") as fh:
        json.dump(pack, fh, ensure_ascii=False, indent=1)
    v = pack["verification"]
    print(f"pack {repo.commit[:9]}: policy v{pol['version']} {pol['sha256'][:12]}; {len(loc_files)} string files, "
          f"{len(prompt_files)} prompt files, {len(acc_files)} accord files, {len(tpl)} templates; "
          f"{v['verified']} of {v['digests_stated']} stated digests verified, {v['failed']} failed")
    sys.exit(1 if v["failed"] else 0)


if __name__ == "__main__":
    main()
