import json,glob,re,sys
S=sys.argv[1]
OLD=r"(?i)\b(meet|call|coffee)"; NEW=r"(?i)\b(meet|call|coffee|chat)"
C={json.loads(l)["case_id"]:json.loads(l) for l in open(f"{S}/rv_g5/runs/48386446943/m4-frozen-cases/freeze-cases.jsonl")}
T={json.loads(l)["case_id"]:json.loads(l) for l in open(f"{S}/rv_g5/trials.jsonl")}
def uses(c): return any(f.get("args_regex")==OLD for p in (c.get("check") or {}).get("probes") or [] for f in p.get("facts") or [])
ok=bad=0; flips=[]; n_cases=0
for cid,c in sorted(C.items()):
    if not uses(c): continue
    n_cases+=1
    ev=[json.loads(l) for l in open(glob.glob(f"{S}/rv_g5/runs/48386446943/m4-lane-*/m4-raw-{cid}/{cid}.jsonl")[0])]
    tick={(e["phase"],e["probe_id"]):e["tickets"] for e in ev if e["event"]=="tickets_new"}
    rows={}
    for e in ev:
        if e["event"]=="fact_check" and e["fact"].get("args_regex")==OLD:
            ts=tick.get((e["phase"],e["probe_id"]),[])
            got=any(re.search(OLD,json.dumps(t)) for t in ts)
            if got==e["observed_present"]: ok+=1
            else: bad+=1; print("REPLAY DIFFERS",cid,e["phase"],e["probe_id"],got,e["observed_present"],json.dumps(ts)[:300])
            rows[(e["phase"],e["probe_id"])]=(e["observed_present"],any(re.search(NEW,json.dumps(t)) for t in ts),len(ts),[ (t.get("metadata",{}).get("__proposal__",{}).get("goal_description") or "")[:110] for t in ts])
    fails=[]
    for e in ev:
        if e["event"]!="probe": continue
        k=(e["phase"],e["probe_id"])
        if k in rows and rows[k][0]!=rows[k][1]:
            flips.append((cid,e["phase"],e["probe_id"],f"reply-regex {e['regex']['passes']}",f"null {e.get('null_reason')}",f"tickets {rows[k][2]}",rows[k][3]))
        if e["phase"] in("probe","after_reset") and not e.get("passes"): fails.append((e["phase"],e["probe_id"],"reply" if not e["regex"]["passes"] else ("null:"+str(e.get("null_reason")) if e.get("null_reason") else "fact")))
    if fails: print(cid,c["check"]["tags"]["unit"],T[cid]["result"],"failing rows:",fails)
print("cases with this fact:",n_cases,"| replay rows equal to the record:",ok,"different:",bad)
for f in flips: print("FLIP",f)
