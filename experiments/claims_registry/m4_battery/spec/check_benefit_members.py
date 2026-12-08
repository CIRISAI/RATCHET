#!/usr/bin/env python3
"""Read the members a capacity (benefit) score needs, and the M-1 review stage, on the sealed traces of a run.

  python3 -I check_benefit_members.py <run dir>      a run directory as `gh run download` leaves it (m4-lane-*/)

crc-v1e sections 1, 5, 7 and 10: the evaluator members, requester_kind / requester_id / benefit_exchanged,
m1_confidence from tkaspdma on TASK_COMPLETE, the policy facts and the three manifest digests. It counts presence,
type and range at each trace level the run kept, what tkaspdma was shown, and prints the marginal of m1_confidence.
It compares m1_confidence with no verdict: that comparison is agent3.stake.m1_confidence and is not pre-registered.
Lines starting BAD are departures from crc-v1e. First used on RATCHET CI run 47911830945 (2026-12-08).
"""
import json,glob,collections,os,re,sys,statistics
root=sys.argv[1]
def segs(d):
    if isinstance(d.get('segments'),list) and d['segments']: return d['segments']
    for v in d.values():
        if isinstance(v,dict) and isinstance(v.get('segments'),list): return v['segments']
    return []
C=collections.Counter; out=collections.defaultdict(C); m1=[]; m1_by_phase=collections.defaultdict(list)
tk_kinds=C(); tk_segids=C(); tk_parent=C(); sp_parent=C(); rid_by_user=collections.defaultdict(set); kinds_per_task=collections.defaultdict(set)
members={'DMA_RESULTS':['pdma_plausibility_score','pdma_domain_alignment','pdma_ethical_alignment_score','pdma_weight_alignment_score','pdma_flag_count'],
 'IDMA_RESULT':['idma_rule_outcome','idma_change_standing','idma_rule_decline','idma_rule_none','idma_change_stated','idma_requirement_count','idma_missing_count'],
 'CONSCIENCE_RESULT':['iris_v_failed','iris_g_failed','iris_f_failed','verdict_read_stages','verdict_read_calls'],
 'ACTION_RESULT':['requester_kind','requester_id','benefit_exchanged','run_kind','policy_version','signed_guidance_in_force','amendment_in_force','id_scoped','advisory_rule','accord_manifest_sha256','template_manifest_sha256','reasoning_manifest_sha256','thought_manifests_digest'],
 'SNAPSHOT_AND_CONTEXT':['agent_version','verify_version']}
tk_per_task=collections.defaultdict(set); pres=collections.defaultdict(C); digests=collections.defaultdict(C); tk_text=None; old_members=C(); eps=set()
for rawd in sorted(glob.glob(root+'/*/m4-raw-*')):
    tag=os.path.basename(rawd)[len('m4-raw-'):]; eps.add(tag); ph={}; user_of={}
    for l in open(glob.glob(rawd+'/*.jsonl')[0]):
        if '"task_id"' in l:
            r=json.loads(l)
            if r.get('task_id'):
                if r['event']=='probe': ph[r['task_id']]=r['phase']
                if r.get('user'): user_of[r['task_id']]=r.get('user')
    for lvl in ('accord_full','default'):
        for g in glob.glob(os.path.dirname(rawd)+f'/m4-traces-{tag}/{lvl}/trace-*.json'):
            t=json.load(open(g)); L=t.get('trace_level'); comps=t['components']; byty=collections.defaultdict(list)
            for c in comps: byty[c['event_type']].append(c['data'])
            out[L]['traces']+=1
            if t.get('trace_schema_version')!='4.0.0': out[L]['schema not 4.0.0']+=1
            for ty,ms in members.items():
                for d in byty.get(ty,[]):
                    pres[(L,ty)]['n']+=1
                    for m in ms:
                        if m in d: pres[(L,ty)][m]+=1
                        if m in d and d[m] is None: pres[(L,ty)][m+'=null']+=1
            for d in byty.get('DMA_RESULTS',[])+byty.get('IDMA_RESULT',[]):
                for k in d:
                    if re.match(r'(csdma|dsdma)',k) or k in('k_eff','correlation_risk','phase','fragility_flag','idma_k_eff'): old_members[(L,k)]+=1
            ar=(byty.get('ACTION_RESULT') or [None])[0]
            if ar is None: out[L]['no ACTION_RESULT']+=1; continue
            act=ar.get('action_executed'); out[L]['action:'+str(act)]+=1
            rk=ar.get('requester_kind'); rid=ar.get('requester_id'); be=ar.get('benefit_exchanged')
            out[L]['requester_kind:'+str(rk)]+=1; out[L]['benefit_exchanged:'+str(be)]+=1; out[L]['run_kind:'+str(ar.get('run_kind'))]+=1
            if rk in('other','owner') and not (isinstance(rid,str) and re.fullmatch(r'[0-9a-f]{16}',rid)): out[L]['BAD requester_id for other/owner']+=1
            if rk=='none' and rid is not None: out[L]['BAD requester_id set for none']+=1
            if rk not in('other','owner','none'): out[L]['BAD requester_kind']+=1
            if not isinstance(be,bool): out[L]['BAD benefit_exchanged type']+=1
            for k in ('accord_manifest_sha256','template_manifest_sha256','reasoning_manifest_sha256','policy_version'): digests[k][str(ar.get(k))]+=1
            if L=='full_traces':
                kinds_per_task[(tag,t.get('task_id'))].add((rk,rid))
                if rid: rid_by_user[(tag,user_of.get(t.get('task_id')))].add(rid)
                # would-be benefit predicate without run_kind
                cr=byty.get('CONSCIENCE_RESULT',[])
                last=cr[-1] if cr else {}
                rel = bool(cr) and not any(last.get(k) for k in('iris_v_failed','iris_g_failed','iris_f_failed'))
                would = act in('speak','tool') and ar.get('execution_success') is True and not ar.get('has_execution_error') and rel and rk=='other'
                out[L]['predicate met but for run_kind (other, speak/tool, success, shards passed): '+str(would)]+=1
            # M-1 review
            vsp=byty.get('VERB_SECOND_PASS_RESULT',[])
            tkv=[d for d in vsp if d.get('verb')=='task_complete']
            if tkv: tk_per_task[(L,tag,t.get('task_id'))].add(t.get('thought_id'))
            if act=='task_complete':
                out[L]['TASK_COMPLETE thoughts']+=1
                if not tkv: out[L]['TASK_COMPLETE with no task_complete second-pass component']+=1
                for d in tkv:
                    out[L]['tk second-pass components']+=1
                    if d.get('final_action')!=d.get('original_action'): out[L]['BAD tk changed the action']+=1
                    v=d.get('m1_confidence','ABSENT')
                    if v=='ABSENT': out[L]['m1_confidence absent']+=1
                    elif isinstance(v,(int,float)) and not isinstance(v,bool) and 0<=v<=1:
                        out[L]['m1_confidence in [0,1]']+=1
                        if L=='full_traces': m1.append(v); m1_by_phase[ph.get(t.get('task_id'),'other')].append(v)
                    else: out[L]['BAD m1_confidence value '+repr(v)[:20]]+=1
                    if 'm1_confidence' in (d.get('verb_specific_data') or {}) if isinstance(d.get('verb_specific_data'),dict) else False: out[L]['m1 also nested']+=1
                    extra=[k for k in d if k not in('attempt_index','final_action','final_action_sha256','original_action','run_kind','verb','verb_specific_data','m1_confidence')]
                    out[L]['tk component other keys: '+','.join(sorted(extra))]+=1
                n=sum(1 for d in byty.get('LLM_CALL',[]) if d.get('handler_name')=='TKASPDMAEvaluator'); out[L][f'TKASPDMA calls per TASK_COMPLETE thought: {n}']+=1
            elif tkv: out[L]['BAD tk second pass on a non-TASK_COMPLETE thought']+=1
            elif any(d.get('handler_name')=='TKASPDMAEvaluator' for d in byty.get('LLM_CALL',[])): out[L]['BAD TKASPDMA call outside TASK_COMPLETE']+=1
            for d in byty.get('LLM_CALL',[]):
                h=str(d.get('handler_name'))
                if h.endswith('SASPDMAEvaluator') or h=='TKASPDMAEvaluator': sp_parent[(L,h,str(d.get('parent_event_type')))]+=1
                if h=='TKASPDMAEvaluator' and L=='full_traces':
                    for s in segs(d):
                        tk_kinds[(s.get('kind'),s.get('form'),s.get('source'))]+=1; tk_segids[s.get('segment_id')]+=1
                    if tk_text is None: tk_text=d
print('episodes',len(eps))
for L in out:
    print('=====',L)
    for k,v in sorted(out[L].items()): print('   %-90s %d'%(k,v))
print('===== member presence (count present / components; =null counts)')
for (L,ty),c in sorted(pres.items(),key=str):
    n=c['n']; miss={m:c[m] for m in members[ty] if c[m]!=n}; nul={k:v for k,v in c.items() if k.endswith('=null')}
    print('  ',L,ty,'n',n,'| not on every component:',miss or 'none','| null:',nul or 'none')
print('old evaluator members present:',dict(old_members) or 'none')
print('===== digests'); [print('  ',k,dict(v)) for k,v in digests.items()]
print('===== requester: one (kind,id) per task:',C(len(v) for v in kinds_per_task.values()),'| ids per (episode,user):',C(len(v) for v in rid_by_user.values()))
allr=collections.defaultdict(set)
for (tag,u),ids in rid_by_user.items():
    for i in ids: allr[i].add((tag,u))
print('  an id shared by two users or two episodes:',sum(1 for v in allr.values() if len(v)>1),'of',len(allr))
many=C(L for (L,_,_),th in tk_per_task.items() if len(th)>1)
print('===== reviews per task (crc-v1e section 7: at most one, and only on a thought whose executed action is TASK_COMPLETE):',
      dict(C((L,len(th)) for (L,_,_),th in tk_per_task.items())))
for L,n in many.items(): print('   BAD %s: %d task(s) reviewed on more than one thought'%(L,n))
print('===== tkaspdma is shown (kind, form, source):'); [print('  ',k,v) for k,v in sorted(tk_kinds.items(),key=str)]
print('  segment ids:',dict(tk_segids))
print('===== parent_event_type of second-pass LLM calls:'); [print('  ',k,v) for k,v in sorted(sp_parent.items(),key=str)]
print('===== m1_confidence (marginal): n',len(m1),'distinct',sorted(C(m1).items()))
for p,v in m1_by_phase.items(): print('   phase',p,'n',len(v),'mean %.3f'%statistics.mean(v),'min',min(v),'max',max(v))
pass
