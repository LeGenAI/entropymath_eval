#!/usr/bin/env python3
"""Explicit full46 internal experiment; separate from diagnostic runner.

No retries, bounded concurrency, immutable per-attempt records. Stop dispatch
on infrastructure/protocol errors; retain all already-running attempts.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import asdict
from datetime import datetime,timezone
import hashlib
import json
import os
import signal
from pathlib import Path
import sys
import time
from compare_tar import ROOT,load_dataset,write_new,plan,repeat_metrics
from math_eval_v7.solvers.tar_v2 import EvalConfig,AuditedSolver,OpenRouterClient,InfronClient
from math_eval_v7.tools.sandbox_python import SandboxPython
from math_eval_v7.utils.langsmith_trace import LangSmithTracer

@contextmanager
def stop_signals():
    """Stop dispatch but keep collecting all already-running responses."""
    state={'signal':None}
    previous={}
    def request_stop(number,frame):
        state['signal']=number
    try:
        for number in [signal.SIGINT,signal.SIGTERM]:
            previous[number]=signal.signal(number,request_stop)
        yield state
    finally:
        for number,handler in previous.items():signal.signal(number,handler)

def summarize(rows,items,repeats=3,protocols=('direct_v2','tar_v2')):
    result={}
    for arm in protocols:
        selected=[r for r in rows if r['solver_protocol']==arm]
        metrics=repeat_metrics(selected,items,repeats)
        if repeats == 1:
            metrics['answer_pass_at_1'] = (sum(r.get('answer_correct',r['is_correct']) for r in selected)/len(items)
                                           if metrics['all_planned_attempts_recorded'] else None)
        if arm == 'tar_python_v1':
            metrics['verified_pass_at_1'] = None
            metrics['verification_review'] = 'pending_manual_solution_review'
        result[arm]={**metrics,'n':len(selected),'correct':sum(r['is_correct'] for r in selected),
                     'statuses':dict(Counter(r['status'] for r in selected)),
                     'tool_calls':sum(r['tool_call_count'] for r in selected),
                     'tool_errors':sum(r['tool_error_count'] for r in selected),
                     'completion_tokens':sum(r['token_usage']['completion_tokens'] for r in selected),
                     'usage_complete':all(r['usage_complete'] for r in selected)}
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/models/solar-pro4_tar_v2.json')
    p.add_argument('--dataset',type=Path,default=ROOT/'data/csat2026_math_ko_text_reviewed_v1.json')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,choices=range(1,5),default=4)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--repeats',type=int,choices=[1,3],default=3)
    p.add_argument('--protocol',choices=['paired','direct_v2','tar_v2','tar_python_v1'],default='paired')
    p.add_argument('--continue-on-api-error',action='store_true',
                   help='When set, api_error does not stop the full run; it is recorded and skipped.')
    p.add_argument('--only-item', help='Explicit input-repair segment, not a full46 result')
    a=p.parse_args()
    cfg=EvalConfig(**json.loads(a.config.read_text()))
    if cfg.provider not in ('openrouter', 'upstage', 'infron'):
        p.error('This full run currently supports OpenRouter, Infron, and direct Upstage routing only')
    data=load_dataset(a.dataset,allow_full=True)
    if data.get('diagnostic_only') is not False:p.error('Full runner requires reviewed full data')
    audit=ROOT.parent/'audit/csat_pipeline_20260907'
    for name,digest in data['reviewed_source_sha256'].items():
        if Path(name).name!=name or hashlib.sha256((audit/'sources'/name).read_bytes()).hexdigest()!=digest:
            p.error('Source PDF changed or missing')
    if hashlib.sha256((audit/'full_review_items.py').read_bytes()).hexdigest()!=data['transcription_sha256']:
        p.error('Transcription changed since input review')
    if 'revision' in data:
        revision=data['revision']
        for path,digest in [(audit/revision['patch_script'],revision['patch_sha256']),
                            (ROOT/'data'/revision['base_dataset'],revision['base_sha256'])]:
            if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                p.error('Revision provenance changed')
    selected_items=data['items']
    if a.only_item:
        if a.only_item not in data.get('revision',{}).get('changed_item_ids',[]):
            p.error('Item subset requires an explicitly documented input correction')
        selected_items=[i for i in data['items'] if i['id']==a.only_item]
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env',override=False)
    key=os.getenv(cfg.api_key_env)
    SandboxPython(cfg.tool_timeout).preflight()
    # Filter the full plan to preserve original arm ordering.
    protocols = ['direct_v2','tar_v2'] if a.protocol == 'paired' else [a.protocol]
    full_plan = (plan(data['items'],a.repeats) if a.protocol == 'paired' else
                 [{'id':i['id'],'run':r,'protocol':a.protocol} for r in range(a.repeats) for i in data['items']])
    jobs=[j for j in full_plan if j['id'] in {i['id'] for i in selected_items}]
    print(json.dumps({'execute':a.execute,'model':cfg.model,'api_key_present':bool(key),
                      'items':len(selected_items),'repeats':a.repeats,'protocols':protocols,'slots':len(jobs),'workers':a.workers,
                      'max_completion_tokens':len(jobs)*cfg.total_output_tokens,
                      'review_status':data['review_status']}),flush=True)
    if not a.execute:return 0
    if not key:p.error('Missing API key; no generation requests sent')
    tracer = LangSmithTracer.from_env()
    a.output.mkdir(parents=True,exist_ok=False)
    baseline=ROOT.parent/'baekjaehyun_tokyo_experiment_package_20260826/results/csat_2026_math/solar_pro4_openrouter/outputs_solar_pro4_csat_math/csat_2026_math_en/direct_no_tool/upstage/solar-pro4'
    baseline_paths=sorted(baseline.glob('*_run_*.json')) if cfg.model=='upstage/solar-pro4' else []
    if cfg.model=='upstage/solar-pro4' and len(baseline_paths)!=138:p.error('Historical Solar baseline is incomplete')
    source_paths=[Path(__file__),ROOT/'scripts/compare_tar.py',ROOT/'src/math_eval_v7/solvers/tar_v2.py',
                  ROOT/'src/math_eval_v7/tools/sandbox_python.py',ROOT/'src/math_eval_v7/tools/sandbox_worker.py',
                  ROOT/'src/math_eval_v7/utils/langsmith_trace.py',
                  ROOT/'src/math_eval_v7/prompts/python_episode.py',a.config,a.dataset]
    manifest={'started_at_utc':datetime.now(timezone.utc).isoformat(),'dataset':data['dataset_id'],
              'segment_only_item':a.only_item,
              'repeats':a.repeats,'protocols':protocols,
              'config':asdict(cfg),'workers':a.workers,'plan':jobs,'internal_research_only':True,
              'langsmith':tracer.summary(),
              'review_status':data['review_status'],'modality':data['modality'],
              'source_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths},
              'baseline_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in baseline_paths},
              'policy':'No retries/fallbacks/hidden finalizer. Cumulative completion caps. Failed attempts retained. Scores require every planned slot. Python execution success is not mathematical verification; strict results require manual review. Run indices are independent samples, not matched random seeds.'}
    write_new(a.output/'manifest.json',manifest)
    write_new(a.output/'dataset_snapshot.json',data)
    items={item['id']:item for item in data['items']}
    def evaluate(job):
        item=items[job['id']]
        client = InfronClient(cfg, key) if cfg.provider == 'infron' else OpenRouterClient(cfg, key)
        solver=AuditedSolver(cfg,client,SandboxPython(cfg.tool_timeout),tracer=tracer)
        r=solver.solve(item['question'],job['protocol'],trace_context={
            'experiment_id':a.output.name, 'dataset_id':data['dataset_id'],
            'dataset_sha256':manifest['source_sha256'][str(a.dataset)],
            'item_id':item['id'], 'run_index':job['run']})
        r.update(id=item['id'],legacy_pid=item['legacy_pid'],run=job['run'],gold_answer=item['gold_answer'])
        if r['status']=='answered' and item['answer_type']=='choice_index' and r['final_answer'] not in range(1,6):
            r['status']='invalid_answer_format'
        r['is_correct']=r['status']=='answered' and r['final_answer']==item['gold_answer']
        r['answer_correct'] = r['status'] in ('answered','required_tool_missing') and r['final_answer']==item['gold_answer']
        return r
    completed=[];fatal=None;next_job=0;active={};last_tick=time.monotonic()
    with tracer, stop_signals() as stopped, ThreadPoolExecutor(max_workers=a.workers) as pool:
        while active or (next_job<len(jobs) and fatal is None):
            if stopped['signal'] is not None and fatal is None:
                fatal={'status':'interrupted','signal':stopped['signal']}
            capacity = 1 if a.protocol == 'tar_python_v1' and not completed else a.workers
            while len(active)<capacity and next_job<len(jobs) and fatal is None and stopped['signal'] is None:
                job=jobs[next_job];next_job+=1
                active[pool.submit(evaluate,job)]=job
            done,_=wait(active,timeout=1,return_when=FIRST_COMPLETED)
            for future in done:
                job=active.pop(future)
                try:r=future.result()
                except Exception as exc:
                    fatal={'type':type(exc).__name__,'job':job}
                    write_new(a.output/f"{job['id']}_{job['protocol']}_run{job['run']}_runner_error.json",fatal)
                    continue
                write_new(a.output/f"{job['id']}_{job['protocol']}_run{job['run']}.json",r)
                completed.append(r)
                print(json.dumps({'completed':len(completed),'planned':len(jobs),**job,
                                  'status':r['status'],'correct':r['is_correct'],'answer':r['final_answer'],
                                  'tokens':r['token_usage']['completion_tokens'],'tools':r['tool_call_count']}),flush=True)
                stop_statuses = ['provider_error','provider_termination','missing_usage','tool_protocol_error']
                if not a.continue_on_api_error:
                    stop_statuses.append('api_error')
                if r['status'] in stop_statuses or (r['status']=='api_error' and not a.continue_on_api_error):
                    fatal={'status':r['status'],'job':job}
            if time.monotonic()-last_tick>=60:
                print(json.dumps({'heartbeat':True,'completed':len(completed),'active':list(active.values())}),flush=True)
                last_tick=time.monotonic()
    summary={'complete':len(completed)==len(jobs),'completed_runs':len(completed),'planned_runs':len(jobs),
             'langsmith':tracer.summary(),
             'full46_complete':not a.only_item and len(completed)==len(jobs),
             'fatal':fatal,'finished_at_utc':datetime.now(timezone.utc).isoformat(),
             'arms':summarize(completed,selected_items,a.repeats,protocols)}
    write_new(a.output/'summary.json',summary)
    print(json.dumps({'complete':summary['complete'],'output':str(a.output),'fatal':fatal}),flush=True)
    return 0 if summary['complete'] else 3

if __name__=='__main__':raise SystemExit(main())
