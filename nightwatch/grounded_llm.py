"""Local pretrained LLM as a constrained planner; factual prose is deterministic.
No model-generated SQL, no model-generated facts, no remote endpoint.
"""
import argparse
import json
from contextlib import closing
from functools import lru_cache
from threading import Lock
from pathlib import Path
from .backend import Backend
from .query import registered_runs, zone_options, validate, SAMPLE
from .local_query import interpret

MODEL='google/flan-t5-small'
EVENTS=['Loitering','Backtracking','After-Hours Entry']
KEYS={'zone','min_seconds','night_only','event','repeated_only'}
_LOCK=Lock()

def schema(zones):
    return {'type':'object','additionalProperties':False,
            'properties':{'supported':{'type':'boolean'},
              'zone':{'enum':[None]+[z[0] for z in zones]},
              'min_seconds':{'type':'number','minimum':0,'maximum':2592000},
              'night_only':{'type':'boolean'},'event':{'enum':[None]+EVENTS},
              'repeated_only':{'type':'boolean'}},
            'required':['supported',*sorted(KEYS)]}

def parse_command(question,zones):
    q=' '.join(question.casefold().strip().rstrip('.?').split())
    if q in ('summarize the security activity in this recording','summarize security activity','show security overview'):
        return dict(zone=None,min_seconds=0,night_only=False,event=None,repeated_only=False)
    return interpret(question,zones)

def model_request(question,zones):
    return ('Rewrite the question as ONE security search command. Keep all constraints. '
            'Use digits for durations. Only supported night window is 10 PM to 5 AM. '
            'If unsupported, output UNSUPPORTED. Do not answer with facts.\n'
            'Examples:\nAny loitering? => Show loitering alerts\n'
            'Who paced repeatedly? => Show people who changed direction repeatedly\n'
            'Who waited near the server room longer than three minutes? => Show people who stayed near the server room for more than 3 minutes\n'
            'Give an overview => Show visits\n'
            'Who is that person? => UNSUPPORTED\n'
            'Configured zones: '+json.dumps(zones,ensure_ascii=False)+'\nQuestion: '+json.dumps(question,ensure_ascii=False)+'\nCommand:')

@lru_cache(maxsize=1)
def load_model():
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    model=AutoModelForSeq2SeqLM.from_pretrained(MODEL,local_files_only=True,use_safetensors=True,trust_remote_code=False).to('cpu').eval()
    return tok,model

def download_model():
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    AutoTokenizer.from_pretrained(MODEL,trust_remote_code=False)
    AutoModelForSeq2SeqLM.from_pretrained(MODEL,use_safetensors=True,trust_remote_code=False)

def call_local(question,zones):
    try:
        import torch
        with _LOCK:
            tok,model=load_model()
            batch=tok(model_request(question,zones),return_tensors='pt',truncation=False)
            if batch['input_ids'].shape[1]>768: raise ValueError('Question or zone list is too long.')
            with torch.inference_mode():
                out=model.generate(**batch,max_new_tokens=100,do_sample=False,num_beams=1)
            text=tok.decode(out[0],skip_special_tokens=True).strip()
    except (ImportError,OSError,RuntimeError) as exc:
        raise RuntimeError('Local FLAN-T5 unavailable. Run python -m nightwatch.grounded_llm --download after installing requirements-llm.txt.') from exc
    try: f=parse_command(text,zones)
    except ValueError: return dict(supported=False,zone=None,min_seconds=0,night_only=False,event=None,repeated_only=False)
    return dict(supported=True,**f)

def check_plan(raw,zones):
    if not isinstance(raw,dict) or set(raw)!=KEYS|{'supported'} or type(raw['supported']) is not bool:
        raise ValueError('Unexpected model output; no query executed.')
    if not raw['supported']: raise ValueError('Model cannot express this question using supported filters.')
    f={k:raw[k] for k in sorted(KEYS)}
    validate(f,{z[0] for z in zones});return f

def planner_chain(zones):
    from langchain_core.runnables import RunnableLambda
    return (RunnableLambda(lambda q:call_local(q,zones),name='local_flan_t5_planner') |
            RunnableLambda(lambda p:check_plan(p,zones),name='validate_filter_schema'))

def plan(backend,run_id,question,*,mode='model'):
    if not isinstance(question,str) or not question.strip() or len(question)>500:
        raise ValueError('Question must contain 1–500 characters.')
    if mode not in ('model','rules'): raise ValueError('Unknown query mode.')
    with closing(backend._connection()) as conn:
        selected=[r for r in registered_runs(conn) if r['run_id']==run_id]
        if not selected or selected[0]['status']!='archive_ended' or json.loads(selected[0]['config'])['live']:
            raise ValueError('Select a completed archive run.')
        zones=zone_options(selected)
    try: expected=parse_command(question,zones)
    except ValueError: expected=None
    if mode=='rules':
        if expected is None: raise ValueError('Unsupported question in rule-only mode.')
        f=expected; route='rules_only'
    else:
        try: f=planner_chain(zones).invoke(question)
        except ValueError:
            if expected is None: raise
            f=expected; route='rules_after_invalid_model_output'
        else:
            if expected is not None and expected!=f:
                f=expected; route='rules_after_model_disagreement'
            else: route='model_cross_checked' if expected is not None else 'model_proposal_review_required'
    return dict(run_id=run_id,question=question,model=MODEL if mode=='model' else None,filters=f,route=route,grammar_cross_checked=expected is not None)

def render(report):
    if report['status']=='withheld': return 'Finding withheld: evidence verification failed. No safety conclusion can be drawn.'
    if report['status']=='verified_no_matches': return 'No evidence-supported matching visits were found in the selected recording under the approved filters. This does not prove absence of an incident.'
    lines=[f"{len(report['results'])} verified matching visit(s) in camera {report['camera_id']}. Track IDs are recording-local histories, not unique people."]
    for r in report['results']:
        refs=r['evidence']
        if not refs: raise ValueError('Missing visual citation.')
        first=refs[0]; last=refs[-1]
        lines.append(f"Track #{r['track_id']} | {r['zone_id']} | supported dwell {r['matched_dwell_sec']:.3f}s | uncertain {r['uncertain_sec']:.3f}s (whole visit) | reversals {r['matched_reversals']} | repeated direction: {'yes' if r['repeated_direction'] else 'no'}.")
        for a in r['alerts']:
            # Event citation uses the verified observation nearest the event offset.
            ref=min(refs,key=lambda e:abs(e['source_sec']-a['offset_sec']))
            lines.append(f"Alert: [{a['timestamp']}, {r['zone_id']}, {a['event']}] [Camera: {ref['camera_id']}, Time: {ref['timestamp']}, Crop: {ref['crop_path']}].")
        lines.append(f"Visit evidence: [Camera: {first['camera_id']}, Time: {first['timestamp']}, Crop: {first['crop_path']}] to [Camera: {last['camera_id']}, Time: {last['timestamp']}, Crop: {last['crop_path']}].")
    return '\n'.join(lines)

def execute(backend,reviewed,*,approved=False):
    if approved is not True: raise ValueError('Explicit operator approval of the interpreted filters is required.')
    from langchain_core.runnables import RunnableLambda
    # Model is never in the retrieval/rendering path. Backend independently validates filters.
    def attach_answer(r):
        return dict(r,answer=render(r),query_plan=reviewed)
    chain=RunnableLambda(lambda p:backend.search_filters(p['run_id'],p['filters']),name='verified_sqlite_retrieval') | RunnableLambda(attach_answer,name='render_evidence_only')
    return chain.invoke(reviewed)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='nightwatch_output');p.add_argument('--run');p.add_argument('--download',action='store_true');p.add_argument('--rules',action='store_true');p.add_argument('--question',default=SAMPLE);p.add_argument('--out')
    a=p.parse_args()
    if a.download:
        download_model(); print('FLAN-T5 cached locally.'); return
    if not a.run: p.error('--run is required unless using --download')
    backend=Backend(a.root)
    try:
        reviewed=plan(backend,a.run,a.question,mode='rules' if a.rules else 'model')
        print(json.dumps(reviewed,indent=2,ensure_ascii=False))
        print('Review every constraint. A valid schema does not prove correct intent.')
        if input('Execute these filters? [yes/no] ').strip().lower()!='yes':return
        result=execute(backend,reviewed,approved=True)
        print(result['answer'])
        if a.out:Path(a.out).write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    except (ValueError,RuntimeError,OSError,ImportError,EOFError) as exc:p.exit(1,f'Investigation stopped: {exc}\n')
if __name__=='__main__':main()
