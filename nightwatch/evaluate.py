"""Compare independently annotated expected alerts against one run."""
import argparse,json,sqlite3
from pathlib import Path

def evaluate(expected,predicted,tolerance):
    # Event identity matching: event type + zone + alert onset proximity.
    # Does not validate identity continuity; score track IDs separately by hand.
    candidates=[]
    for i,e in enumerate(expected):
        for j,p in enumerate(predicted):
            err=abs(float(e['offset_sec'])-float(p['offset_sec']))
            if e['event']==p['event'] and e['zone_id']==p['zone_id'] and err<=tolerance: candidates.append((err,i,j))
    a=set();b=set();matches=[]
    for err,i,j in sorted(candidates):
        if i in a or j in b: continue
        a.add(i);b.add(j);matches.append({'expected':expected[i],'predicted':predicted[j],'absolute_delay_sec':err})
    tp=len(a);fp=len(predicted)-tp;fn=len(expected)-tp
    precision=tp/(tp+fp) if tp+fp else None
    recall=tp/(tp+fn) if tp+fn else None
    f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
    return dict(tp=tp,fp=fp,fn=fn,precision=precision,recall=recall,f1=f1,
                mean_abs_onset_error_sec=sum(m['absolute_delay_sec'] for m in matches)/tp if tp else None,
                matched=matches,missed=[e for i,e in enumerate(expected) if i not in a],false_alarms=[p for j,p in enumerate(predicted) if j not in b])

def main():
    p=argparse.ArgumentParser();p.add_argument('--ground-truth',required=True);p.add_argument('--run',required=True);p.add_argument('--db',default='nightwatch_output/events.sqlite');p.add_argument('--tolerance',type=float,default=5);p.add_argument('--out',default='nightwatch_output/evaluation.json');a=p.parse_args()
    expected=json.loads(Path(a.ground_truth).read_text(encoding='utf-8'))
    if not isinstance(expected,list): p.error('Expected a JSON list of event objects')
    with sqlite3.connect(Path(a.db).resolve().as_uri()+'?mode=ro',uri=True) as conn:
        conn.row_factory=sqlite3.Row
        predicted=[dict(r) for r in conn.execute('SELECT event,zone_id,offset_sec,track_id FROM alerts WHERE run_id=?',(a.run,))]
    result=evaluate(expected,predicted,a.tolerance);dest=Path(a.out);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ('matched','missed','false_alarms')},indent=2))
if __name__=='__main__': main()
