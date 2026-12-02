import json
import os
import re
import sqlite3

# The challenge query is a duration search with reversal information, not a reversal filter.
SAMPLE = 'Show all individuals who stayed near the server room for more than 3 minutes between 10:00 PM and 5:00 AM, and note if they changed direction repeatedly.'


def sample_filters(question):
    # Deliberately limited offline demo grammar; refuse unsupported questions.
    norm=' '.join(question.lower().split()).rstrip('.')
    if norm!=' '.join(SAMPLE.lower().split()).rstrip('.'):
        raise ValueError('Offline mode supports the displayed sample question only. Use manual filters or enable the LLM for other supported queries.')
    return dict(zone='server_room', min_seconds=180, night_only=True, event=None, repeated_only=False)



def validate(f, zone_ids):
    if not isinstance(f,dict) or set(f)!= {'zone','min_seconds','night_only','event','repeated_only'}: raise ValueError('Unexpected filter fields')
    if f['zone'] is not None and (not isinstance(f['zone'],str) or f['zone'] not in zone_ids): raise ValueError('Unknown zone')
    if type(f['min_seconds']) not in (int,float) or not 0<=f['min_seconds']<=86400*30: raise ValueError('Invalid duration')
    if type(f['night_only']) is not bool or type(f['repeated_only']) is not bool: raise ValueError('Invalid boolean')
    if f['event'] not in (None,'Loitering','Backtracking','After-Hours Entry'): raise ValueError('Unknown event')


def search(conn, f, run_id=None):
    zone_ids={r[0] for r in conn.execute('SELECT DISTINCT zone_id FROM visits')}
    validate(f,zone_ids)
    dwell='night_dwell_sec' if f['night_only'] else 'dwell_sec'
    turns='night_reversals' if f['night_only'] else 'reversals'
    sql=f'SELECT *, {dwell} AS matched_dwell_sec, {turns} AS matched_reversals FROM visits WHERE 1=1'
    params=[]
    if f['min_seconds']>0 or f['night_only']:
        sql+=f' AND {dwell} > ?'; params.append(f['min_seconds'])
    if f['zone'] is not None: sql+=' AND zone_id = ?'; params.append(f['zone'])
    if run_id: sql+=' AND run_id = ?'; params.append(run_id)
    if f['event']:
        sql+=' AND EXISTS (SELECT 1 FROM alerts a WHERE a.visit_id=visits.visit_id AND a.event=?'
        params.append(f['event'])
        if f['night_only']: sql+=" AND (substr(a.timestamp,12,5)>='22:00' OR substr(a.timestamp,12,5)<'05:00')"
        sql+=')'
    if f['repeated_only']: sql+=f' AND {turns} >= 3'
    sql+=' ORDER BY matched_dwell_sec DESC LIMIT 1000'
    return [dict(r) for r in conn.execute(sql,params)]

# The legacy search() above is retained for regression tests only. All operator-facing
# queries use the evidence-backed path below.
from .evidence import replay, evidence_for, EvidenceError
from .engine import night


def registered_runs(conn):
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='security_runs'").fetchone():
        return []
    return [dict(r) for r in conn.execute('SELECT run_id,config,status FROM security_runs ORDER BY rowid DESC')]


def zone_options(runs):
    options={}
    for r in runs:
        cfg=json.loads(r['config'])
        for z in cfg['zones']:
            options[z['zone_id']]=z['name']
            options['asset:'+z['asset_type']]=z['asset_type'].replace('_',' ')+' (all configured zones for asset)'
    return sorted(options.items())


def offline_filters(question,zones):
    f=sample_filters(question)
    allowed={z[0] for z in zones}
    if 'asset:server_room' in allowed: f['zone']='asset:server_room'
    elif 'server_room' not in allowed: raise ValueError('No configured server-room asset in selected run(s).')
    return f


def _repeated(times,count,window=60.):
    return any(times[i]-times[i-count+1]<=window+1e-9 for i in range(count-1,len(times)))


# Replay trusted observations before filtering; stored derived events alone are insufficient.
def verified_search(conn,f,run_id=None):
    runs=[r for r in registered_runs(conn) if run_id is None or r['run_id']==run_id]
    validate(f,{z[0] for z in zone_options(runs)})
    results=[]; withheld=[]
    for run in runs:
        rid=run['run_id']
        try:
            cfg,visits,events,refs,status=replay(conn,rid)
            # A replay-derived visit must agree with the original indexed visit's identity
            # (run, track, zone, start). Do not expose uncommitted/missing index records.
            indexed={(r['track_id'],r['zone_id'],r['start_time']):dict(r) for r in conn.execute('SELECT * FROM visits WHERE run_id=?',(rid,))}
            alert_rows={}
            for a in conn.execute('SELECT * FROM alerts WHERE run_id=?',(rid,)):
                alert_rows[(a['visit_id'],a['event'],a['timestamp'])]=dict(a)
            local=[]
            # Validate the entire indexed run before applying operator filters.
            from datetime import datetime,timedelta
            start=datetime.fromisoformat(cfg['start'])
            expected_visits=set(); expected_alerts=set()
            for v in visits:
                key=(v.track,v.zone.zone_id,(start+timedelta(seconds=v.start)).isoformat())
                index=indexed.get(key)
                if index is None or key in expected_visits: raise EvidenceError('Missing or duplicate indexed visit')
                expected_visits.add(key)
                if (abs(index['dwell_sec']-v.dwell)>1e-6 or abs(index['night_dwell_sec']-v.night_dwell)>1e-6 or index['reversals']!=len(v.reversals) or index['night_reversals']!=len(v.night_reversals) or index['end_time']!=(start+timedelta(seconds=v.last)).isoformat() or index['status']!=v.status):
                    raise EvidenceError('Visit index disagrees with temporal evidence')
                for e in events.get(v.visit_id,[]):
                    akey=(index['visit_id'],e['event'],e['timestamp']); a=alert_rows.get(akey)
                    if a is None or a['track_id']!=v.track or a['zone_id']!=v.zone.zone_id or abs(a['offset_sec']-e['offset_sec'])>1e-6 or a['reason']!=e['reason'] or abs(a['dwell_sec']-e['dwell_sec'])>1e-6 or a['reversals']!=e['reversals']:
                        raise EvidenceError('Alert index disagrees with temporal evidence')
                    expected_alerts.add(akey)
            if expected_visits!=set(indexed) or expected_alerts!=set(alert_rows): raise EvidenceError('Unexpected indexed visit or alert')
            if len(indexed)!=conn.execute('SELECT COUNT(*) FROM visits WHERE run_id=?',(rid,)).fetchone()[0] or len(alert_rows)!=conn.execute('SELECT COUNT(*) FROM alerts WHERE run_id=?',(rid,)).fetchone()[0]: raise EvidenceError('Duplicate indexed visit or alert')
            from datetime import datetime,timedelta
            start=datetime.fromisoformat(cfg['start'])
            for v in visits:
                zone=v.zone
                if f['zone'] not in (None,zone.zone_id,'asset:'+zone.asset_type): continue
                d=v.night_dwell if f['night_only'] else v.dwell
                if (f['min_seconds']>0 or f['night_only'] and not f['event']) and d<=f['min_seconds']+1e-8: continue
                turns=v.night_reversals if f['night_only'] else v.reversals
                repeated=_repeated(turns,cfg['turn_count'])
                if f['repeated_only'] and not repeated: continue
                ev=events.get(v.visit_id,[])
                matching=[e for e in ev if (not f['night_only'] or night(start+timedelta(seconds=v.start) if e['event']=='After-Hours Entry' else datetime.fromisoformat(e['timestamp']))) and (not f['event'] or e['event']==f['event'])]
                if f['event'] and not matching: continue
                ts=(start+timedelta(seconds=v.start)).isoformat()
                index=indexed.get((v.track,zone.zone_id,ts))
                if index is None: raise EvidenceError('Replayed visit missing from index')
                if (abs(index['dwell_sec']-v.dwell)>1e-6 or abs(index['night_dwell_sec']-v.night_dwell)>1e-6 or index['reversals']!=len(v.reversals) or index['night_reversals']!=len(v.night_reversals)):
                    raise EvidenceError('Visit index disagrees with temporal evidence')
                summaries=[]
                for e in matching:
                    a=alert_rows.get((index['visit_id'],e['event'],e['timestamp']))
                    if a is None: raise EvidenceError('Replayed alert missing from index')
                    summaries.append(dict(event_id=a['event_id'],event=e['event'],timestamp=e['timestamp'],offset_sec=e['offset_sec'],reason=e['reason'],entry_observed_at=(start+timedelta(seconds=v.start)).isoformat() if e['event']=='After-Hours Entry' else None))
                selected,history=evidence_for(v,refs,cfg,ev)
                # Keep full observation history for audit/export. Include explicit before-entry reference.
                local.append(dict(run_id=rid,visit_id=index['visit_id'],camera_id=cfg['camera_id'],source=cfg['source'],
                    track_id=v.track,zone_id=zone.zone_id,zone_name=zone.name,asset_type=zone.asset_type,simulation=zone.simulation,
                    start_time=ts,end_time=(start+timedelta(seconds=v.last)).isoformat(),status=v.status,run_status=status,
                    matched_dwell_sec=round(d,3),observed_dwell_sec=round(v.dwell,3),uncertain_sec=round(v.uncertain,3),
                    matched_reversals=len(turns),repeated_direction=repeated,entry_kind=v.entry_kind,
                    alerts=summaries,evidence=selected,observation_history=history))
            results.extend(local)
        except (EvidenceError,ValueError,OSError,KeyError,TypeError,IndexError,OverflowError,sqlite3.Error) as exc:
            withheld.append(dict(run_id=rid,reason=str(exc)))
    results.sort(key=lambda r:r['matched_dwell_sec'],reverse=True)
    return results,withheld


def main():
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser(description='Read-only evidence-verified investigation')
    p.add_argument('--db',default='nightwatch_output/events.sqlite')
    p.add_argument('--run',required=True)
    p.add_argument('--mode',choices=['sample','local','review'],default='local')
    p.add_argument('--question',default=SAMPLE)
    p.add_argument('--out',default=None,help='Optional full evidence JSON export')
    a=p.parse_args()
    with sqlite3.connect(Path(a.db).resolve().as_uri()+'?mode=ro',uri=True) as conn:
        conn.row_factory=sqlite3.Row;conn.execute('BEGIN')
        runs=[r for r in registered_runs(conn) if r['run_id']==a.run]
        if not runs: p.error('Unknown or pre-ledger run; rerun using nightwatch.run')
        opts=zone_options(runs)
        if a.mode=='sample': f=offline_filters(a.question,opts)
        elif a.mode=='local':
            from .local_query import interpretation_chain
            f=interpretation_chain(opts).invoke(a.question)
        else: f=dict(zone=None,min_seconds=0,night_only=False,event=None,repeated_only=False)
        rows,withheld=verified_search(conn,f,a.run)
        print(json.dumps(dict(filters=f,verified_visits=len(rows),withheld=withheld,results=[{k:v for k,v in r.items() if k!='observation_history'} for r in rows]),indent=2))
        if a.out: Path(a.out).write_text(json.dumps(dict(filters=f,results=rows,withheld=withheld),indent=2),encoding='utf-8')
        if withheld: raise SystemExit(2)

if __name__=='__main__':main()
