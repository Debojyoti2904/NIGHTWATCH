"""Stable local archive service. No dependency on Streamlit or hosted inference.

All results are scoped to one completed run and replayed in a read transaction.
Live capture is deliberately outside this archive service's contract.
"""
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import shutil
import sqlite3
import uuid
import math
import time
from . import jobs
from .query import registered_runs, zone_options, verified_search, SAMPLE
from .local_query import interpretation_chain, investigation_chain

ALL_VISITS = dict(zone=None, min_seconds=0, night_only=False, event=None, repeated_only=False)
EVENTS = ('Loitering', 'Backtracking', 'After-Hours Entry')


def _atomic_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


# UI-independent facade for preparing, analysing and verifying completed archives.
class Backend:
    def __init__(self, root='nightwatch_output'):
        self.root = Path(root).resolve()
        self.db = self.root / 'events.sqlite'

    def inspect(self, source):
        frame, fps, count = jobs.inspect_video(source)
        h, w = frame.shape[:2]
        return dict(width=w, height=h, fps=float(fps), frames=count,
                    nominal_duration_sec=count/fps)

    def analyse(self, source, policy, start, *, device='0', fps=3, height=240,
                simulate=False, time_kind='Simulated demonstration time', anchor='foot',start_sec=0,end_sec=None,progress=None,prepared=False,dwell=180):
        started=time.monotonic()
        source = Path(source).resolve(strict=True)
        if not source.is_file(): raise ValueError('Source must be a regular video file.')
        if source.suffix.lower() not in ('.mp4','.avi','.mov','.mkv'):
            raise ValueError('Unsupported video extension.')
        if not isinstance(policy, dict) or not isinstance(policy.get('camera_id'), str) or not policy['camera_id'].strip():
            raise ValueError('Camera policy requires a nonempty camera ID.')
        dt = datetime.fromisoformat(start)
        if dt.utcoffset() is None: raise ValueError('Recording time requires a UTC offset.')
        if type(fps) is not int or fps not in (3,5,8) or height not in (240,360,480):
            raise ValueError('Invalid target FPS or height.')
        if type(simulate) is not bool: raise ValueError('Invalid simulation flag.')
        if anchor not in ('foot','center') or device not in ('0','cpu'):
            raise ValueError('Invalid anchor or device.')
        if time_kind not in ('Simulated demonstration time','Known recording time'):
            raise ValueError('Unknown time provenance.')
        meta = self.inspect(source)
        if type(prepared) is not bool or type(dwell) not in (int,float) or not math.isfinite(dwell) or dwell<=0: raise ValueError('Invalid analysis settings.')
        if prepared and (abs(meta['fps']-fps)>.01 or meta['height']!=height or start_sec!=0 or end_sec is not None or simulate): raise ValueError('Prepared analysis must use the saved video unchanged.')
        if meta['fps'] + 0.01 < fps:
            raise ValueError('Target FPS exceeds nominal source FPS; do not manufacture observations by upsampling.')
        if meta['height'] < height:
            raise ValueError('Target height exceeds source height; choose a lower analysis resolution.')
        begin,end=jobs.validate_interval(meta['nominal_duration_sec'],start_sec,end_sec)
        # Copy source to a service-owned directory; never mutate the original file.
        task = self.root/'backend_jobs'/uuid.uuid4().hex
        task.mkdir(parents=True)
        state = task/'status.json'
        status = dict(job_id=task.name, state='processing', source=source.name,
                      submitted_at=datetime.now(timezone.utc).isoformat(), input=meta, source_start_sec=begin, source_end_sec=end)
        _atomic_json(state,status)
        try:
            p = task/'policy.json'
            _atomic_json(p,policy)
            jobs.load_policy(p,policy['camera_id'])
            owned = task/('source'+source.suffix.lower())
            jobs._notify(progress,'copying input')
            shutil.copy2(source,owned)
            extras={}
            if start_sec!=0 or end_sec is not None: extras.update(start_sec=begin,end_sec=end)
            if progress is not None: extras['progress']=progress
            if prepared: extras['prepared']=True
            if dwell!=180: extras['dwell']=dwell
            result = jobs.run_job(owned,policy,start,device,fps,height,simulate,time_kind,
                                  root=self.root,anchor=anchor,**extras)
            verification_started=time.monotonic()
            jobs._notify(progress,'verifying evidence')
            report = self.report(result['run_id'])
            report['timing']=dict(before_verification_sec=verification_started-started,verification_sec=time.monotonic()-verification_started,backend_elapsed_sec=time.monotonic()-started)
            status.update(state='verified' if report['status']!='withheld' else 'withheld',
                          run_id=result['run_id'], artifacts=result)
            report['job_id'] = task.name
            report['artifacts'] = result
            report['source_interval_sec']=[begin,end]
            report['recording_time_kind']=time_kind
            report['simulated_policy']=bool(policy.get('simulation'))
            report['simulated_image']=simulate if not prepared else 'Unknown / previously prepared'
            if prepared:
                report['prepared_input']=str(source)
                from .prepared_video import digest
                try:
                    preparation=json.loads(source.with_suffix('.json').read_text(encoding='utf-8'))
                    if preparation['prepared_sha256']==digest(owned):
                        report['preparation']=preparation
                        report['simulated_image']=preparation['settings']['simulate']
                except (OSError,ValueError,KeyError): pass
            report['dwell_threshold_sec']=dwell
            _atomic_json(task/'report.json',report)
        except (Exception, KeyboardInterrupt) as exc:
            status.update(state='failed',error=str(exc))
            raise
        finally:
            _atomic_json(state,status)
        jobs._notify(progress,'complete',1,1)
        return report

    def prepare(self, source, **settings):
        from .prepared_video import prepare
        return prepare(source, **settings)

    # Inherit the saved clip dimensions and rate rather than requesting new sampling.
    def analyse_prepared(self, source, policy, start, **settings):
        meta=self.inspect(source)
        fps=round(meta['fps'])
        return self.analyse(source,policy,start,prepared=True,fps=fps,height=meta['height'],**settings)

    # Use a read-only transaction to keep each investigation on a consistent snapshot.
    def _connection(self):
        if not self.db.is_file(): raise FileNotFoundError('No backend database. Analyse a recording first.')
        conn=sqlite3.connect(self.db.as_uri()+'?mode=ro',uri=True,timeout=10)
        conn.row_factory=sqlite3.Row
        conn.execute('BEGIN')
        return conn

    def runs(self):
        if not self.db.is_file(): return []
        with closing(self._connection()) as conn:
            return [dict(run_id=r['run_id'],status=r['status'],camera_id=json.loads(r['config'])['camera_id'])
                    for r in registered_runs(conn)]

    # Scope retrieval to the selected run and enforce the evidence verification gate.
    def _retrieve(self, run_id, *, question=None, approved_filters=None, full=False):
        with closing(self._connection()) as conn:
            selected=[r for r in registered_runs(conn) if r['run_id']==run_id]
            if not selected: raise ValueError('Unknown or pre-ledger run ID.')
            row=selected[0]
            cfg=json.loads(row['config'])
            base=dict(run_id=run_id,camera_id=cfg['camera_id'],source=cfg['source'],
                      recording_start=cfg['start'],run_status=row['status'],
                      time_basis='Operator-supplied recording start; not authenticated camera time',
                      evidence_basis='Normalized analysis video coordinates and recorded detector observations')
            if row['status']!='archive_ended' or cfg['live']:
                return dict(**base,status='withheld',filters=None,results=[],
                            withheld=[dict(run_id=run_id,reason='Only completed archive runs are supported by this service.')],counts=None)
            opts=zone_options(selected)
            if approved_filters is not None:
                f=approved_filters
                rows,withheld=verified_search(conn,f,run_id)
            elif question is None:
                f=dict(ALL_VISITS)
                rows, withheld=verified_search(conn,f,run_id)
            else:
                # Required local LangChain path; no silent hosted or unvalidated fallback.
                f=interpretation_chain(opts).invoke(question)
                rows,withheld=investigation_chain(conn,run_id,opts).invoke(f)
            if withheld:
                return dict(**base,status='withheld',filters=f,results=[],withheld=withheld,counts=None)
            counts=dict(matching_visits=len(rows),events={event:len({a['event_id'] for r in rows for a in r['alerts'] if a['event']==event}) for event in EVENTS})
            # Inventory count is meaningful only after replay succeeds.
            inv=conn.execute('SELECT frame_count,observation_count FROM run_inventory WHERE run_id=?',(run_id,)).fetchone()
            counts.update(frames=inv[0],observations=inv[1])
            result=dict(**base,status='verified_matches' if rows else 'verified_no_matches',
                        filters=f,results=rows if full else [{k:v for k,v in r.items() if k!='observation_history'} for r in rows],
                        withheld=[],counts=counts)
            if question is None and approved_filters is None:
                from .analytics import build_analytics
                result['analytics']=build_analytics(conn,cfg,rows)
            return result

    def report(self,run_id,*,full=False):
        return self._retrieve(run_id,full=full)

    def search_filters(self,run_id,filters,*,full=False):
        """Execute reviewed filters through the same read-only replay gate."""
        if not isinstance(filters,dict): raise ValueError("Expected reviewed filter object.")
        return self._retrieve(run_id,approved_filters=filters,full=full)

    def prepare_question(self, run_id, question, *, mode='model'):
        from .grounded_llm import plan
        return plan(self, run_id, question, mode=mode)

    def answer_question(self, reviewed, *, approved=False):
        from .grounded_llm import execute
        return execute(self, reviewed, approved=approved)

    def ask(self,run_id,question,*,full=False):
        if not isinstance(question,str) or not question.strip(): raise ValueError('Question is required.')
        return self._retrieve(run_id,question=question,full=full)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='nightwatch_output')
    sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('inspect'); a.add_argument('source')
    a=sub.add_parser('analyse'); a.add_argument('--source',required=True); a.add_argument('--policy',required=True); a.add_argument('--start',required=True)
    a.add_argument('--device',choices=['0','cpu'],default='0'); a.add_argument('--fps',type=int,choices=[3,5,8],default=3); a.add_argument('--height',type=int,choices=[240,360,480],default=240)
    a.add_argument('--simulate',action='store_true'); a.add_argument('--known-time',action='store_true'); a.add_argument('--anchor',choices=['foot','center'],default='foot')
    sub.add_parser('runs')
    for action in ('report','ask'):
        a=sub.add_parser(action); a.add_argument('--run',required=True); a.add_argument('--full',action='store_true'); a.add_argument('--out')
        if action=='ask': a.add_argument('--question',default=SAMPLE)
    args=p.parse_args(); backend=Backend(args.root)
    try:
        if args.action=='inspect': result=backend.inspect(args.source)
        elif args.action=='analyse': result=backend.analyse(args.source,json.loads(Path(args.policy).read_text(encoding='utf-8')),args.start,device=args.device,fps=args.fps,height=args.height,simulate=args.simulate,time_kind='Known recording time' if args.known_time else 'Simulated demonstration time',anchor=args.anchor)
        elif args.action=='runs': result=backend.runs()
        elif args.action=='report': result=backend.report(args.run,full=args.full)
        else: result=backend.ask(args.run,args.question,full=args.full)
        if getattr(args,'out',None): Path(args.out).write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
        print(json.dumps(result,indent=2,allow_nan=False))
        if isinstance(result,dict) and result.get('status')=='withheld': raise SystemExit(2)
    except (ValueError,OSError,RuntimeError,sqlite3.Error,ImportError) as exc:
        p.exit(1,f'Backend error: {exc}\n')

if __name__=='__main__': main()
