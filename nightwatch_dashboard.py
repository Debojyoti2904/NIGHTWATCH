"""NIGHTWATCH: local archive analysis and evidence-backed investigation."""
import base64, hashlib, json, time
from datetime import datetime, time as clock_time
from pathlib import Path
import cv2
import numpy as np
import streamlit as st
from streamlit.components.v1 import declare_component
from nightwatch.backend import Backend
from nightwatch.jobs import inspect_video, reference_frame
from nightwatch.prepared_video import save_raw, list_videos, digest
from nightwatch.polygon_policy import polygon_policy
from nightwatch.grounded_llm import MODEL
from nightwatch.query import SAMPLE
from nightwatch.presentation import recording_clock
from nightwatch.analytics import segments,diagnostic_zip,processing_metrics

st.set_page_config(page_title='NIGHTWATCH',page_icon='🛡️',layout='wide')
st.markdown('''<style>.block-container{max-width:none;padding:1.5rem 2.5rem 3rem}[data-testid="stMetric"]{border:1px solid rgba(128,145,160,.25);border-radius:12px;padding:14px}[data-testid="stTabs"] button{font-weight:600;padding:12px 18px}</style>''',unsafe_allow_html=True)
canvas=declare_component('nightwatch_polygon_canvas',path=str(Path(__file__).resolve().parent/'nightwatch'/'zone_canvas'))
b=Backend(); S=st.session_state
EVENTS=('Loitering','Backtracking','After-Hours Entry')
# Invalidate the previous answer whenever the selected evidence scope changes.
def clear_query():
    for k in ('plan','answer','scope'): S.pop(k,None)
def set_report(r):
    S['report']=r;S['verified_at']=datetime.now().astimezone().isoformat(timespec='seconds');clear_query()
def progress_callback(bar, status, bands):
    started=time.monotonic()
    def update(p):
        stage=p['stage'];done=p['done'];total=p['total'];lo,hi=bands.get(stage,(0,0))
        fraction=min(1,max(0,done/total)) if total else 0
        label=f"{stage.title()} · elapsed {time.monotonic()-started:.0f}s"
        if stage=='tracking':label+=f' · {int(done)}/{int(total)} frames ({100*fraction:.0f}%) · '+p['detail']
        elif stage in ('preprocessing','playback encoding'):label+=f' · {done:.1f}/{total:.1f} video seconds'
        if p['idle']>=10:label+=f" · no new subprocess output for {p['idle']:.0f}s"
        bar.progress(lo+(hi-lo)*fraction,text=label)
        status.caption(label)
    return update

# Stage 01: save an independent normalized clip; no detector inference.
def preparation():
    st.subheader('Prepare surveillance footage')
    st.caption('Save an independent legacy-camera clip before running detection. No YOLO inference in this step.')
    clicked=st.button('Prepare video',type='primary',key='prepare_video',use_container_width=True)
    status=st.empty();bar=st.empty()
    u=st.file_uploader('Upload original recording',type=['mp4','avi','mov','mkv'],key='raw_upload')
    try:
        if u is not None:
            data=u.getvalue();token=hashlib.sha256(data).hexdigest()
            if S.get('raw_token')!=token:
                S['raw_path']=str(save_raw(data,u.name));S['raw_token']=token
            src=Path(S['raw_path'])
        else:
            raw=list_videos('data/raw')
            if not raw:
                status.info('Upload a recording or use an existing degraded clip in 02 Analyse.');return
            src=st.selectbox('Or choose an existing raw video',raw,format_func=lambda p:p.name)
        frame,fps,n=inspect_video(src);duration=n/fps
        st.caption(f'{src.name} · {frame.shape[1]} × {frame.shape[0]} · {fps:.2f} FPS · {duration:.1f}s')
        fs=[x for x in (3,5,8) if x<=fps+.01];hs=[x for x in (240,360,480) if x<=frame.shape[0]]
        if not fs or not hs:status.error('Source must be at least 240p and 3 FPS.');return
        a,c=st.columns(2)
        with a:target=st.selectbox('Output FPS',fs)
        with c:height=st.selectbox('Output height',hs)
        sim=st.checkbox('Simulate monochrome IR noise and centre glare',value=True)
        begin,end=0.0,duration
        if st.checkbox('Trim source before preparation'):
            a,c=st.columns(2)
            with a:begin=st.number_input('Start (seconds)',min_value=0.,max_value=duration,value=0.,key='prep_begin_'+str(src))
            with c:end=st.number_input('End (seconds)',min_value=0.,max_value=duration,value=duration,key='prep_end_'+str(src))
        st.caption(f'Output interval: {begin:.1f}–{end:.1f}s · H.264 CRF 35')
        if clicked:
            update=progress_callback(bar,status,{'preprocessing':(0,.99),'preparation complete':(1,1)})
            saved=b.prepare(src,fps=target,height=height,simulate=sim,start_sec=begin,end_sec=end,progress=update)
            S['last_prepared']=str(saved);S['selected_degraded']=str(saved)
            status.success('Saved to data/degraded. Open 02 Analyse to draw zones.')
        if S.get('last_prepared') and Path(S['last_prepared']).is_file():
            p=Path(S['last_prepared']);st.caption('Last prepared clip: '+p.name);st.video(str(p))
    except Exception as e:status.error('Preparation failed: '+str(e))

# Stage 02: select a prepared input, establish policy and run archive analysis.
def setup():
    st.subheader('Analyse prepared footage')
    files=[str(p) for p in list_videos() if not p.name.endswith('.tmp.mp4')]
    if not files:
        st.info('Prepare a video in 01 Prepare first.');return
    if S.get('selected_degraded') not in files:S['selected_degraded']=files[0]
    src=Path(st.selectbox('Select a saved video from data/degraded',files,format_func=lambda p:Path(p).name,key='selected_degraded'))
    try:
        frame,fps,n=inspect_video(src);token=digest(src)
    except Exception as e:st.error(str(e));return
    if S.get('active_prepared')!=token:
        S['active_prepared']=token;S.pop('report',None);clear_query()
    st.caption(f'{src.name} · {frame.shape[1]} × {frame.shape[0]} · {fps:.2f} FPS · {n} frames · {n/fps:.1f}s')
    if not any(abs(fps-v)<=.01 for v in (3,5,8)) or frame.shape[0] not in (240,360,480):
        st.error('Use 01 Prepare to convert this clip to 240/360/480p and 3/5/8 FPS first.');return
    manifest=None
    try:
        m=json.loads(src.with_suffix('.json').read_text(encoding='utf-8'))
        if m['prepared_sha256']==token:manifest=m
    except (OSError,ValueError,KeyError):pass
    if manifest:st.caption(f"Source interval: {manifest['settings']['source_start_sec']:.1f}–{manifest['settings']['source_end_sec']:.1f}s. Set the time of the prepared clip's first frame below.")
    policy=None;problem=None;start=None
    a,c=st.columns([2,1],gap='large')
    with c:
        st.subheader('Security policy')
        camera=st.text_input('Camera ID','CAM_DEMO_01');asset=st.selectbox('Sensitive asset',['server_room','power_infrastructure','chemical_storage'],format_func=lambda x:x.replace('_',' ').title())
        saved=st.file_uploader('Reuse policy (optional; same camera framing)',type=['json'],key='policy_upload')
        simulated=st.checkbox('Simulated sensitive asset',True)
        dwell=st.number_input('Loitering threshold (seconds)',min_value=1.,max_value=86400.,value=20.,step=5.)
        st.markdown('**Recording clock**')
        kind=st.radio('Timestamp source',['Simulated demonstration time','Known recording time'],key='recording_kind')
        day=st.date_input('Date of prepared clip first frame',value=datetime.now().date(),key='recording_date_'+kind)
        clock=st.time_input('First frame time',value=clock_time(23,0) if kind.startswith('Simulated') else clock_time(12,0),step=60,key='recording_clock_'+kind)
        with st.expander('Time zone (default: India, UTC+05:30)'):
            offset=st.text_input('UTC offset', '+05:30',key='recording_offset')
        try:
            dt,last,restricted_at_start=recording_clock(day,clock,offset,fps,n)
            start=dt.isoformat()
            st.caption(f'First frame: {dt:%d %b %Y, %H:%M:%S} · Last frame: {last:%d %b %Y, %H:%M:%S} ({offset})')
            st.caption('Starts within restricted hours.' if restricted_at_start else 'Starts outside restricted hours.')
        except ValueError as e:
            problem=str(e)
        st.caption('Restricted hours: 22:00–05:00 (fixed). Only an observed restricted-zone crossing during these hours can trigger an entry alert. The clock advances with video time, not processing time.')
        if kind.startswith('Simulated'):
            st.caption('Demonstration clock only; not an actual capture timestamp.')
        else:
            st.caption('Enter the known time of the prepared clip’s first frame, including any trim offset. Operator supplied, not authenticated.')
        with st.expander('Advanced settings'):
            device=st.selectbox('Compute',['0','cpu'],format_func=lambda x:'NVIDIA GPU' if x=='0' else 'CPU');anchor=st.selectbox('Zone anchor',['foot','center'])
    with a:
        st.subheader('Draw polygons on the prepared video')
        idx=st.slider('Reference frame (drawing only)',0,n-1,0,key='frame_'+token) if n>1 else 0
        st.caption(f'{idx/fps:.2f}s · This slider changes only the drawing reference, not the analysed duration.')
        try:
            if idx:frame=reference_frame(src,idx)
            if saved:
                policy=json.loads(saved.getvalue())
                if policy.get('camera_id')!=camera:raise ValueError('Set Camera ID to '+str(policy.get('camera_id')))
            else:
                key='polygon_v1_'+token
                h,w=frame.shape[:2];scale=min(1100/w,650/h,2)
                small=cv2.resize(frame,(max(1,round(w*scale)),max(1,round(h*scale))))
                ok,enc=cv2.imencode('.jpg',small)
                if not ok:raise ValueError('Cannot encode reference frame')
                polygons=canvas(image='data:image/jpeg;base64,'+base64.b64encode(enc.tobytes()).decode(),initial=S.get(key+'_saved'),default=None,key=key)
                if polygons is not None:S[key+'_saved']=polygons
                st.caption('Click vertices, then Finish polygon. Repeat for restricted area.')
                policy=polygon_policy(camera,S.get(key+'_saved'),simulated,asset)
            import tempfile
            from nightwatch.security_policy import load_policy
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/'policy.json';p.write_text(json.dumps(policy),encoding='utf-8');zones=load_policy(p,camera)
            if not {'buffer','restricted'}.issubset({z.zone_type for z in zones}):raise ValueError('Configure both zones.')
            if saved:
                overlay=frame.copy()
                for z in policy['zones']:
                    pts=np.asarray([[int(x*frame.shape[1]),int(y*frame.shape[0])] for x,y in z['polygon']],dtype=np.int32);cv2.polylines(overlay,[pts],True,(0,50,255) if z['zone_type']=='restricted' else (0,220,255),2)
                st.image(cv2.cvtColor(overlay,cv2.COLOR_BGR2RGB),caption='Saved camera policy')
            if start is None:raise ValueError(problem or 'Enter a valid recording clock.')
        except Exception as e:policy=None;problem=str(e)
    if policy is not None:st.download_button('Save camera policy',json.dumps(policy,indent=2),'camera_policy.json','application/json')
    st.divider()
    st.subheader('Run analysis')
    st.caption(f'{n} frames · {n/fps:.1f}s of saved footage · loitering threshold {dwell:g}s. No input conversion.')
    clicked=st.button('Analyse recording',type='primary',use_container_width=True,key='analyse_prepared_bottom')
    action_status=st.empty();progress_bar=st.empty()
    if problem or policy is None:action_status.warning('Cannot analyse yet: '+(problem or 'Finish both polygons.'))
    else:action_status.success('Ready. Both polygons and the recording clock are valid.')
    if clicked and policy is not None and not problem and start is not None:
        S.pop('report',None);clear_query()
        try:
            update=progress_callback(progress_bar,action_status,{'copying input':(0,.02),'tracking':(.02,.85),'playback encoding':(.85,.95),'verifying evidence':(.95,.99),'complete':(1,1)})
            r=b.analyse_prepared(src,policy,start,device=device,time_kind=kind,anchor=anchor,dwell=dwell,progress=update)
            r['recording_time_kind']=kind;r['simulated_policy']=bool(policy.get('simulation'));r['simulated_image']=manifest['settings']['simulate'] if manifest else 'Unknown / previously prepared'
            set_report(r)
            if r['status']=='withheld':action_status.error('Evidence verification failed. Open 03 Results.')
            else:action_status.success('Analysis finished. Open 03 Results.')
        except Exception as e:action_status.error('Analysis failed: '+str(e))
def crop(ref):
    try:
        data=Path(ref['crop_path']).read_bytes()
        if hashlib.sha256(data).hexdigest()!=ref['sha256']:raise ValueError('Crop changed')
        st.image(data,width=140);st.caption(f"{ref['camera_id']} · {ref['timestamp']} · bbox {ref['bbox_xyxy']}")
    except (OSError,ValueError,KeyError):st.warning('Crop missing or changed. Reverify before relying on this result.')
def metrics(r):
    if r['status']=='withheld':st.error('Findings withheld: verification failed.');st.json(r['withheld']);return False
    cols=st.columns(4);counts=r['counts'];cols[0].metric('Verified visits',counts['matching_visits'])
    for c,event in zip(cols[1:],EVENTS):c.metric(event,counts['events'][event])
    return True
def visits(r):
    rows=r['results']
    if not rows:st.info('No verified matching visits. This does not establish that the scene was safe.');return
    st.dataframe([{'Track':v['track_id'],'Zone':v['zone_name'],'Dwell (s)':v['matched_dwell_sec'],'Uncertain (s, whole visit)':v['uncertain_sec'],'Reversals':v['matched_reversals'],'Start':v['start_time'],'End':v['end_time']} for v in rows],hide_index=True,use_container_width=True)
    for v in rows:
        with st.expander(f"Track #{v['track_id']} · {v['zone_name']} · {v['matched_dwell_sec']:.1f}s"):
            refs=v['evidence'];picks=refs if len(refs)<=3 else [refs[0],refs[len(refs)//2],refs[-1]]
            for col,ref in zip(st.columns(max(1,len(picks))),picks):
                with col:crop(ref)
            for e in v['alerts']:st.write(f"{e['timestamp']} · {e['event']}")
def analytics_panel(r):
    a=r.get('analytics')
    if not a:
        st.info('Reverify evidence to load analytics for this previously completed run.');return
    cols=st.columns(4)
    cols[0].metric('Track histories',a['track_histories'])
    cols[1].metric('Peak confirmed in frame',a['peak_confirmed'])
    cols[2].metric('Longest supported visit',f"{a['max_dwell_sec']:.1f}s")
    cols[3].metric('Maximum reversals in a visit',a['max_reversals'])
    st.caption('Track histories are not unique physical people. Counts represent corroborated detections, not ground truth.')
    if not any(r['counts']['events'].values()):
        st.markdown('**Why no verified alerts?**')
        st.write(f"Longest supported visit: {a['max_dwell_sec']:.1f}s; loitering policy: {a['dwell_threshold_sec']:g}s. Maximum recorded reversals per visit: {a['max_reversals']}; required: {a['turn_count']} within 60 seconds.")
        st.caption('After-hours entry requires an observed crossing into the restricted zone during 22:00–05:00. A zero alert count does not establish that the scene was safe.')
    import pandas as pd
    st.subheader('Movement and zone activity')
    left,right=st.columns(2,gap='large')
    with left:
        st.markdown('**Observed zone occupancy**')
        if a['occupancy']:
            data=[{'Video second':q['source_sec'],**{z['name']:q['zones'][z['zone_id']] for z in a['zones']}} for q in a['occupancy']]
            st.line_chart(pd.DataFrame(data).set_index('Video second'))
            st.caption(f"Mean confirmed detections per {a['occupancy_bucket_sec']}-second interval, including frames with zero confirmed detections. Geometric anchor membership, not confirmed visit counts.")
        st.markdown('**Longest supported visit by track**')
        if a['tracks']:
            st.bar_chart(pd.DataFrame([{'Track':f"#{q['track_id']}",'Seconds':q['max_visit_sec']} for q in a['tracks']]).set_index('Track'))
        else:st.info('No confirmed track histories.')
    with right:
        st.markdown('**Track trajectory**')
        if a['tracks']:
            q=st.selectbox('Select track',a['tracks'],format_func=lambda x:f"Track #{x['track_id']} · {x['observations']} observations",key='trajectory_'+r['run_id'])
            w,h=a['frame_size'];scale=min(1000/w,600/h,3);W,H=max(1,round(w*scale)),max(1,round(h*scale))
            im=np.full((H,W,3),38,np.uint8);background='Normalized image plane (source unavailable)'
            try:
                src=r.get('prepared_input')
                if src and Path(src).is_file():
                    # Verify against the manifest before using contextual pixels.
                    expected=r.get('preparation',{}).get('prepared_sha256')
                    if expected and digest(Path(src))==expected:
                        frame,_,_=inspect_video(Path(src));im=cv2.resize(frame,(W,H));background='Prepared recording, first frame'
            except (OSError,ValueError,cv2.error):pass
            def xy(x,y):return (min(W-1,max(0,round(x*(W-1)))),min(H-1,max(0,round(y*(H-1)))))
            for z in a['zones']:
                poly=np.array([xy(x,y) for x,y in z['polygon']],np.int32)
                cv2.polylines(im,[poly],True,(60,60,255) if z['zone_type']=='restricted' else (30,220,255),2)
            for group in segments(q['points']):
                pts=[xy(p['x'],p['y']) for p in group]
                if len(pts)>1:cv2.polylines(im,[np.array(pts,np.int32)],False,(255,190,70),2,cv2.LINE_AA)
                else:cv2.circle(im,pts[0],3,(255,190,70),-1)
            first,last=q['points'][0],q['points'][-1]
            cv2.circle(im,xy(first['x'],first['y']),5,(50,230,90),-1);cv2.circle(im,xy(last['x'],last['y']),5,(230,120,230),-1)
            st.image(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),caption=background+' · Green start, purple end, blue observed path')
            st.caption(f"{a['anchor'].title()} anchor · {q['first_sec']:.1f}–{q['last_sec']:.1f}s · {q['missing_between']} missing frames within track span. Lines stop at every missing frame; no interpolation.")
    st.dataframe([{'Zone':z['name'],'Verified visits':z['visits'],'Peak observed occupancy':z['peak_observed'],'Longest supported dwell (s)':z['max_dwell_sec']} for z in a['zones']],hide_index=True,use_container_width=True)


def artifact_panel(r):
    st.markdown('**Processing diagnostics and exports**')
    timing=r.get('timing')
    if timing:
        st.caption(f"Backend elapsed: {timing['backend_elapsed_sec']:.1f}s · Before verification: {timing['before_verification_sec']:.1f}s · Verification: {timing['verification_sec']:.1f}s")
    else:st.caption('Total backend elapsed time was not recorded for this older run.')
    try:
        m=processing_metrics(r,b.root)
        if m:
            cs=st.columns(4);cs[0].metric('Frames',m['frames']);cs[1].metric('Frame-loop FPS',f"{m['loop_fps']:.2f}");cs[2].metric('Median latency',f"{m['median_ms']:.1f} ms");cs[3].metric('P95 latency',f"{m['p95_ms']:.1f} ms")
            st.caption(f"Logged frame-loop time: {m['loop_seconds']:.2f}s. Excludes separate preparation, playback encoding and final verification; diagnostic CSV is not the evidence ledger.")
    except (OSError,ValueError,KeyError,TypeError) as e:st.info('Timing diagnostics unavailable: '+str(e))
    try:
        st.download_button('Download diagnostic files (.zip)',diagnostic_zip(r,b.root),f"nightwatch_{r['run_id']}_diagnostics.zip",'application/zip')
    except (OSError,ValueError,KeyError,TypeError) as e:st.info('Diagnostic download unavailable: '+str(e))
    st.download_button('Export verified report',json.dumps(r,indent=2),'verified_report.json','application/json')

# Stage 03: present verified reports and diagnostics for the selected run.
def results():
    # Recover a completed CLI/backend job after a browser restart, without running YOLO again.
    with st.expander('Open a previously completed analysis', expanded=not bool(S.get('report'))):
        jobs=[]
        for p in sorted((b.root/'backend_jobs').glob('*/report.json'), key=lambda x:x.stat().st_mtime, reverse=True):
            try:
                saved=json.loads(p.read_text(encoding='utf-8'))
                if saved.get('run_id') and saved.get('status')!='withheld':
                    jobs.append((p, saved))
            except (OSError, ValueError):
                continue
        if jobs:
            choice=st.selectbox('Completed recording',range(len(jobs)),format_func=lambda i: f"{jobs[i][1].get('camera_id','Camera')} · {jobs[i][1].get('recording_start','')} · {jobs[i][1]['run_id']}",key='completed_job')
            if st.button('Open and verify recording',key='open_completed_job'):
                try:
                    saved=jobs[choice][1]; fresh=b.report(saved['run_id'])
                    for k in ('artifacts','recording_time_kind','simulated_policy','simulated_image','prepared_input','dwell_threshold_sec','preparation','timing'):
                        if k in saved:fresh[k]=saved[k]
                    set_report(fresh)
                except Exception as e:st.error('Cannot verify recording: '+str(e))
        else:st.caption('No completed backend jobs available yet.')
    r=S.get('report')
    if not r:st.info('Analyse a prepared recording in 02 Analyse first.');return
    st.caption(f"{r['camera_id']} · {r['recording_start']} · Run {r['run_id']} · Verified snapshot {S.get('verified_at','')}")
    if st.button('Reverify evidence'):
        try:
            fresh=b.report(r['run_id'])
            for k in ('artifacts','recording_time_kind','simulated_policy','simulated_image','prepared_input','dwell_threshold_sec','preparation','timing'):
                if k in r:fresh[k]=r[k]
            set_report(fresh);r=fresh
        except Exception as e:S.pop('report',None);clear_query();st.error(str(e));return
    st.caption('Time provenance: '+r.get('recording_time_kind','Operator-supplied')+' · Simulated policy: '+str(r.get('simulated_policy','Unknown'))+' · IR simulation: '+str(r.get('simulated_image','Unknown')))
    st.caption(f"Restricted hours: 22:00–05:00 · Loitering threshold: {r.get('dwell_threshold_sec','See run configuration')} seconds")
    if not metrics(r):return
    a,c=st.columns([2,1],gap='large')
    with a:
        st.subheader('Annotated recording');preview=r.get('artifacts',{}).get('preview')
        st.markdown('**Track legend:** :green[Green OUTSIDE] — outside monitored zones · :blue[Blue BUFFER] — confirmed buffer presence · :orange[Orange RESTRICTED] — confirmed restricted presence · :red[Red] — named policy alert · Yellow `?` — candidate or zone confirmation pending')
        st.caption('New analyses show named events, supported dwell and reversal counts. Existing recordings retain their original #ID / #ID! labels. Restricted presence alone is not an alert; After-Hours Entry requires a confirmed crossing during 22:00–05:00. Polygon outlines: yellow buffer, red restricted. Alerts persist for the current visit and do not prove intent.')
        if preview and Path(preview).is_file():st.video(preview)
        else:st.info('Browser playback unavailable; check processing artifacts.')
    with c:
        st.subheader('Alert timeline');alerts=sorted([(v,e) for v in r['results'] for e in v['alerts']],key=lambda t:t[1]['timestamp'])
        if not alerts:st.info('No verified security alerts under this policy.')
        for v,e in alerts:
            with st.expander(f"{e['event']} · #{v['track_id']} · {e['timestamp'][11:19]}"):
                st.caption(f"{v['camera_id']} · {v['zone_id']} · {e['timestamp']}");crop(min(v['evidence'],key=lambda ref:abs(ref['source_sec']-e['offset_sec'])))
    analytics_panel(r)
    with st.expander('Visit details',expanded=False):visits(r)
    with st.expander('Processing details and downloads',expanded=True):artifact_panel(r)
# Stage 04: interpret questions and retrieve supporting evidence for that run.
def investigate():
    from nightwatch.investigation import ask_once, EXAMPLES
    r=S.get('report')
    if not r or r['status']=='withheld':
        st.info('Complete or open an evidence-verified recording in Results first.')
        return
    st.subheader('Ask about this recording')
    st.caption(f"Camera {r['camera_id']} · Recording {r['run_id']} · Local, evidence-backed investigation")
    example=st.selectbox('Suggested question',EXAMPLES+[SAMPLE],key='ask_example_v2')
    with st.form('one_click_investigation'):
        q=st.text_area('Your question',example,key='ask_v2_'+str(example),max_chars=500)
        clicked=st.form_submit_button('Ask NIGHTWATCH',type='primary',use_container_width=True)
    scope=(r['run_id'],q)
    if S.get('scope')!=scope:
        clear_query();S['scope']=scope
    if clicked:
        S.pop('answer',None)
        try:
            with st.spinner('Interpreting question and verifying the recording evidence…'):
                S['answer']=ask_once(b,r['run_id'],q)
        except Exception as exc:
            st.error(str(exc))
    ans=S.get('answer')
    if ans:
        st.subheader('Answer')
        st.write(ans['answer'])
        p=ans['query_plan']
        if p['route']=='model_intent_agrees':
            st.caption('Local FLAN-T5 intent classification agreed with the independent query parser.')
        else:
            st.caption('Deterministic query fallback — neural interpretation did not succeed. Facts are still independently verified.')
        if ans['orchestration']!='langchain':
            st.caption('LangChain unavailable; direct Python retrieval used.')
        if ans['status']=='withheld':
            st.error('Evidence verification failed. No matching claims are being returned.')
        else:
            rows=ans['results']
            if 'answer_visit_ids' in ans:
                rows=[v for v in rows if v['visit_id'] in ans['answer_visit_ids']]
            if rows:
                st.markdown('**Supporting observations**')
                for v in rows[:5]:
                    st.write(f"Track #{v['track_id']} · {v['zone_name']} · {v['matched_dwell_sec']:g}s supported dwell · {v['matched_reversals']} reversals")
                    refs=v['evidence']
                    picks=refs if len(refs)<=2 else [refs[0],refs[-1]]
                    for col,ref in zip(st.columns(max(1,len(picks))),picks):
                        with col:crop(ref)
                    for event in v['alerts']:
                        st.caption(f"{event['event']} · {event['timestamp']}")
                if len(rows)>5:st.caption('First five matching visits shown. Complete records are below.')
            with st.expander('All matching visit records'):
                visits(dict(ans,results=rows))
        with st.expander('Query and verification details'):
            st.json(p)
            if ans['status']=='withheld':st.json(ans['withheld'])
        st.download_button('Export answer and evidence references',json.dumps(ans,indent=2),'investigation.json','application/json')
st.title('NIGHTWATCH')
st.caption('Prepare once · Analyse saved footage · Verified evidence')
t=st.tabs(['01 Prepare','02 Analyse','03 Results','04 Ask NIGHTWATCH'])
with t[0]:preparation()
with t[1]:setup()
with t[2]:results()
with t[3]:investigate()
