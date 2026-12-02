"""Local, non-generative query interpretation. Full-match grammar; no arbitrary SQL."""
import re
import os
# No optional LangSmith network tracing in the local application.
os.environ["LANGCHAIN_TRACING_V2"]="false"
os.environ["LANGSMITH_TRACING"]="false"
from .query import validate, verified_search

HEAD=r'(?:show(?: me)?|list|find|display)\s+(?:all\s+)?'
PEOPLE=r'(?:individuals|people|persons|tracks)(?:\s+who)?'
NOTE=r'(?:,?\s+and\s+(?:note|show|indicate)\s+(?:if|whether)\s+they\s+changed direction repeatedly)?'
NIGHT=r'(?:\s+(?:between 10\s*:\s*00\s*pm and 5\s*:\s*00\s*am|between 10\s*pm and 5\s*am|between 22:00 and 05:00|after hours|at night))?'
DUR=r'(?P<amount>\d+(?:\.\d+)?)\s*(?P<unit>seconds?|minutes?|hours?)'

def interpret(question,zones):
    q=' '.join(question.casefold().strip().rstrip('.?').split())
    if not q or len(q)>500: raise ValueError('Question is empty or too long.')
    aliases={}
    for zid,name in zones:
        for text in (zid.replace('_',' '), name.casefold(), zid.removeprefix('asset:').replace('_',' ') if zid.startswith('asset:') else name.casefold()):
            aliases.setdefault(text,set()).add(zid)
    # Only configured, literal zone names may occur; never execute text as SQL.
    choices=sorted(aliases,key=len,reverse=True)
    location=r'(?:\s+(?:near|in|at)\s+(?:the\s+)?(?P<zone>'+('|'.join(re.escape(a) for a in choices) or r'(?!)')+r'))?'
    f=dict(zone=None,min_seconds=0,night_only=False,event=None,repeated_only=False)
    patterns=[('duration',HEAD+PEOPLE+r'\s+(?:stayed|remained|waited|loitered)'+location+r'\s+for (?:more than|over|longer than) '+DUR+r'(?P<night>'+NIGHT+r')'+NOTE),
              ('repeated',HEAD+PEOPLE+r'\s+(?:changed direction repeatedly|repeatedly changed direction|paced repeatedly)'+location+r'(?P<night>'+NIGHT+r')'),
              ('event',HEAD+r'(?P<event>loitering|backtracking|after[- ]hours entry)(?:\s+(?:alerts|events))?'+location+r'(?P<night>'+NIGHT+r')'),
              ('all',HEAD+r'(?:visits|observations|tracks|people)'+location+r'(?P<night>'+NIGHT+r')')]
    for typ,pattern in patterns:
        m=re.fullmatch(pattern,q)
        if not m: continue
        g=m.groupdict(); z=g.get('zone')
        if z:
            ids=aliases[z]
            if len(ids)!=1: raise ValueError('Ambiguous zone; use its exact configured name.')
            f['zone']=next(iter(ids))
        f['night_only']=bool(g.get('night','').strip())
        if typ=='duration': f['min_seconds']=float(g['amount'])*({'s':1,'m':60,'h':3600}[g['unit'][0]])
        if typ=='repeated': f['repeated_only']=True
        if typ=='event': f['event']={'loitering':'Loitering','backtracking':'Backtracking','after hours entry':'After-Hours Entry','after-hours entry':'After-Hours Entry'}[g['event']]
        validate(f,{z[0] for z in zones})
        return f
    raise ValueError('Unsupported question. Use a displayed example or manual filters. No query was executed.')

def interpretation_chain(zones):
    from langchain_core.runnables import RunnableLambda
    return RunnableLambda(lambda question: interpret(question,zones),name='nightwatch_local_intent') | RunnableLambda(lambda f: _validated(f,zones),name='validate_filters')

def _validated(f,zones):
    validate(f,{z[0] for z in zones}); return f

def investigation_chain(conn,run_id,zones):
    from langchain_core.runnables import RunnableLambda
    return RunnableLambda(lambda f: _validated(f,zones),name='validate_reviewed_filters') | RunnableLambda(lambda f: verified_search(conn,f,run_id),name='verify_and_replay')
