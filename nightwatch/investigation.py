"""One-click, evidence-only investigation with a constrained local neural intent classifier.
The parser independently preserves all numeric, zone and time constraints. The model
cannot introduce new constraints or create facts. Unsupported questions abstain.
"""
import re
import json
from contextlib import closing
from . import grounded_llm as llm
from .query import registered_runs, zone_options

INTENTS = {
    'A': ('summary', 'summarize the recording or list visits'),
    'B': ('duration', 'find visits longer than a specified duration'),
    'C': ('loitering', 'find recorded loitering alerts'),
    'D': ('backtracking', 'find recorded backtracking alerts'),
    'E': ('entry', 'find recorded after-hours entry alerts'),
    'F': ('repeated', 'find visits with repeated changes of direction'),
    'G': ('longest', 'find the longest supported zone visit'),
}
EXAMPLES = [
    'Summarize the security activity in this recording',
    'List people who stayed for more than 10 seconds',
    'Who stayed the longest?',
    'Show loitering alerts',
    'Show backtracking alerts',
    'Show after-hours entry alerts',
    'Show people who changed direction repeatedly',
]


# Parse supported filters independently of the neural classifier.
def parse(question, zones):
    if not isinstance(question, str) or not question.strip() or len(question)>500:
        raise ValueError('Enter a question of 1–500 characters.')
    q=' '.join(question.casefold().strip().rstrip('?.').split())
    aliases={
        'what happened in this video':'Show visits',
        'what happened in this recording':'Show visits',
        'summarize this video':'Show visits',
        'give me a summary':'Show visits',
        'were there any loitering alerts':'Show loitering alerts',
        'were there any after-hours entries':'Show after-hours entry alerts',
        'were there any backtracking alerts':'Show backtracking alerts',
        'did anyone repeatedly change direction':'Show people who changed direction repeatedly',
    }
    if q in ('who stayed the longest','which track stayed the longest','what was the longest visit','show the longest visit'):
        return {'intent':'longest','filters':llm.parse_command('Show visits',zones)}
    # Only exact aliases and full-match grammar; no dropping unmatched clauses.
    try: f=llm.parse_command(aliases.get(q,question),zones)
    except ValueError as exc:
        raise ValueError('I cannot safely answer that question. Try one of the suggested questions or use a configured asset name, duration and supported time window (22:00–05:00).') from exc
    intent={'Loitering':'loitering','Backtracking':'backtracking','After-Hours Entry':'entry'}.get(f['event'])
    if intent is None:
        intent='repeated' if f['repeated_only'] else 'duration' if f['min_seconds']>0 else 'summary'
    return {'intent':intent,'filters':f}


def classify(question):
    """Use the domain-trained head on frozen local FLAN-T5 representations."""
    from .intent_classifier import classify as classify_intent
    return classify_intent(question)


def describe(report, intent):
    if report['status']=='withheld':return 'I cannot verify this recording’s evidence. The requested findings are withheld.'
    rows=report['results']; f=report['filters']; counts=report['counts']['events']
    scope=' in the requested zone' if f['zone'] else ' in the configured monitoring or restricted zones'
    if f['night_only']:scope+=' during 22:00–05:00'
    if not rows:
        subject=(f"{f['event']} alerts" if f['event'] else f"visits longer than {f['min_seconds']:g} seconds" if intent=='duration' else 'visits with repeated direction changes' if intent=='repeated' else 'visits')
        return f'No verified {subject} were found{scope}. This does not prove that no incident occurred.'
    longest=max(v['matched_dwell_sec'] for v in rows)
    if intent=='longest':
        ties=[v for v in rows if v['matched_dwell_sec']==longest]
        return f'The longest supported visit was {longest:g} seconds: '+ '; '.join(f"Track #{v['track_id']} in {v['zone_name']} ({v['matched_reversals']} qualifying reversals)" for v in ties)+'.'
    if f['event']:
        return f"I found {counts[f['event']]} verified {f['event']} alert(s) across {len(rows)} matching visits{scope}. The timestamps and supporting crops are shown below."
    intro=(f"I found {len(rows)} verified visit(s) longer than {f['min_seconds']:g} seconds{scope}." if intent=='duration' else f"I found {len(rows)} verified visit(s) with repeated direction changes{scope}." if intent=='repeated' else f"The recording contains {len(rows)} verified zone visits{scope}.")
    return intro+f" The longest matching visit lasted {longest:g} supported seconds. {sum(bool(v['repeated_direction']) for v in rows)} matching visits involved repeated direction changes. Matching alerts: {counts['Loitering']} loitering, {counts['Backtracking']} backtracking, {counts['After-Hours Entry']} after-hours entry."


# Interpret, verify and render within one selected archive; never execute model-generated SQL.
def ask_once(backend, run_id, question, *, use_model=True):
    with closing(backend._connection()) as conn:
        selected=[r for r in registered_runs(conn) if r['run_id']==run_id]
        if not selected or selected[0]['status']!='archive_ended' or json.loads(selected[0]['config'])['live']:
            raise ValueError('Select a completed archive run.')
        zones=zone_options(selected)
    def interpret(q):
        p=parse(q,zones);p.update(question=q,run_id=run_id,model=llm.MODEL if use_model else None,neural_intent=None,route='rules_only')
        if use_model:
            try:
                p['neural_intent']=classify(q)
                p['route']='model_intent_agrees' if p['neural_intent']==p['intent'] else 'rules_after_model_disagreement'
            except (ImportError,OSError,RuntimeError,ValueError,AttributeError) as exc:
                p['route']='rules_after_model_unavailable';p['model_error']=str(exc)
        return p
    def retrieve(p):
        report=backend.search_filters(run_id,p['filters'])
        report['answer']=describe(report,p['intent']);report['query_plan']=p
        if p['intent']=='longest' and report['results']:
            top=max(v['matched_dwell_sec'] for v in report['results'])
            report['answer_visit_ids']=[v['visit_id'] for v in report['results'] if v['matched_dwell_sec']==top]
        return report
    try:from langchain_core.runnables import RunnableLambda
    except ImportError:
        result=retrieve(interpret(question));result['orchestration']='direct_python_langchain_unavailable'
    else:
        result=(RunnableLambda(interpret,name='interpret_and_crosscheck') | RunnableLambda(retrieve,name='verified_retrieval_and_answer')).invoke(question)
        result['orchestration']='langchain'
    return result
