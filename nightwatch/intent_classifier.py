"""NIGHTWATCH intent classifier: frozen FLAN-T5 encoder and fitted ridge head.
No decoder generation, network access, parser labels at inference, or video data.
The small authored support corpus is not an independent evaluation dataset.
"""
from functools import lru_cache
import time

# Deliberately exclude the seven original benchmark sentences and the new
# holdout sentences below. Each category receives equal support.
SUPPORT = {
    'summary': (
        'Give an overview of security activity.', 'Describe the recorded zone visits.',
        'Provide a report of the surveillance footage.', 'What activity was observed overall?',
        'Show the recording overview.', 'Give me a recap of all recorded events.',
        'List every zone visit without filtering.', 'What are the main findings in this footage?',
        'Provide the overall security assessment from the observations.', 'Display all monitored visits and alerts.'),
    'duration': (
        'Find visits lasting longer than 15 seconds.', 'Which tracks remained inside for over half a minute?',
        'Find anyone who waited for at least a minute.', 'Show visits exceeding 25 seconds.',
        'Filter people by a minimum dwell time of 40 seconds.', 'Did anyone remain in the zone beyond two minutes?',
        'Retrieve visits with dwell greater than five seconds.', 'Which individuals lingered for over three minutes?',
        'Find people present for more than 45 seconds.', 'Return tracks with a stay exceeding 12 seconds.'),
    'longest': (
        'Which track had the maximum dwell time?', 'Find the visit with the greatest duration.',
        'Identify the longest recorded stay.', 'Rank visits and return the top one.',
        'Which person spent the most time in a zone?', 'What is the maximum supported visit duration?',
        'Show the track with the longest dwell.', 'Who had the greatest length of stay?',
        'Return the single longest visit.', 'Which observed visit lasted longer than all the others?'),
    'loitering': (
        'Were there any loitering incidents?', 'Find alerts for excessive lingering.',
        'Retrieve recorded loitering events.', 'Which tracks triggered the loitering rule?',
        'Display warnings for prolonged presence.', 'Report every loitering violation.',
        'Did the dwell rule raise any alerts?', 'List the flagged loitering incidents.',
        'Find dwell threshold alerts.', 'Show the recorded lingering alarms.'),
    'backtracking': (
        'Were any backtracking incidents flagged?', 'Retrieve the backtracking event records.',
        'Which tracks triggered the pacing rule?', 'Display alerts for path reversals.',
        'List all backtracking warnings.', 'Did the reversal rule generate alarms?',
        'Find recorded pacing violations.', 'Report backtracking policy breaches.',
        'Which visits caused a backtracking alert?', 'Give the flagged backtracking events.'),
    'entry': (
        'Were there any entries outside operating hours?', 'Retrieve nighttime entry violations.',
        'Find restricted crossings after closing time.', 'Which tracks triggered the entry rule at night?',
        'Report after-hours access incidents.', 'List alarms for entry during restricted hours.',
        'Did anyone cross the restricted boundary after closing?', 'Display after-hours crossing events.',
        'Find access alerts during the closed period.', 'Which visits generated a nighttime entry alert?'),
    'repeated': (
        'Which visits contained multiple direction reversals?', 'Find people pacing back and forth.',
        'Did any track repeatedly reverse its path?', 'List tracks with recurring turns in opposite directions.',
        'Who walked to and fro several times?', 'Find observations of repeated reversals.',
        'Which tracks changed their movement direction several times?', 'Retrieve visits with repeated pacing behaviour.',
        'Was there repeated back-and-forth movement?', 'Find people who reversed course multiple times.'),
}

HOLDOUT = (
    ('Give me a security overview of this clip.', 'summary'),
    ('Describe all monitored activity.', 'summary'),
    ('Show people who remained for over 20 seconds.', 'duration'),
    ('Find stays greater than 60 seconds.', 'duration'),
    ('Which visit took the most time?', 'longest'),
    ('What was the longest visit?', 'longest'),
    ('Were any loitering alarms raised?', 'loitering'),
    ('List alerts caused by extended dwell.', 'loitering'),
    ('Show all recorded backtracking incidents.', 'backtracking'),
    ('Were there alerts caused by pacing?', 'backtracking'),
    ('Show entry alarms during closed hours.', 'entry'),
    ('Were there any after-hours entries?', 'entry'),
    ('Did anyone repeatedly change direction?', 'repeated'),
    ('Which tracks went back and forth repeatedly?', 'repeated'),
)


# Use frozen encoder representations rather than generating factual answers.
def _encode(texts, tokenizer, model):
    import torch
    import torch.nn.functional as F
    pieces=[]
    for i in range(0,len(texts),16):
        batch=tokenizer(list(texts[i:i+16]),padding=True,return_tensors='pt',truncation=False)
        if batch['input_ids'].shape[1]>512:
            raise ValueError('Question is too long for the local encoder.')
        with torch.inference_mode():
            hidden=model.get_encoder()(**batch,return_dict=True).last_hidden_state.float()
            mask=batch['attention_mask'].unsqueeze(-1).to(hidden.dtype)
            pooled=(hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
            if not torch.isfinite(pooled).all():raise ValueError('Nonfinite encoder features.')
            pieces.append(F.normalize(pooled,p=2,dim=1))
    return torch.cat(pieces,dim=0)


# Fit a small supervised classification head to the authored support examples.
def _fit(features, targets, nclasses):
    import torch
    import torch.nn.functional as F
    # Center and normalize embeddings; use a small regularized dual ridge fit.
    # Only the authored examples supply labels; no parser labels at prediction.
    mean=features.mean(0,keepdim=True)
    x=F.normalize(features-mean,p=2,dim=1)
    y=F.one_hot(torch.as_tensor(targets),num_classes=nclasses).float()
    gram=x@x.T
    weights=x.T@torch.linalg.solve(gram+0.15*torch.eye(len(x)),y)
    return mean,weights


@lru_cache(maxsize=1)
def _head():
    from . import grounded_llm as llm
    labels=tuple(SUPPORT)
    texts=[s for label in labels for s in SUPPORT[label]]
    targets=[i for i,label in enumerate(labels) for _ in SUPPORT[label]]
    tok,model=llm.load_model()
    features=_encode(texts,tok,model)
    mean,weights=_fit(features,targets,len(labels))
    return labels,mean,weights


# Return a constrained intent prediction for independent parser cross-checking.
def classify(question):
    import torch
    import torch.nn.functional as F
    from . import grounded_llm as llm
    if not isinstance(question,str) or not question.strip() or len(question)>500:
        raise ValueError('Enter a question of 1–500 characters.')
    with llm._LOCK:
        labels,mean,weights=_head()
        tok,model=llm.load_model()
        vector=_encode([question.strip()],tok,model)
        scores=(F.normalize(vector-mean,p=2,dim=1)@weights)[0]
        if not torch.isfinite(scores).all():raise ValueError('Invalid classifier scores.')
        return labels[int(scores.argmax())]


def main():
    from .investigation import EXAMPLES
    expected=('summary','duration','longest','loitering','backtracking','entry','repeated')
    print('Frozen encoder + 70 authored examples; fitting head once on CPU.',flush=True)
    for name,questions in [('Original benchmark',tuple(zip(EXAMPLES,expected))),('Additional authored holdout',HOLDOUT)]:
        correct=0
        for q,target in questions:
            t=time.perf_counter();pred=classify(q);ok=pred==target;correct+=ok
            print(f"{'PASS' if ok else 'FAIL'} | {target} -> {pred} | {time.perf_counter()-t:.2f}s | {q}",flush=True)
        print(f'{name}: {correct}/{len(questions)} ({correct/len(questions):.1%})',flush=True)
    print('These are authored benchmark questions, not a real-world generalization estimate.')

if __name__=='__main__':main()
