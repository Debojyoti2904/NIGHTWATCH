from datetime import date,time
from types import SimpleNamespace as NS
import ast
from pathlib import Path
import pytest
from nightwatch.presentation import recording_clock,track_display,ALERT_BGR,CONFIRMED_BGR

@pytest.mark.parametrize('hour,minute,expected',[(22,0,True),(4,59,True),(5,0,False),(21,59,False),(12,0,False)])
def test_clock_boundaries(hour,minute,expected):
    start,end,restricted=recording_clock(date(2026,12,1),time(hour,minute),'+05:30',3,4)
    assert restricted is expected
    assert (end-start).total_seconds()==1
    assert start.isoformat().endswith('+05:30')

def test_midnight_rollover():
    start,end,restricted=recording_clock(date(2026,12,1),time(23,59,59),'+05:30',3,7)
    assert end.isoformat()=='2026-12-02T00:00:01+05:30' and restricted

@pytest.mark.parametrize('offset',['bad','+15:00','+05:99','+14:01'])
def test_invalid_offset(offset):
    with pytest.raises(ValueError):recording_clock(date(2026,12,1),time(23),offset,3,3)

def test_display_prioritizes_active_alert():
    ordinary=NS(track=1,last_inside=True,flags=set(),dwell=100)
    flagged=NS(track=1,last_inside=True,flags={'After-Hours Entry'},dwell=1)
    assert track_display([ordinary,flagged],1)==(flagged,ALERT_BGR,'#1!')
    flagged.last_inside=False
    assert track_display([ordinary,flagged],1)==(ordinary,CONFIRMED_BGR,'#1')
    assert track_display([],2)==(None,CONFIRMED_BGR,'#2')

def test_analysis_button_after_editor_and_before_execution():
    tree=ast.parse((Path(__file__).parents[1]/'nightwatch_dashboard.py').read_text(encoding='utf-8'))
    setup=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='setup')
    calls=[x for x in ast.walk(setup) if isinstance(x,ast.Call)]
    button=next(x for x in calls if isinstance(x.func,ast.Attribute) and x.func.attr=='button' and x.args and isinstance(x.args[0],ast.Constant) and x.args[0].value=='Analyse recording')
    editor=next(x for x in calls if isinstance(x.func,ast.Name) and x.func.id=='canvas')
    analyse=next(x for x in calls if isinstance(x.func,ast.Attribute) and x.func.attr=='analyse_prepared')
    assert editor.lineno<button.lineno<analyse.lineno
    assert not any(k.arg=='disabled' for k in button.keywords)
