import pytest
from nightwatch.polygon_policy import polygon_policy

B=[[.1,.4],[.35,.2],[.55,.5],[.3,.8]]
R=[[.65,.2],[.9,.2],[.9,.4],[.65,.4]]
def test_polygons_preserve_nonrectangular_vertices():
    p=polygon_policy('CAM_02',dict(buffer=B,restricted=R))
    assert p['zones'][0]['polygon']==B
    assert p['zones'][1]['polygon']==R

def test_adjacent_polygons_allowed():
    p=polygon_policy('C',dict(buffer=[[0,0],[.5,0],[.5,1],[0,1]],restricted=[[.5,0],[1,0],[1,1],[.5,1]]))
    assert len(p['zones'])==2

@pytest.mark.parametrize('bad',[None,[[0,0],[1,1]],[[.1,.1],[.4,.4],[.1,.4],[.4,.1]],[[0,0],[.1,.1],[.2,.2]],[[0,0],[.5,0],[.5,0],[.1,.3]],[[0,0],[1.1,0],[.4,.3]],[[0,0],[float('nan'),0],[.4,.3]]])
def test_invalid_polygon(bad):
    with pytest.raises(ValueError):polygon_policy('C',dict(buffer=bad,restricted=R))

def test_overlap_rejected():
    with pytest.raises(ValueError,match='overlap'):polygon_policy('C',dict(buffer=B,restricted=B))
