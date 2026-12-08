from decide import choose,contrast

def row(score,overall=30.0):
    return dict(mean=score,final=score,overall=overall,cells={str(i):overall for i in range(26)},flags={},last_only=False)

def test():
    v={a:row(r) for a,r in [('V0',20),('V1',21),('V2',22),('V3',21.9),('V4',22.9)]}
    assert choose(v)['winner']=='V2'
    v['V4']=row(23)
    assert choose(v)['winner']=='V4'
    v['V4']['flags']={'drop_gt5':8}
    assert choose(v)['winner']=='V2'
    v['V1']=row(20);assert choose(v)['winner'] is None
    v['V1']=row(19.5,31);v['V2']=row(19.,32)
    assert contrast(v['V2'],v['V1'])['passed']
    v['V2']['mean']-=.0001;assert not contrast(v['V2'],v['V1'])['passed']
    v['V0']['last_only']=True;v['V0']['final']=23;v['V1']['final']=25
    assert choose(v)['v1_gate']['delta_pp']==2
    v['V1']['flags']={'drop_gt5':7}
    for arm in ('V2','V3','V4'):v[arm]['flags']={'drop_gt5':8}
    assert choose(v)['winner'] is None
if __name__=='__main__':test()

def test_amend1():
    vals={a:row(s) for a,s in [('V0',20),('V1',18),('V2',22),('V3',22.1),('V4',22.9)]}
    vals['V1']['flags']={'drop_gt5':10}
    d=choose(vals,amend1=True)
    assert d['normal_gate']['passed'] and set(d['normal_gate']['comparisons'])=={'V2','V3','V4'}
    assert set(d['arms']['V4']['comparisons'])=={'V2','V3'} and d['winner']=='V3'
    for z in vals.values():z['flags']={'drop_gt5':1}
    assert choose(vals,amend1=True)['winner'] is None
if __name__=='__main__':test_amend1()
