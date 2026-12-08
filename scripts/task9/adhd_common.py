"""Paired mixed and within-site ranking on the SAME 277 participants and held-out scores."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent;K=D.parent/'task7-k'
src=(K/'heads.py').read_text()
src=src.replace("pairs=[(r,s) for r,s in zip(rows,source) if mode!='S1' or len(r['atlases'])==2]","""site_map=h.read(T/'sites.private.json')
    pairs=[(dict(r,atlases=['Power264']),s) for r,s in zip(rows,source) if site_map[r['key']] in ('PKU','KKI')]
    assert len(pairs)==277""").replace("for t in (('ucla','asd') if mode=='S1' else ('ucla','adhd','asd')):","for t in ['adhd']:").replace("    h.write(D/(mode+'-'+task+'.json'),rec)","""    rec['within']=float(np.mean([auc(y[fold==k],outer[fold==k],site[fold==k]) for k in range(5)]))
    h.write(D/(mode+'-'+task+'.json'),rec)""")
sys.argv=[__file__,'P1']
exec(compile(src,str(K/'heads.py'),'exec'))
