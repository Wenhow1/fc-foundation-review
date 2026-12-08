"""Measure and train J4/K1 inside the common allocator."""
import os,sys
from pathlib import Path
import torch
D=Path(__file__).resolve().parent;K=D.parent/'task7-k'
job,mode=sys.argv[1:3]
tag, _, seed = job.partition('-s')
seed = seed or '11'
assert tag in ('D0','J4','K1') and seed in ('11','12')
limit=os.environ.get('THROUGH','20')
if tag in ('K1','D0'):
    import runpy
    sys.argv=['proto.py',mode,'--stable','--cohort','design-clean','--arm','full','--seed',seed,'--batch','16','--decoder','tanh','--through',limit]
    runpy.run_path(str(K/'proto.py' if tag=='K1' else D.parent/'task7-j/depth.py'),run_name='__main__')
else:
    os.environ['J4_SEED']=seed
    src=(K/'cross_train.py').read_text()
    def replace(a,b):
        global src
        assert src.count(a)==1
        src=src.replace(a,b)
    replace("set_per_process_memory_fraction(.85)","set_per_process_memory_fraction(min(1,(int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20/torch.cuda.get_device_properties(0).total_memory))")
    if mode=='measure':
        replace('order=rng.choice(len(vs),2,replace=False)','order=sorted(range(len(vs)),key=lambda i:-len(vs[i][1]))[:2]')
        replace('train=tr[:1] if smoke else tr', '''def largest_pair(key):
    sizes=sorted((len(x) for _,x,_ in data.views(key)),reverse=True)
    return sum(sizes[:2])
train=sorted(tr,key=largest_pair,reverse=True)[:16]''')
        replace('    model.eval()',"""    torch.cuda.synchronize();dump(dest/'peak.json',dict(peak_reserved=torch.cuda.max_memory_reserved()));sys.exit()
    model.eval()""")
    sys.argv=['cross_train.py',mode,limit]
    exec(compile(src,str(K/'cross_train.py'),'exec'),dict(__name__='__main__',__file__=str(K/'cross_train.py')))
