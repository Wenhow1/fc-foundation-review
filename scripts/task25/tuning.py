"""Use the FM14 development splits, inner selection and readouts for two new ablations."""
import os,sys
from pathlib import Path
Q=Path(__file__).resolve().parents[1];sys.path.insert(0,str(Q))
task,mode=sys.argv[1:3]
source=(Q/'task22/fm14/paired_fit.py').read_text()
def change(old,new):
    global source
    assert source.count(old)==1,old
    source=source.replace(old,new)
change("METHODS = ('pretrained','random')","METHODS = ('encoder-tenth','last-gps')")
change("model,_,_=classifier(method)","model,_,_=classifier('pretrained')")
change("optimizer=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=.01)", """if method=='last-gps':
        model.encoder.requires_grad_(False)
        model.encoder.layers[-1].requires_grad_(True)
        model.encoder.norms[-1].requires_grad_(True)
    groups=[dict(params=model.head.parameters(),multiplier=1.),dict(params=[p for p in model.encoder.parameters() if p.requires_grad],multiplier=.1 if method=='encoder-tenth' else 1.)]
    optimizer=torch.optim.AdamW(groups,lr=rate,weight_decay=.01)""")
change("group['lr']=step_lr","group['lr']=group['multiplier']*step_lr")
change("folder=Q/'jobs'/f'FM14-{task}'/mode","folder=Q/'jobs'/f'FT25-{task}'/mode")
change("fit('pretrained',bank,tr,va","fit('encoder-tenth',bank,tr,va")
change("from task22.registry import OUT","OUT=Q/'task25'\nPRIVATE=OUT/'private'")
source=source.replace("f'fm14-{task}-","f'ft25-{task}-")
sys.argv=[str(Q/'task22/fm14/paired_fit.py'),'FM14-'+task,mode]
exec(compile(source,sys.argv[0],'exec'),dict(__name__='__main__',__file__=sys.argv[0]))
