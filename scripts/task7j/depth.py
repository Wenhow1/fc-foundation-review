"""Nodewise MLP replacement for one GPS block, preserving its parameter budget."""
import os,sys
from pathlib import Path
import torch
from torch import nn
D=Path(__file__).resolve().parent;T=D.parent/'task7-stable'
sys.path.insert(0,str(T))
from formal_bn import FormalBN
class NodeBlock(nn.Module):
    def __init__(self,count):
        super().__init__()
        width=(count-1024)//2049
        self.net=nn.Sequential(nn.Linear(1024,width),nn.GELU(),nn.Linear(width,1024))
        # At most 2048 remaining coefficients, all applied as per-channel affine terms.
        left=count-sum(p.numel() for p in self.net.parameters())
        self.gain=nn.Parameter(torch.zeros(min(1024,left)))
        self.offset=nn.Parameter(torch.zeros(max(0,left-1024)))
        assert sum(p.numel() for p in self.parameters())==count
    def forward(self,x,*_,**kwargs):
        z=self.net(x)
        return z*(1+nn.functional.pad(self.gain,(0,1024-len(self.gain))))+nn.functional.pad(self.offset,(0,1024-len(self.offset)))
class D0(FormalBN):
    def __init__(self):
        super().__init__('full','region')
        block=NodeBlock(sum(p.numel() for p in self.layers[0].parameters()))
        self.layers=nn.ModuleList([block]);self.norms=nn.ModuleList([self.norms[0]])
if __name__=='__main__':
    if sys.argv[1]!='smoke':
        torch.cuda.set_per_process_memory_fraction(min((int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20/torch.cuda.get_device_properties(0).total_memory,1.))
    src=(T/'v2_train.py').read_text()
    def replace(a,b):
        global src
        assert src.count(a)==1
        src=src.replace(a,b)
    replace('model = FormalBN(args.arm, "region" if args.cohort.startswith("design-") else "bn").to(device)','model=D0().to(device)')
    replace('d=isolated_directory(args,original) if repairing else original',"d=D/'D0'/args.mode\n    cfg.update(variant='D0',entry_sha=digest(D/'depth.py'))")
    exec(compile(src,str(T/'v2_train.py'),'exec'),dict(globals(),__file__=str(T/'v2_train.py')))
