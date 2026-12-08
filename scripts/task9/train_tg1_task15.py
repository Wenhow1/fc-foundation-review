"""Run the paired one-layer tangent-target arms from task 15."""
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

import tg1_target as tg
from train14 import single_layer
from weekend11 import TG1_TASK15

D=Path(__file__).resolve().parent
AUDIT=D/'tg1-higham-audit'
TARGETS=AUDIT/'targets'
WARMUP=math.ceil(3681/16)


def read(p):
    return json.loads(p.read_text())


def configure_targets():
    tg.P=TARGETS


@lru_cache(maxsize=24)
def geometry(atlas):
    with np.load(TARGETS/(atlas+'-geometry.npz')) as src:
        return {k:src[k] for k in ('inv','alpha','mu','sd')}


class ApprovedTargets(tg.CleanTargets):
    def use_double_holdout(self,*args,**kwargs):
        configure_targets()
        super().use_double_holdout(*args,**kwargs)
        ledger=read(AUDIT/'matrices.private.json')
        removed={r['key'] for r in ledger if r['excluded']}
        assert len(removed)==36 and all(r['split']=='train' and r['other_atlases']==0 for r in ledger)
        assert len(self.train)==3717 and removed<=set(self.train) and not removed.intersection(self.validation)
        self.train=[k for k in self.train if k not in removed]
        assert len(self.train)==3681 and len(self.validation)==191
        self.roster_sha=hashlib.sha256(json.dumps(self.train,separators=(',',':')).encode()).hexdigest()


def settings():
    receipt=read(D/'task15-tg1/audit.json')
    assert receipt['training_after']==3681 and receipt['validation_n']==191
    assert all(receipt[k] is True for k in ('target_shuffle','linear_oracle','masked_zero'))
    ratio=float(read(TARGETS/'scales.json')['variance_ratio'])
    assert math.isfinite(ratio) and ratio>0
    b=float(read(D/'eval/B11/reconstruction.json')['training_record'])
    assert b>0
    # Preserve B11's ratio to target variance and the established guard margin.
    return dict(target_variance_ratio=ratio, b11_pearson_mse=b, equivalent_b11_mse=b*ratio,
                mse_stop_margin_over_b11=.05/b, validation_mse_stop=.05*ratio,
                probe_sd_stop=.01*math.sqrt(ratio),warmup_updates=WARMUP)


def score_view(model, graph, atlas, selected, return_tangent=False):
    """Decode the whole triangle and invert with a correlation-invariant exponent shift."""
    h=model.encode([graph])[0]
    n=len(h)
    values=[]
    for i,j in torch.triu_indices(n,n,device=h.device).split(1024,dim=1):
        a,b=h[i],h[j]
        values.append(model.decoder(torch.cat((a+b,(a-b).abs(),a*b),1)).flatten().double().cpu().numpy())
    z=np.concatenate(values)
    cfg=geometry(atlas)
    i,j=np.triu_indices(n)
    mat=np.zeros((n,n),dtype=float)
    mat[i,j]=mat[j,i]=z*cfg['sd']+cfg['mu']
    eigenvectors=None
    eigenvalues,eigenvectors=np.linalg.eigh(mat)
    magnitudes=np.exp(eigenvalues-eigenvalues[-1])
    half=np.linalg.inv(cfg['inv'])
    root=(half@eigenvectors)*np.sqrt(magnitudes)
    cov=root@root.T
    norm=np.sqrt(cov.diagonal())
    assert np.isfinite(cov).all() and (norm>0).all()
    corr=(cov/norm[:,None])/norm[None,:]
    i,j=selected.cpu().numpy()
    restored=torch.from_numpy(corr[i,j])
    if return_tangent:
        return restored,z[i*n-i*(i-1)//2+j-i]
    return restored


def validation_target(fc,atlas,indices):
    """REST2 scan-B target from the registered FC-only shrinkage policy."""
    configure_targets()
    return tg.rescan_target(fc,atlas,indices)


def main():
    tag,mode=sys.argv[1:3]
    assert tag in TG1_TASK15 and mode in ('smoke','measure','train')
    policy=settings()
    if mode!='smoke':
        cap=(int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20
        torch.cuda.set_per_process_memory_fraction(min(1,cap/torch.cuda.get_device_properties(0).total_memory))
    arm='noSim' if tag.endswith('C3ns') else 'pretrain-1L'
    trainer=D.parent/'task7-stable/v2_train.py'
    src=trainer.read_text()
    replacements={
        'data=Clean()':'data=ApprovedTargets()',
        'model = V2(args.arm).to(device)':'model = single_layer().to(device)',
        'rate=.00025 if args.stress else .0001':'rate=.00025 if args.stress else .00005',
        "d=isolated_directory(args,original) if repairing else original":
            "d=D/'jobs'/tag/args.mode;cfg.update(task11=tag,entry_sha=digest(entry_path),"
            "tg15=policy,training_n=len(data.train),validation_n=len(data.validation),roster_sha=data.roster_sha,"
            "targets_manifest_sha=hashlib.sha256(''.join(digest(x) for x in sorted(TARGETS.glob('*-geometry.npz'))).encode()).hexdigest())",
        "warm=(801 if args.cohort=='design-abcd' else 233) if args.stable and args.mode=='measure' else (233 if args.stable and args.mode=='smoke' else nsteps)":
            "warm=policy['warmup_updates']",
        'expected=rate*args.batch*step/233':"expected=rate*args.batch*step/policy['warmup_updates']",
        "else pr['prediction_sd'] < .01":"else pr['prediction_sd'] < policy['probe_sd_stop']",
        'record.update(extra,spike=score>.05)':"record.update(extra,spike=score>policy['validation_mse_stop'])",
        "if score>.05 and history and history[-1]['val_recon']>.05:":
            "if score>policy['validation_mse_stop'] and history and history[-1]['val_recon']>policy['validation_mse_stop']:",
        "'two consecutive validation MSEs above 0.05'":"'two consecutive validation MSEs above calibrated tangent limit'",
    }
    for old,new in replacements.items():
        assert src.count(old)==1,old
        src=src.replace(old,new)
    sys.argv=['v2_train.py',mode,'--stable','--decoder','linear','--arm',arm,'--seed','11','--batch','16',
              '--cohort','design-clean','--through',os.environ.get('THROUGH','20')]
    exec(compile(src,str(trainer),'exec'),dict(globals(),__file__=str(trainer),tag=tag,policy=policy,entry_path=Path(__file__)))


if __name__=='__main__':
    main()
