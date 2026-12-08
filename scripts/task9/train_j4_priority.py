"""Priority J4 runs with an exact, weight-matched CPU masking audit."""

import os
import sys
import time
from pathlib import Path

import torch

D = Path(__file__).resolve().parent
SOURCE = D.parent / 'task7-k/cross_train.py'
from weekend11 import J4_JOBS, T15_J4


def make_model():
    from formal_bn import FormalBN

    class Joint(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = FormalBN('full', 'region')
            self.merge = torch.nn.Linear(2048, 1024)

    return Joint()


def audit(model, key):
    @torch.no_grad()
    def compare(net, exact):
        reference = []
        _, original = net(key, 0, audit=reference)
        assert len(reference) == len(original) == 2
        maxima = {}
        for name, value in [('repeat', None), ('repeat2', None), ('repeat3', None),
                            ('minus_0.4', -.4), ('plus_0.8', .8)]:
            current = []
            _, changed = net(key, 0, value, audit=current)
            assert len(current) == len(changed) == 2
            for a, b in zip(reference, current):
                assert a.keys() == b.keys() and a['atlas'] == b['atlas']
                for field in a.keys() - {'atlas'}:
                    assert torch.equal(a[field], b[field]), f'J4 changed input: {field}'
            for a, b in zip(original, changed):
                assert torch.isfinite(a).all() and torch.isfinite(b).all()
                if exact:
                    assert torch.equal(a, b), 'J4 CPU masked outputs changed'
            maxima[name] = [float((a - b).abs().max()) for a, b in zip(original, changed)]
        assert all(float(x.std(unbiased=False)) > 0 for x in original)
        return maxima

    if not next(model.parameters()).is_cuda:
        return {'cpu_max_abs': compare(model, exact=True), 'exact_inputs': True}

    # Construct on the CPU without changing the training RNG or allocating a second GPU model.
    with torch.random.fork_rng(devices=[]):
        mirror = type(model)().eval()
    mirror.load_state_dict(model.state_dict())
    return {'cpu_max_abs': compare(mirror, exact=True), 'exact_inputs': True,
            'gpu_max_abs': compare(model, exact=False), 'previous_gpu_atol': 2e-4}


def source_with_device():
    text = SOURCE.read_text()
    changes = {
        'def transport(c,n,m):': 'def transport(c,n,m,device):',
        'target.append(x[i[sc],j[sc]].to(device))': 'target.append(x[i[sc],j[sc]].to(next(self.parameters()).device))',
        '            src,dst=hs[1-k],hs[k];z=self.merge(torch.cat([dst,transport(c,len(src),len(dst))@src],1))':
            '            src,dst=hs[1-k],hs[k]\n'
            '            weight=transport(c,len(src),len(dst),dst.device)\n'
            '            if audit is not None:audit[k]["transport"]=weight\n'
            '            z=self.merge(torch.cat([dst,weight@src],1))',
    }
    for old, new in changes.items():
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


def main():
    tag, mode = sys.argv[1:3]
    assert tag in J4_JOBS and mode in ('smoke', 'measure', 'train')
    os.environ['J4_SEED'] = '12' if tag == T15_J4 else '11'
    text = source_with_device()

    def replace(old, new):
        nonlocal text
        assert text.count(old) == 1, old
        text = text.replace(old, new)

    rate = 1e-4 if tag == 'J4-original' else 5e-5
    replace('lr=1e-4,weight_decay=.01', 'lr=rate,weight_decay=.01')
    replace("dest=D/('J4' if run_seed==11 else f'J4-s{run_seed}')/sys.argv[1]", 'dest=job_root/mode')
    replace('set_per_process_memory_fraction(.85)', "set_per_process_memory_fraction(min(1,(int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20/torch.cuda.get_device_properties(0).total_memory))")
    replace('guard=mask_check(model,valid[0])', 'guard=audit(model,valid[0])')
    replace("hist.append(dict(epoch=e,", "hist.append(dict(epoch=e,updates=e*math.ceil(len(train)/16),seconds=time.monotonic()-epoch_start,lr=rate,val_recon=score,")
    replace('    model.train();opt.zero_grad();losses=[]', '    epoch_start=time.monotonic()\n    model.train();opt.zero_grad();losses=[]')
    replace('torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),best=best,history=hist,',
            "torch.save(dict(epoch=e,config=dict(task11=tag,seed=run_seed,lr=rate),model=model.state_dict(),optimizer=opt.state_dict(),best=best,history=hist,")
    if mode == 'measure':
        replace('order=rng.choice(len(vs),2,replace=False)', 'order=sorted(range(len(vs)),key=lambda i:-len(vs[i][1]))[:2]')
        replace('train=tr[:1] if smoke else tr', '''def largest_pair(key):
    sizes=sorted((len(x) for _,x,_ in data.views(key)),reverse=True)
    return sum(sizes[:2])
train=sorted(tr,key=largest_pair,reverse=True)[:16]''')
        replace("        dump(dest/f'mask-check-{e:03d}.json',guard)",
                "        torch.cuda.synchronize();dump(dest/'peak.json',dict(peak_reserved=torch.cuda.max_memory_reserved(),audit=guard));sys.exit()")
    sys.argv = [str(SOURCE), mode, os.environ.get('THROUGH', '20')]
    exec(compile(text, str(SOURCE), 'exec'),
         dict(__name__='__main__', __file__=str(SOURCE), audit=audit, job_root=D/'jobs'/tag,
              mode=mode, tag=tag, rate=rate, time=time))


if __name__ == '__main__':
    main()
