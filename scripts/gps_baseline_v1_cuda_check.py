"""Test one visible GPU on a synthetic maximum-size atlas before training."""
import copy
import sys
import time

import torch
from fcfoundation.model import edge_mask
from gps_baseline_v1 import ARMS, atomic_json, configure_gpu, model_for, predict, prepare_graph


def main(slot):
    configure_gpu()
    torch.manual_seed(11)
    n = 416
    fc = torch.rand(n,n)
    fc = (fc + fc.T)/2
    mask = edge_mask(fc,.5,11)
    ij = mask.triu(1).nonzero().T
    xyz = torch.rand(n,3)
    table = {'true':xyz,'shuffle':xyz.flip(0)}
    gpu_results = {}
    for arm in ARMS:
        cpu = model_for(arm)
        gpu = copy.deepcopy(cpu).cuda()
        opt = torch.optim.AdamW(gpu.parameters(),lr=.001,weight_decay=.01)
        graph = prepare_graph(fc,mask,table,arm)
        target = fc[tuple(ij)]
        ref = predict(cpu,graph,ij)
        (ref-target).square().mean().backward()
        start = time.monotonic()
        pred = predict(gpu,graph.to('cuda'),ij.cuda())
        (pred-target.cuda()).square().mean().backward()
        torch.testing.assert_close(pred.cpu(),ref,rtol=1e-4,atol=1e-5)
        max_grad_error = 0.
        for a,b in zip(cpu.parameters(),gpu.parameters()):
            torch.testing.assert_close(a.grad,b.grad.cpu(),rtol=5e-4,atol=1e-5)
            max_grad_error = max(max_grad_error,(a.grad-b.grad.cpu()).abs().max().item())
        opt.step()
        torch.cuda.synchronize()
        gpu_results[arm] = {'max_gradient_error':max_grad_error,'max_output_error':(pred.cpu()-ref).abs().max().item(),
                            'seconds_first_step':time.monotonic()-start}
    atomic_json('gpu_check_'+slot+'.json',{'arms':gpu_results,'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,
        'cap_GiB':8,'device':str(torch.cuda.get_device_properties(0))})


if __name__=='__main__':
    main(sys.argv[1])
