"""Run from a new versioned experiment folder on the server (parent contains the HCP archives)."""
import argparse
import hashlib
from pathlib import Path
from fcfoundation.paths import data_root

import numpy as np
import torch
from torch import nn
from torch_geometric.transforms import AddRandomWalkPE

from fcfoundation.model import build_graph
from fcfoundation.training import atomic_checkpoint, atomic_json, data_digest, digest, seed_all
from hcp_coordinate_holdout import FAMILIES, coordinates, make_mask, model_init, predict, read, sha

ARMS = ('A0', 'A1', 'A2', 'A3', 'A4')
ROOT = Path('.')
BASE = data_root()
ARCHIVE = BASE / 'coordinate_b_20261117'
CONTEXT = read(ARCHIVE / 'freeze.json')
CONFIG = CONTEXT['config']
RWSE = AddRandomWalkPE(20, attr_name='pe')


class SeparateInputs(nn.Module):
    def __init__(self, pe_size):
        super().__init__()
        self.statistics = nn.Linear(5, 24)
        self.position = nn.Linear(pe_size, 8)

    def forward(self, inputs):
        return torch.cat((self.statistics(inputs[:, :5]), self.position(inputs[:, 5:])), dim=1)


def model_for(arm):
    model = model_init(CONFIG)
    full = model.input
    with torch.no_grad():
        if arm == 'A0':
            model.input = nn.Linear(5, 32)
            model.input.weight.copy_(full.weight[:, :5])
            model.input.bias.copy_(full.bias)
        elif arm in ('A2', 'A3', 'A4'):
            torch.manual_seed(11)
            model.input = SeparateInputs(20 if arm == 'A4' else 3)
            model.input.statistics.weight.copy_(full.weight[:24, :5])
            model.input.statistics.bias.copy_(full.bias[:24])
            if arm != 'A4':
                model.input.position.weight.copy_(full.weight[24:, 5:])
            model.input.position.bias.copy_(full.bias[24:])
    return model


def prepare_graph(fc, mask, table, arm):
    graph = build_graph(fc, mask)
    if arm == 'A4':
        graph = RWSE(graph)
        position = graph.pe
    elif arm == 'A0':
        return graph
    else:
        position = table['shuffle' if arm == 'A3' else 'true']
    graph.x = torch.cat((graph.x, position), dim=1)
    return graph


def dev_data():
    return torch.load(BASE / 'stage4_ofat_20261111/fc.private.pt', mmap=True, weights_only=False)


def parameter_counts(model):
    blocks = {'input.'+name: sum(p.numel() for p in child.parameters())
              for name, child in model.input.named_children()}
    if not blocks:
        blocks['input'] = sum(p.numel() for p in model.input.parameters())
    for name, modules in [('GPS', model.layers), ('LayerNorm', model.norms)]:
        for k, mod in enumerate(modules):
            blocks[f'{name}{k+1}'] = sum(p.numel() for p in mod.parameters())
    blocks['decoder'] = sum(p.numel() for p in model.decoder.parameters())
    total = sum(p.numel() for p in model.parameters())
    assert sum(blocks.values()) == total
    return {'total': total, 'components': blocks}


def freeze():
    seed_all(11)
    tables = coordinates(ROOT)
    cache = dev_data()
    assert cache['split_sha256'] == CONTEXT['cache_split_sha256']
    for key, tag, n in [('train','train_data_sha256',1668), ('validation','validation_data_sha256',72), ('second','validation_rest2_sha256',72)]:
        assert len(cache[key]) == n and data_digest(cache[key]) == CONTEXT[tag]
    val = cache['validation']
    masks = hashlib.sha256()
    for row in val:
        for view in row['views']:
            masks.update(make_mask(row, view, 'validation', 0).numpy().tobytes())
    assert masks.hexdigest() == CONTEXT['validation_mask_sha256']
    anchor = read(BASE / 'line_a_20261116/anchor_receipt.json')
    assert anchor['validation_mask_sha256'] == masks.hexdigest()
    assert sha(BASE / 'line_a_20261116/anchors.private.npz') == anchor['errors_sha256']
    test = torch.rand(12, 12)
    test = (test + test.T)/2
    from fcfoundation.model import edge_mask
    mask = edge_mask(test, .5, 11)
    pairs = mask.triu(1).nonzero().T
    table = {k: v[:12] for k,v in next(iter(tables.values())).items()}
    counts = {}
    backbone = model_for('A1').state_dict()
    for arm in ARMS:
        model = model_for(arm)
        for name,p in model.state_dict().items():
            if not name.startswith('input.'):
                assert torch.equal(p, backbone[name])
        g = prepare_graph(test, mask, table, arm)
        g2 = prepare_graph(test.masked_fill(mask, -.765), mask, table, arm)
        assert all(torch.equal(getattr(g,k),getattr(g2,k)) for k in ('x','edge_attr','edge_index'))
        prediction = predict(model, g, pairs)
        torch.testing.assert_close(prediction, model([g])[0][tuple(pairs)])
        prediction.square().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        counts[arm] = parameter_counts(model)
    assert all(torch.equal(a,b) for a,b in zip(model_for('A2').parameters(),model_for('A3').parameters()))
    receipt = {'counts':counts, 'inputs':CONTEXT, 'anchors':anchor, 'protocol_sha256':sha(ROOT/'gps_baseline_v1_pe.md'),
               'code_sha256':sha(Path(__file__)), 'synthetic_checks_passed':True}
    if Path('freeze.json').exists():
        assert read(Path('freeze.json')) == receipt
    else:
        atomic_json('freeze.json', receipt)


def configure_gpu():
    # One training process per physical card. Leave room for the CUDA context
    # and for the existing job outside the allocator's 8 GiB budget.
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(8 * 1024**3 / total, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)


def train(arm, device):
    receipt = read(Path('freeze.json'))
    assert sha(Path(__file__)) == receipt['code_sha256']
    if device == 'cuda':
        configure_gpu()
    stamp = sha(Path('freeze.json'))
    rows = dev_data()['train']
    coords = coordinates(ROOT)
    model = model_for(arm).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])
    dest = Path(arm)
    dest.mkdir(exist_ok=True)
    history = []
    if (dest/'last.pt').exists():
        ck = torch.load(dest/'last.pt', map_location='cpu', weights_only=False)
        assert (ck['arm'],ck['freeze']) == (arm,stamp)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        history = ck['history']
    elif arm == 'A0':
        atomic_checkpoint(dest/'epoch_000.pt', {'epoch':0,'model':model.state_dict(),'freeze':stamp,'arm':arm})
    for epoch in range(1+len(history),11):
        order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(11+epoch)).tolist()
        masks = hashlib.sha256()
        for step, i in enumerate(order,1):
            person = rows[i]
            assert {len(v['fc']) for v in person['views']} == set(FAMILIES) and len(person['views'])==5
            opt.zero_grad(set_to_none=True)
            for v in person['views']:
                fc = v['fc']
                mask = make_mask(person, v, 'train', epoch)
                masks.update(mask.numpy().tobytes())
                pairs = mask.triu(1).nonzero().T
                g = prepare_graph(fc, mask, coords[person['subject_key'][0],len(fc)], arm)
                target = fc[tuple(pairs)].to(device)
                loss = (predict(model,g.to(device),pairs.to(device))-target).square().mean()/5
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if step % 100 == 0:
                atomic_json(dest/'progress.json', {'epoch':epoch,'step':step})
        history.append({'epoch':epoch,'updates':len(rows),'order':digest(order),'mask':masks.hexdigest()})
        ck = {'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,
              'arm':arm,'history':history,'freeze':stamp}
        if epoch in (5,10):
            atomic_checkpoint(dest/f'epoch_{epoch:03}.pt',ck)
        atomic_checkpoint(dest/'last.pt',ck)
        atomic_json(dest/'progress.json', {'epoch':epoch,'step':len(rows)})
        print(arm, epoch, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['freeze',*ARMS])
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    args = parser.parse_args()
    cmd = args.action
    if cmd == 'freeze':
        freeze()
    else:
        train(cmd,args.device)
