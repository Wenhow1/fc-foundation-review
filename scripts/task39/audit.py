"""All-cell CPU invariance and target arithmetic using only signed train views."""
import argparse
import json
import resource
import time
from pathlib import Path

import torch

import engine as e
from configs import config
from model23 import Model
from knowledge import Bank, Knowledge, sha, target


def train_rows():
    parent = e.w.ensure()
    receipt = e.DATA / "receipt.json"
    assert sha(receipt) == "b235353236478c2ca53512ed0270cd663998273ee772c5923945abdb12aaf7b4"
    manifest = e.DATA / "index.private.json"
    assert sha(manifest) == json.loads(receipt.read_text())["files"][manifest.name]
    rows = json.loads(manifest.read_text())
    assert len(rows) == len(parent) and all(all(r[k] == v for k,v in p.items()) for r,p in zip(rows,parent))
    return [r for r in rows if r["split"] == "train"]


def nodes(base, graph):
    fine = graph.fine
    layer = base.encoder.input
    h = torch.cat((layer.statistics(fine.x[:,:-3]),layer.position(fine.x[:,-3:])),1)
    batch = fine.edge_index.new_zeros(len(h))
    for block, norm in zip(base.encoder.layers,base.encoder.norms):
        h = norm(block(h,fine.edge_index,batch,edge_attr=fine.edge_attr))
    return h


def decode(base,h,edges):
    a,b = h[edges[0]],h[edges[1]]
    return base.encoder.decoder(torch.cat((a+b,(a-b).abs(),a*b),dim=-1)).flatten()


def test_target():
    w = torch.tensor([[.75,0.],[.25,.5],[0.,.5]])
    edges = torch.tensor([[0,1],[2,2]])
    truth = torch.tensor([.8,-.3])
    y,valid = target(w,edges,truth)
    for a in range(2):
        for b in range(a,2):
            i,j = edges
            m = w[i,a]*w[j,b]+w[j,a]*w[i,b]
            assert valid[a,b] == (m.sum()>0)
            if valid[a,b]:
                torch.testing.assert_close(y[a,b],(m*truth).sum()/m.sum())


def audit(folder,out):
    torch.set_num_threads(1)
    test_target()
    t0 = time.monotonic()
    c = {**e.specification("V1",11), **config("C0")}
    base = Model(c,"M5").eval()
    bank = Bank(folder,"K1")
    module = Knowledge(c["width"],bank,"K1").eval()
    wanted = set(bank.cells)
    seen = set()
    rows = train_rows()
    assert len(rows) == 4113
    checked = []
    with torch.no_grad():
        for row in rows:
            if not any(cell.startswith(row["dataset"]+"/") for cell in wanted):
                continue
            for atlas,fc,xyz in e.w.views(row,e.DATA,seen):
                cell = row["dataset"]+"/"+atlas
                if cell not in wanted:
                    continue
                mask = e.w.mask(row,atlas,fc,1)
                edges = mask.triu(1).nonzero().T
                changed = fc.clone()
                changed[mask] = .75
                g = e.graph(c,cell,fc,mask,xyz)
                other = e.graph(c,cell,changed,mask,xyz)
                for key in ("x","edge_index","edge_attr"):
                    assert torch.equal(getattr(g.fine,key),getattr(other.fine,key))
                h = nodes(base,g)
                h2 = nodes(base,other)
                assert torch.equal(h,h2)
                assert torch.equal(decode(base,module.nodes(h,cell),edges),base(g,edges))
                # Exercise active (nonzero) attention separately from the identity check.
                torch.nn.init.eye_(module.output.weight)
                post = module.nodes(h,cell)
                assert not torch.equal(post,h)
                assert torch.equal(post,module.nodes(h2,cell))
                assert torch.equal(decode(base,post,edges),decode(base,module.nodes(h2,cell),edges))
                assert torch.equal(module.functional_prediction(h,cell),module.functional_prediction(h2,cell))
                module.output.weight.zero_()
                w = bank.weights(cell)
                y,valid = target(w,edges,fc[tuple(edges)])
                y2,valid2 = target(w,edges,changed[tuple(edges)])
                assert torch.equal(valid,valid2) and (y[valid]-y2[valid]).abs().max() > .01
                checked.append(dict(cell=cell, nodes=len(fc), hidden_edges=edges.shape[1],
                                    supported_concepts=int((w.sum(0)>0).sum()), valid_pairs=int(valid.sum())))
                wanted.remove(cell)
            if not wanted:
                break
    assert len(checked) == 26 and not wanted
    out.write_text(json.dumps(dict(cells=checked, dataset_receipt=sha(e.DATA/"receipt.json"),
                    zero_init_vs_M5=True, nonzero_attention_invariance=True, target_control=True,
                    seconds=time.monotonic()-t0, max_cpu_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("bank",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    audit(args.bank,args.out)
