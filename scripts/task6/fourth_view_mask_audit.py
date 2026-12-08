"""CPU-only audit of direct CC200 edge support on AAL116 reconstruction targets."""
import argparse
import ast
from collections import Counter
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse
import torch


ROOT = Path("/root/autodl-tmp/fc")
JOB = ROOT / "runs/v2-fourth-view-geometry"
GEO = ROOT / "ops/task31"
A, B = "AAL116", "CC200"
AA, BB = ("ABIDE-I/" + name for name in (A, B))
AI = np.triu_indices(116, 1)
BI = np.triu_indices(200, 1)
BR = (BI[1], BI[0])
PROTOCOL = "abf990fdcb8bea0aa1c9e8794afa2d1250f0922f0e8f4a5ece3d4db32d1f9f36"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def check_file(path, expected):
    if sha(path) != expected:
        raise RuntimeError(f"Input does not match the registered SHA-256: {path}")
    return path


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def load_function(path, fn, scope):
    tree = ast.parse(path.read_text())
    body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == fn]
    assert len(body) == 1
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), scope)
    return scope[fn]


def geometry():
    direct = check_file(GEO / "direct.npz", "9a3e91c21252634bb8eba78eac57e00e4a102220956190c0ece64922e5740971")
    with np.load(direct, allow_pickle=False) as z:
        o = z[AA + "|" + BB]
    assert o.shape == (116, 200) and (o >= 0).all() and np.isfinite(o).all()
    assert np.allclose(o.sum(1)[o.any(1)], 1)
    q = sparse.csr_matrix((o > 0).astype("int32"))
    two_ends = sparse.kron(q, q, format="csr")[np.ravel_multi_index(AI, (116, 116))]
    incidence = two_ends[:, np.ravel_multi_index(BI, (200, 200))] + two_ends[:, np.ravel_multi_index(BR, (200, 200))]
    incidence.data[:] = 1
    assert incidence.shape == (6670, 19900)
    weights = []
    digests = {"base":"888b94cad949ed93eda7d8d455f0d3e47ed1a2dd36e7594d9977c66b243cd6ac",
               "fine":"ea505b4bd90762384a5176799331a4bb1b17dbca11eb0aa5ea280722fe59002a",
               "extra":"a72a99952e65473e761248f32e00be2b252737f80536184af4c701dcfcd4778a"}
    for bank, keys in (("base", ["Yeo7_strict","Yeo17_strict","CAB12"]), ("fine", ["Schaefer100"]),
                       ("extra", ["TianS1","TianS2","TianS3","TianS4","Schaefer200"])):
        directory = ROOT / "ops/task29/inputs" / bank
        entry = read(directory / "index.json")[BB]
        file = check_file(directory / entry["file"], digests[bank])
        with np.load(file, allow_pickle=False) as data:
            weights.extend([data[k] for k in keys])
    m = np.column_stack(weights).astype("float64")
    assert m.shape == (200,488) and np.isfinite(m).all() and (m>=0).all()
    return o, incidence, m


def scores(target, source, active, visible, initial, o, incidence, m):
    assert np.array_equal(active, active.T) and not active.diagonal().any()
    assert np.array_equal(visible, visible.T) and not visible.diagonal().any()
    v = visible.astype("float64")
    mass = (o @ v @ o.T)[AI]
    direct = (incidence @ visible[BI].astype("int32")) > 0
    assert np.array_equal(mass > 0, direct)
    eligible = active[AI]
    supported = eligible & direct
    auxiliary = o @ v @ m > 0
    record = dict(scored=int(eligible.sum()), exposed=int(supported.sum()), all_target=len(eligible),
                  source_visible=int(visible[BI].sum()), source_initial=initial, all_source=len(BI[0]),
                  supported_target_rows=int((o @ visible.any(1).astype(float) > 0).sum()), all_rows=116,
                  supported_network_cells=int(auxiliary.sum()), all_network_cells=116*488)
    if supported.any() and source is not None:
        proxy = (o @ np.where(visible, source, 0.) @ o.T)[AI][supported] / mass[supported]
        truth = target[AI][supported]
        assert np.isfinite(proxy).all() and np.isfinite(truth).all()
        record["mse"] = float(np.mean((proxy-truth)**2))
        if np.std(truth) > 0 and np.std(proxy) > 0:
            record["correlation"] = float(np.corrcoef(proxy,truth)[0,1])
    return record


def fractions(t):
    return {key: t[num] / t[den] if t[den] else None for key, num, den in [
            ("exposed_of_scored","exposed","scored"), ("scored_of_all_target","scored","all_target"),
            ("retained_of_initially_visible","source_visible","source_initial"),
            ("visible_of_all_source","source_visible","all_source"),
            ("supported_of_all_target_rows","supported_target_rows","all_rows"),
            ("supported_of_all_network_cells","supported_network_cells","all_network_cells")]}


def run(smoke):
    check_file(JOB / "protocol.md", PROTOCOL)
    rosterfile = ROOT / "runs/task6-dev20-full/atlas-switch-b/formal/private/roster.json"
    roster = read(check_file(rosterfile, "1e0e05f8beba1cd8ac509f03e0a0289fd2bdb2f7a3c71e46e6ca0dd0233f65fb"))["rows"]
    assert len(roster)==718 and len({r["key"] for r in roster})==718 and all(set(r["atlases"])=={A,B} for r in roster)
    clean = set(read(check_file(ROOT/"runs/task6/split-design/Clean.json",
                      "26bea31f6d542abd45d69bc31c460e1602f94de9a58b1c8e075e666dcf9f6331"))["people"])
    index = read(check_file(ROOT/"data/task21_scale/v21/index.private.json",
                      "eeb9c07d6a249ba80ae6ae465d42589344b34198eadf52162d45c148acd560f6"))
    rows = {r["dataset"]+"/"+r["id"]:r for r in index if r["dataset"]=="ABIDE-I"}
    seed = load_function(check_file(ROOT/"runs/task6/v2_train.py",
                      "0d20849b3f3bc7efd0a7082cb76bbd4f9716caf797fdac030dc5f92228d234a5"),"seed",dict(json=json, hashlib=hashlib))
    edge_mask = load_function(check_file(ROOT/"repo/src/fcfoundation/model.py",
                      "2e6f862c27ef296067b3d9bc3add59c3994c91d50178bb085fd51595c5594421"),"edge_mask",dict(torch=torch))
    masks = load_function(check_file(GEO/"features.py",
                      "b473223f73a2a744bcf7444e173d4ef1e484b2e03e7fb5e8445ed112e4377225"),"masks",dict(np=np))
    quadrant = load_function(GEO/"runner.py","quadrant",dict(hashlib=hashlib))
    support = read(check_file(GEO/"support.json","7d43dd76b9f10d2dacac32d8e188065d449f1c8870600c6957b3ac5763e44039"))
    o, incidence, m = geometry()
    fixed = [(masks(np.asarray(support[AA],bool),q)[1], masks(np.asarray(support[BB],bool),q)[0]) for q in range(4)]
    template = [scores(None,None,aa,bb,len(BI[0]),o,incidence,m) for aa,bb in fixed]
    assert all(r["exposed"]==0 for r in template)
    out=JOB/("smoke" if smoke else "formal")
    out.mkdir(exist_ok=True); (out/"private").mkdir(exist_ok=True)
    with (out/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        values=[]
        for i,person in enumerate(roster[:2] if smoke else roster):
            key=person["key"]; row=rows[key]
            p=out/"private"/(hashlib.sha256(key.encode()).hexdigest()+".json")
            if not p.exists():
                file=check_file(ROOT/"data/coordinate_v2_task17/revision-6ibr87eg"/row["cache"],row["sha256"])
                with np.load(file,allow_pickle=False) as z:
                    a,b=(z["fc_"+atlas] for atlas in (A,B))
                    assert all(z["valid_"+atlas].all() for atlas in (A,B))
                assert a.shape==(116,116) and b.shape==(200,200)
                assert all(np.isfinite(x).all() and np.allclose(x,x.T,atol=1e-5,rtol=0) for x in (a,b))
                order=np.random.RandomState(seed(11,key,1,"pair")).permutation(2)
                at=[row["atlases"][j] for j in order]
                ma,mb=[edge_mask(torch.from_numpy(arr),.5,seed(11,key,atlas,1,at.index(atlas))).numpy() for arr,atlas in ((a,A),(b,B))]
                vis=~mb;np.fill_diagonal(vis,False); initial=int(vis[BI].sum())
                forbid=(incidence.T @ ma[AI].astype("int32"))>0
                safe=vis.copy()
                safe[BI]=safe[BR]=vis[BI]&~forbid
                q=quadrant("ABIDE-I",row["id"],"fixed")
                sync_a,sync_b=fixed[q]
                output=dict(independent=scores(a,b,ma,vis,initial,o,incidence,m),
                            independent_pruned=scores(a,b,ma,safe,initial,o,incidence,m),
                            synchronized=scores(a,b,sync_a,sync_b,len(BI[0]),o,incidence,m))
                assert not output["independent_pruned"]["exposed"] and not output["synchronized"]["exposed"]
                write(p,dict(person=key,in_clean=key in clean,quadrant=q,scores=output,
                             binding=[PROTOCOL,sha(Path(__file__))]))
            record=read(p)
            assert record["person"]==key and record["binding"]==[PROTOCOL,sha(Path(__file__))]
            values.append(record)
            if (i+1)%50==0 or not i:
                write(out/"status.json",dict(completed=i+1,total=2 if smoke else 718,state="running"))
        groups={}
        for k in values[0]["scores"]:
            records=[x["scores"][k] for x in values]
            totals=Counter({j:sum(r[j] for r in records) for j in template[0]})
            groups[k]=dict(total=totals,pooled_fractions=fractions(totals))
            if k=="independent_pruned":
                retained=np.asarray([r["source_visible"] for r in records])
                groups[k]["remaining_CC_edges_per_person"] = dict(zero=int((retained==0).sum()),min=int(retained.min()),
                    median=float(np.median(retained)),max=int(retained.max()))
            for j in ("correlation","mse"):
                v=[r[j] for r in records if j in r]
                groups[k][j]=dict(people=len(v),person_mean=float(np.mean(v)) if v else None)
        result=dict(n=len(values),in_pretrain=sum(x["in_clean"] for x in values),
              protocol_sha256=PROTOCOL,code_sha256=sha(Path(__file__)),roster_sha256=sha(rosterfile),
              target="AAL116",source="CC200",seed=11,epoch=1,by_mode=groups,
              fixed_quadrant_counts=dict(Counter(x["quadrant"] for x in values)),geometry_by_quadrant=template)
        write(out/"aggregate.json",result)
        write(out/"status.json",dict(completed=len(values),state="complete",aggregate_sha256=sha(out/"aggregate.json")))
        print(out/"aggregate.json",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    os.umask(0o077);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    run(parser.parse_args().smoke)
