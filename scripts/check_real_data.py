"""Bounded CPU forward/backward smoke test. Never writes participant identifiers."""
import argparse,json,hashlib,datetime
from pathlib import Path
import torch
from fcfoundation.data import FCSubjectDataset
from fcfoundation.model import SharedGPS,edge_mask,build_graph,reconstruction_loss
p=argparse.ArgumentParser()
p.add_argument('--qc',type=Path,required=True);p.add_argument('--metadata',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();torch.set_num_threads(1);torch.manual_seed(11)
pilot=json.loads((a.qc/'pilot_candidates.json').read_text())['subjects']
keys={(r['dataset_id'],r['subject_id']) for r in pilot}
ds=FCSubjectDataset(a.qc/'eligible_subject_manifest.tsv',a.qc/'matrix_checks.jsonl',a.metadata,keys)
model=SharedGPS(width=32,layers=2,heads=4).eval();views=0;nodes={};means=[]
for i in range(len(ds)):
 s=ds[i]
 for v in s['views']:
  fc=v['fc'];mask=edge_mask(fc,seed=11);graph=build_graph(fc,mask)
  with torch.no_grad():prediction=model([graph])[0];loss=reconstruction_loss(prediction,fc,mask)
  assert prediction.shape==fc.shape and torch.isfinite(prediction).all() and torch.isfinite(loss)
  torch.testing.assert_close(prediction,prediction.T)
  n=len(fc);nodes[n]=nodes.get(n,0)+1;views+=1;means.append(loss.item())
# One real-view backward pass, no optimizer step or model selection.
model.zero_grad();loss=reconstruction_loss(model([graph])[0],fc,mask);loss.backward()
assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
result={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'passed','participants':len(ds),'views':views,'node_counts':nodes,'real_backward':'passed','optimizer_steps_on_real_data':0,'device':'cpu','model':{'implementation':'PyG GPSConv + GINEConv mean aggregation','width':32,'layers':2,'heads':4},'scope':'engineering smoke test only; no efficacy evaluation; no split assigned','pilot_manifest_sha256':hashlib.sha256((a.qc/'pilot_candidates.json').read_bytes()).hexdigest()}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
