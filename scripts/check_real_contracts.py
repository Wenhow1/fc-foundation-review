"""Repeat invariance and masking contracts on actual audited participants."""
import argparse,json,hashlib
from pathlib import Path
import torch
from fcfoundation.data import FCSubjectDataset,collate_subjects
from fcfoundation.model import SharedGPS,build_graph,edge_mask
from fcfoundation.training import atomic_json
p=argparse.ArgumentParser();p.add_argument('--qc',type=Path,required=True);p.add_argument('--metadata',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();torch.set_num_threads(1);torch.manual_seed(11)
keys={(r['dataset_id'],r['subject_id']) for r in json.loads((a.qc/'pilot_candidates.json').read_text())['subjects']}
ds=FCSubjectDataset(a.qc/'eligible_subject_manifest.tsv',a.qc/'matrix_checks.jsonl',a.metadata,keys)
samples=[ds[i] for i in range(len(ds))];model=SharedGPS().eval();errors={'leakage':0.,'permutation':0.,'batch_isolation':0.,'view_subset':0.};sizes={}
with torch.no_grad():
 for i,s in enumerate(samples):
  view=s['views'][i%len(s['views'])];fc=view['fc'];m=edge_mask(fc,seed=11+i);g=build_graph(fc,m)
  y=model([g])[0];sizes[len(fc)]=sizes.get(len(fc),0)+1
  changed=fc.clone();changed[m]=-fc[m];g2=build_graph(changed,m)
  for k in ['x','edge_index','edge_attr']:torch.testing.assert_close(g[k],g2[k],atol=0,rtol=0)
  z=model([g2])[0];errors['leakage']=max(errors['leakage'],float((y-z).abs().max()));torch.testing.assert_close(y,z,atol=0,rtol=0)
  perm=torch.randperm(len(fc));z=model([build_graph(fc[perm][:,perm],m[perm][:,perm])])[0]
  errors['permutation']=max(errors['permutation'],float((y[perm][:,perm]-z).abs().max()));torch.testing.assert_close(y[perm][:,perm],z,atol=3e-6,rtol=3e-5)
  other=samples[(i+1)%len(samples)]['views'][0]['fc'];z=model([g,build_graph(other,edge_mask(other,seed=90))])[0]
  errors['batch_isolation']=max(errors['batch_isolation'],float((y-z).abs().max()));torch.testing.assert_close(y,z,atol=3e-6,rtol=3e-5)
  graphs=[build_graph(v['fc'],edge_mask(v['fc'],seed=19)) for v in s['views']]
  full=model(graphs)
  for count in [1,3]:
   selected=dict(s,views=s['views'][:count]);b=collate_subjects([selected]);assert len(b['views'])==count
   subset=model(graphs[:count])
   for pred,ref in zip(subset,full):
    errors['view_subset']=max(errors['view_subset'],float((pred-ref).abs().max()));torch.testing.assert_close(pred,ref,atol=3e-6,rtol=3e-5)
result={'status':'passed','participants':len(samples),'all_views':sum(len(s['views']) for s in samples),'invariance_selected_views_by_nodes':sizes,'max_absolute_errors':errors,'view_subsets_checked':[1,3,5],'scope':'real-data CPU correctness, not downstream robustness or performance','optimizer_steps':0}
a.output.parent.mkdir(parents=True,exist_ok=True);atomic_json(a.output,result);print(json.dumps(result,indent=2))
