"""32-person engineering run, stratified participant split; no family-QC claims."""
import argparse,hashlib,json,collections
from pathlib import Path
import torch,torch_geometric
from fcfoundation.data import FCSubjectDataset
from fcfoundation.training import train_run,atomic_json,digest,seed_for

p=argparse.ArgumentParser();p.add_argument('--qc',type=Path,required=True);p.add_argument('--metadata',type=Path,required=True)
p.add_argument('--out',type=Path,required=True);p.add_argument('--config',type=Path,required=True)
p.add_argument('--resume',action='store_true');p.add_argument('--stop-after',type=int)
a=p.parse_args();config=json.loads(a.config.read_text());root=Path(__file__).resolve().parents[1]
pilot=json.loads((a.qc/'pilot_candidates.json').read_text())['subjects'];keys={(r['dataset_id'],r['subject_id']) for r in pilot}
if len(keys)!=32:raise ValueError('This script is bounded to the audited 32-person engineering pilot')
ds=FCSubjectDataset(a.qc/'eligible_subject_manifest.tsv',a.qc/'matrix_checks.jsonl',a.metadata,keys)
samples=[ds[i] for i in range(len(ds))];train=[];val=[]
for cohort in sorted({s['subject_key'][0] for s in samples}):
    group=sorted([s for s in samples if s['subject_key'][0]==cohort],key=lambda s:digest([config['seed'],list(s['subject_key'])]))
    if len(group)!=16:raise ValueError('Expected 16 people per cohort')
    train.extend(group[:12]);val.extend(group[12:])
split={'purpose':'engineering only','family_status':'NOT_CHECKED','train':[list(s['subject_key']) for s in train],'validation':[list(s['subject_key']) for s in val],'test':[]}
a.out.mkdir(parents=True,exist_ok=True)
if (a.out/'split.private.json').exists():
    if json.loads((a.out/'split.private.json').read_text())!=split:raise ValueError('split changed')
else:atomic_json(a.out/'split.private.json',split)
source_hashes={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (root/'src').rglob('*.py')}
source_hashes['scripts/train_engineering.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
provenance={'source_sha256':source_hashes,'pilot_manifest_sha256':hashlib.sha256((a.qc/'pilot_candidates.json').read_bytes()).hexdigest(),
            'split_sha256':digest(split),'torch':torch.__version__,'pyg':torch_geometric.__version__,'device':'cpu'}
result=train_run(train,val,config,a.out,provenance,resume=a.resume,stop_after=a.stop_after)
print(json.dumps(result,indent=2))
