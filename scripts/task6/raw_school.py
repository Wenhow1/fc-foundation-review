"""Receive one registered ABIDE-I raw object. Never write to a shared input directory."""
import csv,hashlib,json,os,sys
from pathlib import Path
os.umask(0o077)
root=Path(__file__).resolve().parent
private=root/'calibration20';private.mkdir(exist_ok=True)
ids=json.loads((root/'recipe20/roster.json').read_text())
if sys.argv[1]=='list':
    with open('/data/data_repo/FC_dataset/ABIDE/meta/Phenotypic_V1_0b_preprocessed1.csv',encoding='utf-8-sig') as f:
        meta={int(r['SUB_ID']):r['FILE_ID'] for r in csv.DictReader(f)}
    print(json.dumps([meta[int(i)] for i in ids]))
elif sys.argv[1]=='plan':
    plan=json.load(sys.stdin)
    p=private/'plan.private.json'
    if p.exists():assert json.loads(p.read_text())==plan
    else:
        tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(plan));tmp.replace(p)
else:
    slot,kind=int(sys.argv[1]),sys.argv[2]
    assert kind in ('t1','bold') and 0<=slot<20
    obj=json.loads((private/'plan.private.json').read_text())[slot][kind]
    dst=private/str(slot);dst.mkdir(exist_ok=True)
    target=dst/(kind+'.nii.gz');receipt=dst/(kind+'.ok')
    if target.exists() and receipt.is_file():
        assert target.stat().st_size==obj['size']
        print('complete',flush=True);sys.exit()
    print('ready',flush=True)
    md5=hashlib.md5();sha=hashlib.sha256()
    tmp=target.with_suffix('.part')
    with tmp.open('wb') as f:
        for block in iter(lambda:sys.stdin.buffer.read(2**20),b''):
            f.write(block);md5.update(block);sha.update(block)
    assert tmp.stat().st_size==obj['size']
    if '-' not in obj['etag']:assert md5.hexdigest()==obj['etag']
    tmp.replace(target);receipt.write_text(sha.hexdigest()+'\n')
    print(sha.hexdigest(),flush=True)
