"""Verify aggregate scope of the separate server provenance replay; read receipts, not scans."""
from adhd20_row_replay import F,out,h
import json
from collections import Counter
root=F/'adhd_provenance_20261118'
idx=F/'corpus_v2_reader_20261117/cache/index.private.json'
assert h(idx)=='e11b5a6e582bd548896ea5a24d94da3eabda4d586625e45d5e298c6bb688082c'
allow={int(x['id']) for x in json.loads(idx.read_text()) if x['dataset']=='ADHD-200'}
paths=[root/'merge.private.jsonl',root/'pooled.private.jsonl']
a,b=([json.loads(s) for s in p.read_text().splitlines()] for p in paths)
assert len(set(r['id'] for r in a))==len(a)==543 and {r['id'] for r in a}==allow
assert len(set(r['id'] for r in b))==len(b)==345 and all(r['id'] in allow and r['site']!='NYU' and r['missing']==0 for r in b)
assert all(r['site']!='NYU' for r in a)
overall=max(r['errors']['direct' if r['runs']==1 else 'fisher'] for r in a)
assert overall<1e-12 and max(r['maxerr'] for r in b)<1e-5
summary={}
for site in sorted({r['site'] for r in a}):
 v=[r for r in b if r['site']==site];summary[site]=dict(candidates=sum(r['site']==site for r in a),same_person=len(v),max_error=max(r['maxerr'] for r in v),min_r_row5=min(r['row5'] for r in v),min_r_row10=min(r['row10'] for r in v))
(out/'independent_receipts.json').write_text(json.dumps(dict(provenance='Existing separate same-person replay, aggregated and verified against the task 9 allowlist',directory=root.name,hashes={p.name:h(p) for p in [*paths,root/'merge.py',root/'replay.py',root/'pooled_replay.py']},n_single=sum(r['runs']==1 for r in a),n_multi=sum(r['runs']>1 for r in a),maximum_run_to_final_error=overall,sites=summary),indent=2)+'\n')
