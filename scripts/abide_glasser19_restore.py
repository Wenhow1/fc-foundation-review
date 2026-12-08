"""Recover truncated ABIDE-I gzip input into a private derivative; never overwrite the source."""
import csv
import gzip
import hashlib
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request,urlopen

from abide_glasser19_coverage import inspect


def recover(p, dest):
    url='https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/Outputs/cpac/filt_global/func_preproc/'+quote(p.name)
    with urlopen(Request(url,method='HEAD'),timeout=45) as head:
        size=int(head.headers['Content-Length'])
        etag=head.headers['ETag'].strip('"')
    assert 0<p.stat().st_size<size
    tmp=dest.with_suffix('.part')
    shutil.copyfile(p,tmp)
    with urlopen(Request(url,headers={'Range':f'bytes={p.stat().st_size}-','If-Match':'"'+etag+'"'}),timeout=90) as response:
        assert response.status==206 and response.headers['Content-Range']==f'bytes {p.stat().st_size}-{size-1}/{size}'
        with tmp.open('ab') as handle:
            shutil.copyfileobj(response,handle,1<<20)
    assert tmp.stat().st_size==size
    # PCP S3 objects use standard multipart ETags. Confirm every original and added byte together.
    actual_sha=hashlib.sha256()
    parts=[]
    with tmp.open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):
            parts.append(hashlib.md5(block).digest())
            actual_sha.update(block)
    if '-' in etag:
        verified=hashlib.md5(b''.join(parts)).hexdigest()+'-'+str(len(parts))
    else:
        with tmp.open('rb') as h:
            checksum=hashlib.md5()
            for b in iter(lambda:h.read(1<<20),b''):
                checksum.update(b)
        verified=checksum.hexdigest()
    assert verified==etag
    with gzip.open(tmp,'rb') as handle:
        while handle.read(4<<20):
            pass
    tmp.replace(dest)
    return {'etag':etag,'sha256':actual_sha.hexdigest(),'original_bytes':p.stat().st_size,'complete_bytes':size}


def main(run,atlas,row_table,deny,index):
    import time
    from abide_glasser19_coverage import FIELDS
    work=run/'restored_bold'
    work.mkdir(exist_ok=True)
    denials={int(r['participant_id']) for r in csv.DictReader(deny.open(),delimiter='\t')}
    assert len(denials)==210
    labels=[r['fc_label'] for r in sorted(csv.DictReader(row_table.open(),delimiter='\t'),key=lambda r:int(r['fc_row_1based'])) if int(r['fc_row_1based'])>360]
    allowed={r['FILE_ID']:int(r['SUB_ID']) for r in csv.DictReader(index.open(encoding='utf-8-sig'))}
    def process(item):
        key,pid=item
        try:
            assert allowed[key]==pid and pid not in denials
            root=index.parent.parent/'raw/cpac/filt_global/func_preproc'
            src=root/(key+'_func_preproc.nii.gz')
            assert src.resolve().parent==root
            dst=work/src.name
            receipt=recover(src,dst)
            rows=inspect((pid,key,dst,atlas,labels))
            with (work/(key+'.tsv')).open('w') as f:
                w=csv.DictWriter(f,FIELDS,delimiter='\t');w.writeheader();w.writerows(rows)
            (work/(key+'.json')).write_text(json.dumps(receipt))
            print('verified recovery',flush=True)
        except Exception as e:
            print('recovery failed',key,repr(e),flush=True)
    seen=set()
    while True:
        paths=[run/'coverage.private.tsv',run/'coverage.private.tmp']
        current=next((p for p in paths if p.exists()),None)
        if current is None:
            time.sleep(3)
            continue
        with current.open() as f:
            jobs={(r['file_id'],int(r['participant_id'])) for r in csv.DictReader(f,delimiter='\t') if r.get('reason','') and r['reason'].startswith('unreadable_BOLD_') and r.get('hcp_row')=='361'}
        batch=sorted(jobs-seen)
        if batch:
            with ThreadPoolExecutor(3) as pool:
                list(pool.map(process,batch))
            seen.update(batch)
        if current==paths[0]:
            break
        time.sleep(5)


def finalize(run):
    from abide_glasser19_coverage import FIELDS,summarize
    # Retain the initial unreadable-source audit and publish only verified replacement rows.
    original=run/'coverage.original_sources.private.tsv'
    full=run/'coverage.private.tsv'
    if not original.exists():
        shutil.copyfile(full,original)
        shutil.copyfile(run/'coverage_summary.json',run/'coverage.original_sources_summary.json')
    with original.open() as f:
        records=list(csv.DictReader(f,delimiter='\t'))
    incomplete={r['file_id'] for r in records if r['reason'].startswith('unreadable_BOLD_')}
    repaired={}
    work=run/'restored_bold'
    for key in sorted(incomplete):
        receipt=work/(key+'.json')
        if receipt.exists():
            with (work/(key+'.tsv')).open() as f:
                rows=list(csv.DictReader(f,delimiter='\t'))
            assert len(rows)==19 and {r['file_id'] for r in rows}=={key}
            repaired[key]={r['hcp_row']:r for r in rows}
    tmp=run/'coverage.finalizing.tmp'
    with tmp.open('w') as f:
        w=csv.DictWriter(f,FIELDS,delimiter='\t')
        w.writeheader()
        for r in records:
            w.writerow(repaired[r['file_id']][r['hcp_row']] if r['file_id'] in repaired else r)
    tmp.replace(full)
    summarize(run)
    p=run/'coverage_summary.json'
    result=json.loads(p.read_text())
    result.update(original_unreadable=len(incomplete),official_exact_content_recoveries=len(repaired),
                  recovery_method='Source left intact. Copy original prefix, fetch missing range from matching official PCP S3 derivative, verify full-object ETag and gzip CRC.')
    p.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='finalize':
        finalize(Path(sys.argv[2]))
    else:
        main(*map(Path,sys.argv[1:]))
