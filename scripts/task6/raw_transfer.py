"""Stream the single rest run and its anatomy for the frozen roster to school."""
import concurrent.futures as cf
import hashlib,json,re,subprocess,sys,time
import urllib.parse,urllib.request
import xml.etree.ElementTree as ET
ssh=['ssh',*sys.argv[1:]]
entry='cd /data2/project-user/neurostorm_2d/fc_foundation/task6 && python3 raw_school.py '
bucket='https://s3.amazonaws.com/fcp-indi/'
base='data/Projects/ABIDE_Initiative/RawDataBIDS/'
names=json.loads(subprocess.check_output(ssh+[entry+'list']))
assert len(set(names))==len(names)==20
def lookup(name):
    site,sid=name.rsplit('_',1)
    assert re.fullmatch(r'[A-Za-z0-9_]+',site) and sid.isdigit()
    subject='sub-'+sid.zfill(7)
    prefix=f'{base}{site}/{subject}/'
    for attempt in range(4):
        try:
            q=urllib.parse.urlencode({'list-type':2,'prefix':prefix})
            with urllib.request.urlopen(bucket+'?'+q,timeout=20) as f:tree=ET.fromstring(f.read())
            break
        except OSError:
            if attempt==3:raise
    objects=[dict(key=row.findtext('{*}Key'),size=int(row.findtext('{*}Size')),etag=row.findtext('{*}ETag').strip('"')) for row in tree.findall('{*}Contents')]
    plan={}
    for name,suffix in [('t1','_T1w.nii.gz'),('bold','_bold.nii.gz')]:
        matches=[o for o in objects if o['key'].endswith(suffix)]
        if name=='bold' and len(matches)>1:
            matches=[o for o in matches if '_run-1_' in o['key']]
        if len(matches)!=1:return dict(status='raw pair unresolved',count=len(objects))
        plan[name]=matches[0]
    return dict(status='paired',**plan)
with cf.ThreadPoolExecutor(5) as pool:plan=list(pool.map(lookup,names))
print('paired',sum(r['status']=='paired' for r in plan),'of 20',flush=True)
subprocess.run(ssh+[entry+'plan'],input=json.dumps(plan).encode(),check=True)
def stream(args):
    slot,kind,obj=args
    for attempt in range(4):
        recv=subprocess.Popen(ssh+[entry+f'{slot} {kind}'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        try:
            if recv.stdout.readline().strip()==b'complete':
                recv.stdin.close();assert recv.wait()==0;return
            sha=hashlib.sha256()
            with urllib.request.urlopen(bucket+urllib.parse.quote(obj['key']),timeout=90) as f:
                assert f.headers['ETag'].strip('"')==obj['etag'] and int(f.headers['Content-Length'])==obj['size']
                while True:
                    data=f.read(2**20)
                    if not data:break
                    recv.stdin.write(data);sha.update(data)
            recv.stdin.close()
            assert recv.stdout.readline().decode().strip()==sha.hexdigest() and recv.wait()==0
            print('verified',slot+1,kind,obj['size'],flush=True);return
        except (OSError,AssertionError):
            try:recv.stdin.close()
            except OSError:pass
            recv.wait()
            if attempt==3:raise
            time.sleep(2)
jobs=[(i,k,r[k]) for i,r in enumerate(plan) if r['status']=='paired' for k in ('t1','bold')]
with cf.ThreadPoolExecutor(2) as pool:list(pool.map(stream,jobs))
