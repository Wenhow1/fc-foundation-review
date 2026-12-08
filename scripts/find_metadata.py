"""Read-only bounded metadata discovery. Store private paths in caller-selected output."""
import argparse,collections,csv,hashlib,json,os,re,zipfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',action='append',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
family=re.compile(r'family[ _-]?id|mother[ _-]?id|father[ _-]?id|zygos|twin',re.I)
motion=re.compile(r'(^|[ ,;\t\"_])(mean[ _-]?)?fd([ ,;\t\"_]|$)|framewise|motion|movement|rms|qc_issue',re.I)
namepat=re.compile(r'hcp|restricted|family|zygos|motion|confound|qc|completeness',re.I)
skip={'.git','.venv','vendor','node_modules','__pycache__','.cache','site-packages','snap'}
counters=collections.Counter();matches=[];errors=[];visited=set()
for root in a.root:
 for current,dirs,files in os.walk(root,onerror=lambda e:errors.append(str(e))):
  dirs[:]=[d for d in dirs if d not in skip]
  for name in files:
   counters['files_seen']+=1;p=Path(current)/name
   if p.suffix.lower() not in {'.csv','.tsv','.txt','.json','.xlsx','.xls','.zip'}:continue
   try:
    stat=p.stat();key=(stat.st_dev,stat.st_ino)
    if key in visited:continue
    visited.add(key)
    if p.suffix.lower() in {'.csv','.tsv'}:
     counters['table_headers_read']+=1
     with p.open('rb') as f:raw=f.read(32768)
     header=raw.decode('utf-8-sig',errors='replace').splitlines()[0] if raw else ''
     fa=family.findall(header);mo=motion.search(header)
     if fa or mo:matches.append({'path':str(p),'bytes':stat.st_size,'family_header':fa,'motion_or_qc_header':bool(mo),'header':header[:4000]})
    elif namepat.search(name) and p.suffix.lower() in {'.txt','.json','.xlsx','.xls','.zip'}:
     counters['named_candidates']+=1
     rec={'path':str(p),'bytes':stat.st_size,'type':'name_candidate_not_verified'}
     if p.suffix.lower()=='.zip':
      try:
       with zipfile.ZipFile(p) as z:rec['metadata_member_candidates']=[n for n in z.namelist() if re.search(r'family|restrict|zygos|motion|confound|meanfd|qc|completeness',n,re.I) and Path(n).suffix.lower() in {'.csv','.tsv','.txt','.xlsx','.json'}][:100]
      except (zipfile.BadZipFile,OSError) as e:rec['archive_error']=type(e).__name__
     matches.append(rec)
   except (OSError,ValueError) as e:errors.append(str(e))
result={'roots':a.root,'counts':dict(counters),'matches':matches,'errors':errors,'limits':'CSV/TSV headers up to 32KiB; filenames for other types; named ZIP central directories. No claim about inaccessible paths, arbitrary binary archives or unsearched external storage.'}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps({'counts':dict(counters),'matches':len(matches),'errors':len(errors),'family_header_candidates':[r['path'] for r in matches if r.get('family_header')],'hcp_qc_candidates':[r['path'] for r in matches if 'hcp' in r['path'].lower() and r.get('motion_or_qc_header')]},indent=2))
