"""One bounded GPU engineering job, no production training command and no CUDA in the waiter."""
import fcntl,json,os,subprocess,sys,time
from pathlib import Path
root=Path('../gps_stability_20261118')
atlases=('iPA391','Glasser379','Schaefer416')
def task10_finished():
    for s in ('S1','S2'):
        for n in (11,12,13):
            d=root/'jobs'/f'{s}_{n}'
            if (d/'failed.json').exists():raise RuntimeError('Task10 failure; defer and report.')
            if not (d/'epoch_020.pt').is_file() or len(json.loads((d/'epochs.json').read_text()))!=20:return False
    return True
def idle_cards():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    apps={s.strip() for s in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines()}
    return [u for u,f,util in (list(map(str.strip,r.split(','))) for r in rows.splitlines()) if u not in apps and int(f)>=6000 and int(util)<10]
def main():
    lock=open('gpu_engineering.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert Path('cpu_receipt.json').is_file()
    until=time.monotonic()+24*3600
    while time.monotonic()<until:
        if task10_finished():
            todo=[a for a in atlases if not Path(f'gpu_{a}.json').exists()]
            if not todo:
                data={a:json.loads(Path(f'gpu_{a}.json').read_text()) for a in atlases}
                out=Path('gpu_preflight_complete.json');tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(out)
                return
            cards=idle_cards()
            if cards:
                subprocess.run([sys.executable,'-u','scripts/v2_pretrain_preflight.py','gpu',todo[0]],env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[0]),check=True)
                continue
        time.sleep(60)
    raise RuntimeError('No approved idle GPU window in 24 h. No production run started.')
if __name__=='__main__':main()
