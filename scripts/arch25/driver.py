import fcntl,json,math,os,subprocess,sys,time
from pathlib import Path
b=Path('/root/autodl-tmp/fc/runs/arch25');q=b.parent.parent/'queue'
sys.path.insert(0,str(q));from submit import submit
def run():
    os.umask(0o077)
    lock=(b/'driver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for i in range(1,11):
        a=f'E{i}'; d=b/a
        if (q/'jobs'/f'arch25-{a}-train.json').exists():
            continue
        for mode in (() if (d/'smoke/done.json').exists() else ('leak','smoke','smoke')):
            with (b/'logs'/f'{a}.{mode}.log').open('a') as f:
                subprocess.run(['bash',str(b/'code/run.sh'),a,mode],check=True,stdout=f,stderr=subprocess.STDOUT)
        assert json.loads((d/'smoke/done.json').read_text())['epoch']==2
        for mode in ('measure','train'):
            name=f'arch25-{a}-{mode}'
            cap=(20000 if a=='E9' else 12032) if mode=='measure' else int(math.ceil((peak*1.2+512)/128))*128
            submit(dict(id=name,priority='P2',reserve_mib=cap+1536,cwd=str(b),argv=['bash',str(b/'code/run.sh'),a,mode,str(cap)],requires_file=None,pace_file=None,reference_seconds=None))
            if mode=='measure':
                receipt=q/'receipts'/(name+'.json')
                while not receipt.exists():time.sleep(5)
                assert json.loads(receipt.read_text())['returncode']==0
                peak=json.loads((d/mode/'capacity.json').read_text())['peak_MiB']
        print(a,'training ticket submitted',cap,flush=True)
if __name__=='__main__':run()
