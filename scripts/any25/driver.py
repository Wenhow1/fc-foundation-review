import fcntl,sys,math,subprocess,time,json,os
from pathlib import Path
b=Path('/root/autodl-tmp/fc/runs/arch25');q=b.parent.parent/'queue'
sys.path.insert(0,str(q));from submit import submit
def main(arms):
    os.umask(0o077);lock=(b/'ext'/('lock-'+arms[0])).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for a in arms:
        d=b/a
        for mode in ('leak','smoke','smoke'):
            with (b/'logs'/f'{a}.extended.{mode}.log').open('a') as f:subprocess.run(['bash',str(b/'ext/run.sh'),a,mode],check=True,stdout=f,stderr=subprocess.STDOUT)
        assert json.loads((d/'smoke/done.json').read_text())['epoch']==2
        for mode in ('measure','train'):
            name=f'arch25b-{a}-{mode}'
            cap=(17408 if a=='E11' else 12032) if mode=='measure' else math.ceil((peak*1.2+512)/128)*128
            submit(dict(id=name,priority='P3' if a=='E12' else 'P2',reserve_mib=cap+1536,cwd=str(b),argv=['bash',str(b/'ext/run.sh'),a,mode,str(cap)],requires_file=None,pace_file=None,reference_seconds=None))
            if mode=='measure':
                receipt=q/'receipts'/(name+'.json')
                while not receipt.exists():time.sleep(8)
                assert json.loads(receipt.read_text())['returncode']==0
                peak=json.loads((d/mode/'capacity.json').read_text())['peak_MiB']
        print(a,cap,flush=True)
if __name__=='__main__':main(sys.argv[1:])
