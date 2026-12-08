"""Deliver the aggregate supplement after both checksum-verified backups reach the school."""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from fine_report import markdown
from publish23 import cmd

def deliver(repo,bridge):
    base='/data2/project-user/neurostorm_2d/fc_foundation/task23_multiview_fine/'
    result=json.loads(cmd(bridge,'cat '+base+'final.json'))
    backups=json.loads(cmd(bridge,'cat '+base+'backups.json'))
    assert set(backups)=={'M5','M6'} and all(set(b)=={'epoch_010.pt','best.pt'} for b in backups.values())
    assert set(result['records'])=={'C0','M1','M2','M5','M6'} and result['protocol']=='d89c611'
    with tempfile.TemporaryDirectory() as tmp:
        wt=Path(tmp)/'worktree';cmd('git','fetch','-q','origin','main',cwd=repo)
        cmd('git','worktree','add','-q','--detach',str(wt),'origin/main',cwd=repo)
        try:
            folder='reports/multiview_v1/fine_scale'
            out=wt/folder
            if not (out/'final.md').exists():
                (out/'final.md').write_text(markdown(result))
                for k,v in [('final',result),('school_backups',backups)]: (out/(k+'.json')).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
                arms=('C0','M1','M2','M5','M6')
                table=['scope\t'+'\t'.join(arms)]
                for tag in sorted(set().union(*(result['records'][a]['v21'] for a in arms))):
                    vals=[result['records'][a]['v21'].get(tag) for a in arms]
                    table.append(tag+'\t'+'\t'.join('NA' if x is None else str(x) for x in vals))
                (out/'validation.tsv').write_text('\n'.join(table)+'\n')
                with (wt/'docs/status.md').open('a') as f:f.write('\n任务 23 补充两臂已完成，最终轮和 best 已核验。[M5、M6 与 M1、M2、C0 对照](../reports/multiview_v1/fine_scale/final.md)\n')
                cmd('git','add',folder,'docs/status.md',cwd=wt);cmd('git','diff','--cached','--check',cwd=wt)
                cmd('git','commit','-qm','Publish fine-scale replacement and ablation results and verified backups',cwd=wt)
                cmd('git','push','origin','HEAD:main',cwd=wt)
            return cmd('git','log','-1','--format=%H','--',folder+'/final.md',cwd=wt)
        finally:cmd('git','worktree','remove','--force',str(wt),cwd=repo)

if __name__=='__main__':
    repo,bridge,receipt=Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])
    while not receipt.exists():
        try:receipt.write_bytes(deliver(repo,bridge))
        except (OSError,ValueError,subprocess.SubprocessError):time.sleep(90)
