"""Publish the aggregate confirmation and attention traces after all six school backups verify."""
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TAGS=[f'{a}_{s}' for a in ('C0','C5') for s in (11,12,13)]
SCHOOL='/data2/project-user/neurostorm_2d/fc_foundation/task22_confirm/'
def report(out,result,backups,histories):
    assert set(backups)==set(TAGS) and all(set(v)=={'epoch_020.pt','best.pt'} for v in backups.values())
    assert set(result['scores'])=={'10','15','20'} and len(result['abide'])==12
    for name,data in [('final',result),('school_backups',backups)]:
        (out/(name+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    with (out/'attention.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(['arm_seed','epoch','layer','entropy','single95','scaled_qk_max','scaled_qk_std'])
        for tag,h in histories.items():
            assert len(h['history'])==20
            for row in h['history']:
                k=row['hcp']; q=k.get('scaled_qk')
                for i,(e,p) in enumerate(k['attention_entropy_and_p95']):
                    w.writerow([tag,row['epoch'],i+1,e,p,q[i]['maximum'] if q else 'NA',q[i]['std'] if q else 'NA'])
    with (out/'validation.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(['epoch','cohort','n','C0_11','C0_12','C0_13','C5_11','C5_12','C5_13','difference_pp','lo','hi','PCA'])
        for e,entries in result['scores'].items():
            for key,v in entries.items():w.writerow([e,key,v['n'],*v['C0'],*v['C5'],v['diff'],*v['ci'],v['PCA'] if v.get('PCA') is not None else 'NA'])
    with (out/'abide.tsv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(result['abide'][0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(result['abide'])
    lines=['# C5 与 C0 三种子确认','',f"按任务 22 冻结规则采用 **{result['selected']}**。",'','|轮|C0 REST2，种子 11 / 12 / 13 (%)|C5 REST2 (%)|C5−C0，百分点 [95% 区间]|','|---:|---|---|---|']
    for ep,entries in result['scores'].items():
        r=entries['REST2'];fmt=lambda values:' / '.join(f'{x:.2f}' for x in values)
        lines.append(f"|{ep}|{fmt(r['C0'])}|{fmt(r['C5'])}|{r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]|")
    lines+=['',f"异常标志：{json.dumps(result['flags'],ensure_ascii=False)}。",
           '', '区间在同人内固定种子及图谱配对，按人重抽 10,000 次。ABIDE-I 探针仅作参考，预训练含独立名单的同数据集无标签样本。逐格统计表包含 HCP、非 HCP 和可用 PCA。',
           '', '[完整端点](validation.tsv) · [探针](abide.tsv) · [注意力](attention.tsv) · [学校双份检查点核验](school_backups.json) · [任务 21 崩溃诊断](task21_diagnosis.md)']
    (out/'final.md').write_text('\n'.join(lines)+'\n')

def main(repo,ssh,receipt):
    def cmd(*args,cwd=None):return subprocess.check_output(args,cwd=cwd,stderr=subprocess.DEVNULL,timeout=180)
    def get(name):return json.loads(cmd(ssh,'cat '+SCHOOL+name))
    while not receipt.exists():
        try:
            result=get('final.json');backups=get('backups.json');history={t:get(t+'_epochs.json') for t in TAGS}
            with tempfile.TemporaryDirectory() as d:
                wt=Path(d)/'repo';cmd('git','fetch','-q','origin','main',cwd=repo);cmd('git','worktree','add','-q','--detach',str(wt),'origin/main',cwd=repo)
                try:
                    out=wt/'reports/scale_confirm_v1'
                    if not (out/'final.md').exists():
                        report(out,result,backups,history)
                        with (wt/'docs/status.md').open('a') as f:f.write(f"\n任务 22 六组确认及学校备份完成。冻结规则选择 {result['selected']}。[确认报告](../reports/scale_confirm_v1/final.md)\n")
                        cmd('git','add','reports/scale_confirm_v1','docs/status.md',cwd=wt)
                        cmd('git','diff','--cached','--check',cwd=wt);cmd('git','commit','-qm','Publish completed C5 versus C0 confirmation and verified school backups',cwd=wt)
                        cmd('git','push','origin','HEAD:main',cwd=wt)
                    receipt.write_bytes(cmd('git','log','-1','--format=%H','--','reports/scale_confirm_v1/final.md',cwd=wt))
                finally:cmd('git','worktree','remove','--force',str(wt),cwd=repo)
        except (OSError,ValueError,subprocess.SubprocessError):time.sleep(90)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
