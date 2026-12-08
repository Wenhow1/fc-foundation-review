"""Publish completed aggregate results and a verified school backup receipt."""
import json,subprocess,sys,tempfile,time
from pathlib import Path

def cmd(*args,cwd=None):return subprocess.check_output(args,cwd=cwd,stderr=subprocess.DEVNULL,timeout=180)
def main(repo,ssh,receipt):
    base='/data2/project-user/neurostorm_2d/fc_foundation/task23_multiview/'
    while not receipt.exists():
        try:
            result=json.loads(cmd(ssh,'cat '+base+'final.json'))
            backups=json.loads(cmd(ssh,'cat '+base+'backups.json'))
            assert len(backups)==4 and all(set(z)=={'epoch_010.pt','best.pt'} for z in backups.values())
            with tempfile.TemporaryDirectory() as d:
                wt=Path(d)/'repo';cmd('git','fetch','-q','origin','main',cwd=repo);cmd('git','worktree','add','-q','--detach',str(wt),'origin/main',cwd=repo)
                try:
                    out=wt/'reports/multiview_v1'
                    if not (out/'final.md').exists():
                        for name,value in [('final',result),('school_backups',backups)]:
                            (out/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
                        lines=['# 多视角种子 11 初筛','','|臂|第 10 轮 REST2 (%)|217 人总体 (%)|参数量|实测进程显存峰值 MiB|平均每轮分钟|异常|','|---|---:|---:|---:|---:|---:|---|',
                               f"|C0|{result['C0'][1]:.3f}|{result['C0_internal']['all']['E']:.3f}|2,174,593|—|—|沿用任务 21|"]
                        detail=['arm\tepoch\tgroup\tn\tviews\tE_percent']
                        for arm,r in result['arms'].items():
                            hist=r['history'];assert len(hist)==10
                            hr=hist[-1];peak=max(v['telemetry']['sampled_peak_MiB'] for v in hist);minutes=sum(v['epoch_seconds'] for v in hist)/600
                            lines.append(f"|{arm}|{hr['REST2']:.3f}|{hr['v21']['all']['E']:.3f}|{r['parameters']:,}|{peak}|{minutes:.2f}|{r['flags'] or '无'}|")
                            for ep in (5,10):
                                for group,row in hist[ep-1]['v21'].items():detail.append(f"{arm}\t{ep}\t{group}\t{row['n']}\t{row['views']}\t{row['E']}")
                        for arm,pair in result['pairs'].items():
                            verdict='值得三种子确认' if pair['qualifies'] else '未达到确认门槛'
                            lines+=['',f"**{arm} {verdict}。** REST2 相对 C0 {pair['versus_C0']:+.3f} 个百分点，相对同实现随机臂 {pair['versus_random']:+.3f} 个百分点，217 人总体相对 C0 {pair['internal_delta']:+.3f} 个百分点。"]
                        lines+=['','[分组和逐格结果](validation.tsv) · [逐轮曲线数据](final.json) · [备份校验](school_backups.json) · [几何及测试](preflight.md)']
                        (out/'final.md').write_text('\n'.join(lines)+'\n');(out/'validation.tsv').write_text('\n'.join(detail)+'\n')
                        with (wt/'docs/status.md').open('a') as f:f.write('\n任务 23 四臂十轮初筛和学校最终轮、best 备份已完成。[结果及固定门槛判读](../reports/multiview_v1/final.md)\n')
                        cmd('git','add','reports/multiview_v1','docs/status.md',cwd=wt);cmd('git','diff','--cached','--check',cwd=wt)
                        cmd('git','commit','-qm','Report four completed multiview screens and verified checkpoint backups',cwd=wt)
                        cmd('git','push','origin','HEAD:main',cwd=wt)
                    receipt.write_bytes(cmd('git','log','-1','--format=%H','--','reports/multiview_v1/final.md',cwd=wt))
                finally:cmd('git','worktree','remove','--force',str(wt),cwd=repo)
        except (OSError,ValueError,subprocess.SubprocessError):time.sleep(90)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
