"""Render the aggregate tables for all scan, diagnostic and confirmation runs."""
import json
from pathlib import Path

def render(result, folder):
    folder.mkdir(exist_ok=True,parents=True)
    lines=['# GraphGPS 宽度、深度与头数扫描','',
           f"入口为指令 1 的 {result['choice']['published']['arm']}，选中的种子 11 配置为 {result['choice']['id']}。"
           ' 两个确认种子保持相同数据、顺序与遮挡。','',
           '|配置|参数量|训练小时|GPU 进程显存 MiB¹|REST1 E %|REST2 E %|REST2 减 PCA [95%]|REST2 减原臂 [95%]|','|---|---:|---:|---:|---:|---:|---:|---:|']
    detail=['run\tatlas\tscan\tE_percent\tPCA_diff_pp\tPCA_low\tPCA_high\tv1_diff_pp\tv1_low\tv1_high']
    resources=['run\ttotal\tcomponents_json\telapsed_s\tpeak_allocated_MiB\tpeak_reserved_MiB\tobserved_process_MiB']
    abide=['run\tatlas\tmean_fold_AUROC\tfold_AUROC']
    def interval(values):return '{:+.3f} [{:+.3f}, {:+.3f}]'.format(*values)
    for key,v in result['runs'].items():
        t=v['train'];overall=v['score']['overall']
        lines.append(f"|{key}|{t['counts']['total']}|{t['elapsed_s']/3600:.2f}|{t['process_MiB']}|"
                     f"{overall['E'][0]:.3f}|{overall['E'][1]:.3f}|{interval(overall['PCA'][1])}|{interval(overall['instruction1'][1])}|")
        for atlas,table in {'overall':overall,**v['score']['atlas']}.items():
            for i,scan in enumerate(['REST1','REST2']):
                detail.append('\t'.join(map(str,[key,atlas,scan,table['E'][i],*table['PCA'][i],*table['instruction1'][i]])))
        resources.append('\t'.join(map(str,[key,t['counts']['total'],json.dumps(t['counts']['components']),
                                        t['elapsed_s'],t['allocated_MiB'],t['reserved_MiB'],t['process_MiB']])))
        for a,z in v['abide'].items():
            abide.append(f"{key}\t{a}\t{z['AUROC']}\t"+','.join(map(str,z.get('by_fold',z.get('AUROC_per_fold',[])))))
    lines.extend(['','任务 1 的相同五折原始 Pearson FC 参考 AUROC：'+ '，'.join(f'{a} {v:.4f}' for a,v in result['raw_pearson_reference'].items())+'。'])
    lines.extend(['','¹ 进程显存为 nvidia-smi 采样，PyTorch 分配器实测峰值单列。复用的指令 1 原臂没有训练全过程的分配器峰值。','',
                  f"数值发散运行数 {len(result['divergences'])}。诊断性低学习率运行不参与选择。",'',
                  '[两扫描整体和逐图谱配对差](paired.tsv) · [含输入层参数与资源](resources.tsv) · [四图谱参考探针](abide.tsv) · [全部数值](results.json) · [评分前方案](../../docs/gps_v1_capacity_scan.md)'])
    for file,rows in [('README.md',lines),('paired.tsv',detail),('resources.tsv',resources),('abide.tsv',abide)]:
        (folder/file).write_text('\n'.join(rows)+'\n')
    (folder/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':render(json.loads(Path('results.json').read_text()),Path('aggregate'))
