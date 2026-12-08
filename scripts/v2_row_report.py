"""Render aggregate-only, after scalar verification."""
import csv,json
from pathlib import Path
P=Path('reports/v2_row_audit')
def table(n):return list(csv.DictReader((P/n).open(),delimiter='\t'))
def main():
    rows=table('summary.tsv');ad=table('admission.tsv');pw=table('adhd_power.tsv');rc=json.loads((P/'receipt.json').read_text())
    lines=['# v2 第一批 · 行序核查','', '[计算前规则 47866a8](../../docs/v2_row_order_audit.md)：同名行中位 r ≥0.70，且全部名义行中唯一同号 top-1 ≥90%，才支持整体行序。未通过的队列×图谱暂不进带坐标 v2；不修改原始矩阵，不据此重排行。', '',
           f"核对任务 9 的 25 个组合。10 个 HCP 主包组合沿用已逐文件核对的双轴 CIFTI 标签；另 15 个用跨人群连接指纹核查。按视图门槛保留 {rc['eligible_views']:,}/{rc['index_views']:,} 个视图；至少一套可用的候选人 {rc['eligible_people']:,}/{rc['index_people']:,}。这是行序筛选后的上限，并非新训练名单。",'',
           '|队列|图谱|查询 / 参考人数|同名行中位 r|唯一同号 top-1|处置|','|---|---|---:|---:|---:|---|']
    for r in rows:
        lines.append('|'+ '|'.join([r['dataset'],r['atlas'],f"{r['query_people']} / {r['reference_people']}",f"{float(r['median_same_r']):.3f}",f"{r['top1_hits']}/{r['total_rows']}（{float(r['top1_fraction']):.1%}）",'整体通过' if r['decision']=='pass' else '暂缓该视图'])+'|')
    lines+=['','AAL、CC200 参照来自官方 PCP filt_noglobal ROI；ABIDE 自查分两半，否则与全体官方训练参考相比。Power、Glasser 没有现成官方 ROI 参考；从 917 名 ABIDE-I 候选中按 ID 匹配到 '+str(rc['matched'])+' 份完整的本地 PCP C-PAC filt_global 预处理 BOLD（修复目录优先），用全帧在明确行序模板上重提。它们是官方 BOLD 的本地衍生参考，不是 PCP 发布的 Power 或 Glasser FC。每条边仅使用两端有效者，少于半数覆盖则不比较。未纳入的 BOLD 不补数据。','',
    '## ADHD-200 Power264 的行 5、10','',
    '|查询|样本|锚列|同号 r|同号排名|最佳行 / r|次佳行 / r|若与另一行互换 r|','|---:|---|---|---:|---:|---|---|---:|']
    for q in pw:
        fr=lambda k:format(float(q[k]),'.3f') if q[k] else '—'
        lines.append('|'+ '|'.join([q['row'],q['sample'],q['mode'],fr('same_r'),q['own_rank'],q['best']+' / '+fr('best_r'),q['second']+' / '+fr('second_r'),fr('alternative_r')])+'|')
    lines+=['','实测：ADHD 第 5 行的最佳参照是 76 行，自身第 2；第 10 行自身第 1。两行互换不能解释结果。第 10 行的证据仅适用于本次 ADHD 指纹，不能据此认证 ABIDE 旧矩阵的同名行。']
    lines+=['','all 为全体 ADHD 训练候选；half0/1 为按规范 ID 排序交替拆半；omit_5_10 把列 5、10 同时排除出连接指纹。跨队列指纹提供旁证，不能替代原提取脚本或对同人 BOLD 的核对；第 5、10 行的坐标未解锁。','',
    '失败可能来自行或列排列、误用模板、预处理与 GSR、覆盖差异或人群差异。本方法以其余列大体有序为前提，不能还原任意的整体置换。通过也不证明每行正确。非命中行和排名差距逐一给出，不强制置换或改任何人的 FC。','',
    '[全部25组合的处置](admission.tsv) · [逐组合与所有非命中行号](summary.tsv) · [逐条不一致与最佳参照行](mismatches.tsv) · [全部逐行证据](all_rows.tsv) · [Power 两行专项](adhd_power.tsv) · [参考覆盖](reference_coverage.tsv) · [核验回执](receipt.json)']
    (P/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
