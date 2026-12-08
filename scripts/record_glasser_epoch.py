"""Render the four checkpoint summaries as one short, GitHub-readable experiment record."""
import argparse
import json
from pathlib import Path

MARK='<!-- matched-epoch-evidence -->'
STAGES=(0,1,5,10)
TASKS=('A01_cognition','A01_sex','A02_sex','A02_age')


def replay_summary(replay, results):
    epochs = replay['epochs']
    assert set(epochs) == {str(e) for e in STAGES}
    mse = [epochs[str(e)]['validation_MSE'] for e in STAGES]
    final = results[10]['hcp']
    zero = results[0]['hcp']
    cog_delta = final['A01_cognition']['r'] - zero['A01_cognition']['r']
    age_delta = final['A02_age']['MAE_years'] - zero['A02_age']['MAE_years']
    lines = [
        '', '## 与直接使用 FC 的比较', '',
        '在同一批 436 人上，按人对齐第 10 轮和两个参照模型的折外预测。区间仅反映当前分折及已拟合模型下的配对抽样波动。',
        '', '| 第 10 轮减参照模型 | AUROC 差 | 配对 95% 区间 |',
        '|---|---:|---|',
    ]
    for key, name in [('direct_network_means', '直接展开 360×12 网络均值'),
                      ('raw_FC', '直接用原始 FC 的上三角')]:
        comparison = epochs['10']['ABIDE_minus_reference'][key]
        low, high = comparison['AUROC_interval']
        lines.append(f"| {name} | {comparison['mean']['AUROC']:+.4f} | [{low:+.4f}, {high:+.4f}] |")
    lines += [
        '', '## HCP 重建和表型', '',
        f"用相同的 {replay['hcp_validation_n']} 名验证者和固定遮挡从权重重算，"
        f"第 0、1、5、10 轮的重建 MSE 依次为 {'、'.join(f'{value:.6f}' for value in mse)}。",
        '', f"第 10 轮相对第 0 轮，YA 的流体认知相关变化为 {cog_delta:+.4f}，"
        f"Aging 的年龄平均绝对误差变化为 {age_delta:+.3f} 年。性别 AUROC 的变化分别为 "
        f"YA {final['A01_sex']['AUROC'] - zero['A01_sex']['AUROC']:+.4f} 和 "
        f"Aging {final['A02_sex']['AUROC'] - zero['A02_sex']['AUROC']:+.4f}。",
        '', '本轮检验一条固定初始化、真实网络输入的轨迹。其他初始化的稳定性、不同图谱在同一个人身上的融合收益，以及独立队列上的分类表现仍待验证。',
        '', '[固定遮挡重算与两组基线的配对结果](../reports/glasser_epoch10/trajectory_replay.json)',
    ]
    return lines


def render(repo):
    directory=repo/'reports/glasser_epoch10'
    docs=repo/'docs/glasser_epoch10.md'
    base=docs.read_text().split(MARK)[0].rstrip()
    results={e:json.loads((directory/f'epoch_{e:03d}.json').read_text()) for e in STAGES if (directory/f'epoch_{e:03d}.json').exists()}
    assert results and 0 in results
    hashes=set()
    lines=['',MARK,'','## 已核验的检查点','','表中为相同人群、相同外折上独立拟合线性探针的均值。ABIDE 的区间为相对同一模型第 0 轮的配对 AUROC 差区间。HCP 性别以 F 为阳性。','','| 轮次 | HCP 更新数 | ABIDE AUROC | ABIDE 平衡准确率 | ΔAUROC [95%区间] | YA 流体认知 r | YA 性别 AUROC | Aging 性别 AUROC | Aging 年龄 MAE（年） | Aging 年龄 r |','|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|']
    for e,r in results.items():
        hashes.add(r['checkpoint_sha256'])
        assert r['epoch']==e and r['model_updates']==1668*e and r['independent_metric_replay'] and r['abide_split']==results[0]['abide_split'] and r['HCP_folds']==results[0]['HCP_folds']
        a=r['ABIDE']; h=r['hcp'];lo,hi=a['paired_AUROC_interval']
        diff='基线' if e==0 else f"{a['vs_zero']['AUROC']:+.4f} [{lo:+.4f}, {hi:+.4f}]"
        lines.append(f"| {e} | {r['model_updates']:,} | {a['mean']['AUROC']:.4f} | {a['mean']['balanced_accuracy']:.2%} | {diff} | {h['A01_cognition']['r']:.4f} | {h['A01_sex']['AUROC']:.4f} | {h['A02_sex']['AUROC']:.4f} | {h['A02_age']['MAE_years']:.3f} | {h['A02_age']['r']:.4f} |")
    assert len(hashes)==len(results)
    if 10 in results:
        assert len(results)==4
        r=results[10];a=r['ABIDE']
        dx=a['vs_zero']['AUROC'];low=a['paired_AUROC_interval'][0]
        finding=('第 10 轮主指标未超过第 0 轮。按原规则停止增加轮数，与老师讨论预训练目标。' if dx<=0 else
                 '第 10 轮点估计提高，配对区间跨零。按原规则记为不确定，不自动延长训练。' if low<=0 else
                 '第 10 轮相对第 0 轮的配对区间全为正，在这一开发队列上支持 HCP 参数更新带来分类增益。')
        lines+=['','## 按事先规则的判断','',finding,'',
                f"第 10 轮与直接 360×12 特征（0.6849）的 AUROC 点差为 {a['mean']['AUROC']-.6849197026536219:+.4f}，与原始 FC（0.7340）的点差为 {a['mean']['AUROC']-.7339601110348196:+.4f}。"]
    replay = directory/'trajectory_replay.json'
    if replay.exists():
        lines.extend(replay_summary(json.loads(replay.read_text()), results))
    lines+=['','每份记录保留权重文件、协议和分折的校验值、原五折 ABIDE 数值和 HCP 各终点。种子 11 的第 0 轮与之前冻结随机对照逐人概率核对。','',
        ' · '.join(f'[第 {e} 轮](../reports/glasser_epoch10/epoch_{e:03d}.json)' for e in results)]
    docs.write_text(base+'\n'+'\n'.join(lines)+'\n')
    latest=max(results)
    d=results[latest]
    p=repo/'docs/status.md'
    s=p.read_text()
    start=s.index('## 同一非零初始化的十轮对照')
    end=s.index('\n## ', start+3)
    desc=('十轮训练及四个检查点的全部探针已核验。' if latest==10 else f'运行中，已核验第 {latest} 轮。')
    text=f"## 同一非零初始化的十轮对照\n\n{desc} 当前已记录的检查点为 {', '.join(map(str,results))}；最近一次 ABIDE AUROC {d['ABIDE']['mean']['AUROC']:.4f}。[Claude 可直接读取的简表与决策规则](glasser_epoch10.md)\n"
    updated = s[:start]+text+s[end:]
    if replay.exists():
        decision = f"第 10 轮相对第 0 轮的配对 AUROC 差为 {dx:+.4f}，95% 区间 [{low:+.4f}, {a['paired_AUROC_interval'][1]:+.4f}]。"
        updated = updated.replace(desc, desc + decision, 1)
    p.write_text(updated.replace('更新：2026-11-11（Asia/Singapore）', '更新：2026-11-12（Asia/Singapore）', 1))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('repo',type=Path)
    render(p.parse_args().repo.resolve())
