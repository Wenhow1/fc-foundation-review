"""Task 21 development-only paired readouts and registered directional calls."""
import sys

from design_rest2_72 import save
from seed12_metrics import D, readout
from task21 import ABLATIONS, NM50, COORD, BASELINE


def judge(tag, summary):
    paired = {'REST2': summary['rest_difference_pp'][1:],
              **{k: v['ci95'][0] for k,v in summary['disease'].items()}}
    if tag == NM50:
        return '50% 过强' if any(paired[t][1]<0 for t in ('asd','ucla')) else '50% 比例曲线点'
    direction = {}
    for name, (low, high) in paired.items():
        if tag == COORD:
            direction[name] = ('加入 GELU 较好' if high<0 else '移除 GELU 较好' if low>0 else 'GELU 无明确差异')
        else:
            direction[name] = ('旧排法较差' if high<0 else '旧排法较好' if low>0 else '两种排法无明确差异')
    return direction


if __name__=='__main__':
    tag = sys.argv[1]
    assert tag in ABLATIONS
    result = readout(tag, BASELINE, [11,11])
    result['decision'] = judge(tag, result)
    save(D/'eval'/tag/'task21-summary.json', result)
