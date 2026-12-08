"""Bind the final CPU checks and geometry indices to the six-arm training release."""
import json
from pathlib import Path
from radius_gate import digest

def freeze(root):
    checks=root/'checks'
    def read(p):return json.loads(p.read_text())
    base=read(root/'matrices/index.json'); fine=read(root/'fine_scale/matrices/index.json')
    coarse_check=read(checks/'readback_cpu.json'); fine_check=read(checks/'fine.json'); rows=read(checks/'rows.json')
    assert len(base)==26 and set(base)==set(fine)==set(coarse_check)==set(fine_check['cells'])==set(rows)
    assert all(c['passed'] and c['arms']==4 for c in coarse_check.values())
    assert all(c['ordered_xyz_agree'] for c in rows.values())
    assert fine_check['input_output_invariance_checks']==52 and fine_check['retained_M1_initial_weights_identical']
    assert fine_check['cpu_backward']==['M5','M6']
    back=read(checks/'backward.json')
    assert set(back)=={'M1','M2','M3','M4'} and all(v['finite_backward'] and v['updated'] for v in back.values())
    parity=read(checks/'parity_cpu.json')
    assert parity['steps']==50 and all(parity[k] for k in ('model_equal','optimizer_equal','loss_grad_lr_equal'))
    for ds in ('ADHD-200','ADNI2','COBRE','SZ_UCLA'):
        for a in ('AAL116sphere','Power264'):
            for idx in (base,fine):assert idx[ds+'/'+a]['file']==f'sphere-{a}-4mm.npz'
    names=['readback_cpu.json','fine.json','rows.json','backward.json','parity_cpu.json']
    gate=dict(protocol_commit='b98c841',radius_mm=10,passed_cells=26,parity_steps=50,
              base_index_sha256=digest(root/'matrices/index.json'),fine_index_sha256=digest(root/'fine_scale/matrices/index.json'),
              checks={k:digest(checks/k) for k in names})
    (root/'release.json').write_text(json.dumps(gate,indent=2)+'\n')
if __name__=='__main__':freeze(Path('reports/multiview_v1/radius10'))
