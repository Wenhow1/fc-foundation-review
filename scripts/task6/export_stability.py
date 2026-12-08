"""Export aggregate, 50-step diagnostic rows from two completed task-6 pilot runs."""
import csv,json,sys
from pathlib import Path

root=Path(__file__).resolve().parent/'stability400'
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['arm','step','peak_lr','warmup_steps','learning_rate','mean_reconstruction_50',
                 'mean_similarity_50','mean_batch_z_std_50','fixed_validation_reconstruction',
                 'step_reconstruction','step_similarity','step_z_std'])
for label,run in [('original','lr0.001-warm930'),('lower_lr_longer_warmup','lr0.0005-warm1860')]:
    path=root/run
    conf=json.loads((path/'summary.json').read_text())
    assert json.loads((path/'done.json').read_text())['step']==400
    assert [row['step'] for row in conf['records']]==list(range(0,401,50))
    for row in conf['records']:
        w=row.get('window',{})
        m=row.get('metrics',{})
        writer.writerow([label,row['step'],conf['config']['peak_lr'],conf['config']['warm_steps'],row.get('lr',0),
                         w.get('reconstruction'),w.get('similarity'),w.get('z_std'),row['val_recon'],
                         m.get('reconstruction'),m.get('similarity'),m.get('z_std')])
