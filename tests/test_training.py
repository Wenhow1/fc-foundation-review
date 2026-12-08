import copy, json, tempfile, unittest
import numpy as np
from pathlib import Path
import torch
from fcfoundation.training import atomic_json, train_run, masks_for, data_digest
from test_contracts import example


def samples():
    return [{'subject_key':('synthetic',str(i)), 'views':[{'atlas_id':'synthetic8','fc':example(8,i+10)[0]}]} for i in range(3)]


def config():return {'seed':11,'model':{'width':8,'layers':1,'heads':2},'mask_ratio':.5,'lr':.003,'weight_decay':.01,'epochs':6}


def equal_tree(a,b):
    if torch.is_tensor(a):torch.testing.assert_close(a,b,atol=0,rtol=0)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal_tree(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal_tree(x,y)
    else:assert a==b


class TrainingContracts(unittest.TestCase):
    def test_epoch_history_numpy_scalars_and_atomic_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'epochs.json'
            atomic_json(path,{'history':[{'best_now':np.bool_(False),'epoch':np.int64(2),
                                          'validation':np.array([np.float32(0.25)])}]})
            record=json.loads(path.read_text())['history'][0]
            self.assertIs(record['best_now'],False)
            self.assertEqual(record,dict(best_now=False,epoch=2,validation=[0.25]))
            with self.assertRaises(TypeError):
                atomic_json(path,{'unsupported':object()})
            self.assertEqual(json.loads(path.read_text())['history'][0],record)

    def test_requested_first_epoch_snapshot_matches_resumable_state(self):
        data=samples()
        cfg={**config(),'checkpoint_epochs':[1]}
        with tempfile.TemporaryDirectory() as temp:
            dest=Path(temp)
            train_run(data[:2],data[2:],cfg,dest,{'test':True},stop_after=1)
            snapshot=torch.load(dest/'epoch_001.pt',weights_only=False)
            last=torch.load(dest/'last.pt',weights_only=False)
            self.assertEqual(snapshot['epoch'],1)
            equal_tree(snapshot['model'],last['model'])

    def test_resume_exact_and_checkpoint_policy(self):
        s=samples();c=config()
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/'continuous',Path(tmp)/'resumed'
            train_run(s[:2],s[2:],c,a,{'test':True})
            train_run(s[:2],s[2:],c,b,{'test':True},stop_after=2)
            train_run(s[:2],s[2:],c,b,{'test':True},resume=True)
            x=torch.load(a/'last.pt',weights_only=False);y=torch.load(b/'last.pt',weights_only=False)
            for k in ['model','optimizer','history','torch_rng','validation_mask_sha256']:equal_tree(x[k],y[k])
            for name in ['last.pt','best.pt','best.json','epoch_005.pt','epoch_006.pt']:
                self.assertTrue((b/name).exists())
            best=torch.load(b/'best.pt',weights_only=False)
            self.assertEqual(best['epoch'],min(y['history'],key=lambda x:x['validation']['mse'])['epoch'])
    def test_resume_refuses_changed_config(self):
        s=samples();c=config()
        with tempfile.TemporaryDirectory() as tmp:
            train_run(s[:2],s[2:],c,tmp,{},stop_after=1);c['lr']*=2
            with self.assertRaises(ValueError):train_run(s[:2],s[2:],c,tmp,{},resume=True)
    def test_participant_leakage_rejected(self):
        s=samples()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):train_run(s[:2],s[1:],config(),tmp,{})
    def test_fixed_validation_and_varying_training_masks(self):
        s=samples();c=config()
        v=masks_for(s,c,'validation');w=masks_for(s,c,'validation')
        self.assertTrue(all(torch.equal(a[0],b[0]) for a,b in zip(v,w)))
        self.assertFalse(torch.equal(masks_for(s,c,'train',1)[0][0],masks_for(s,c,'train',2)[0][0]))
