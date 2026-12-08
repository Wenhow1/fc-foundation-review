import importlib.util
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location("probe",Path(__file__).resolve().parents[1]/"scripts/hcp_linear_probe.py")
probe=importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

def test_training_isolated_from_held_out_row_and_targets():
    g=np.random.default_rng(12)
    x=g.normal(size=(26,5))
    c=g.normal(size=(26,2))
    y=x[:,0]+c[:,1]
    train,test=np.arange(20),np.arange(20,26)
    def run():
        return probe.fit_fold(x,y,c,train,test,"cognition",{"ridge_alpha":10.0},False)
    v,p=run()
    x[25]+=1000
    c[25]-=50
    y[test]+=12
    v2,p2=run()
    np.testing.assert_allclose(p2[:-1],p[:-1])
    np.testing.assert_allclose(v2[:-1]-v[:-1],12)
