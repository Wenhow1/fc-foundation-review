"""Retry a numerically stalled fold under the same L2 and Platt objectives."""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
import warnings
import run_abide_raw_pair as fitting
from permute_power_networks import main

original_base = fitting.base_logits
original_platt = fitting.platt


def stable_base(x,y,z,c):
    try:
        return original_base(x,y,z,c)
    except ConvergenceWarning:
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            model = LogisticRegression(C=c,solver='newton-cholesky',tol=1e-9,max_iter=500).fit(x,y)
        print('same-objective Newton logistic retry',flush=True)
        return model.decision_function(z)


def stable_platt(scores,labels):
    try:
        return original_platt(scores,labels)
    except ValueError:
        x=np.column_stack((scores,np.ones_like(scores)))
        def value(b):
            v=x@b
            return np.mean(np.logaddexp(0,v)-labels*v)
        def grad(b):
            return x.T@(expit(x@b)-labels)/len(x)
        def hess(b):
            p=expit(x@b)
            return (x.T*(p*(1-p)))@x/len(x)
        fit=minimize(value,[1.,0.],method='trust-exact',jac=grad,hess=hess,options={'gtol':1e-10})
        assert np.max(np.abs(grad(fit.x)))<1e-7 and np.isfinite(fit.x).all()
        print('same-objective Newton calibration retry',flush=True)
        return fit.x


if __name__=='__main__':
    fitting.base_logits=stable_base
    fitting.platt=stable_platt
    main(Path.cwd(),int(sys.argv[1]),200,False)
