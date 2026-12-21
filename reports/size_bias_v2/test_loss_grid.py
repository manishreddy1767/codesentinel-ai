from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.ml.training.losses import build_criterion
from backend.ml.training.trainer import Trainer


@pytest.mark.parametrize("gamma", [0,1,2])
@pytest.mark.parametrize("scale", [1.,.5])
def test_per_function_accumulation(gamma,scale):
    w=1989/59*scale
    model=torch.nn.Linear(1,1,bias=False)
    torch.nn.init.ones_(model.weight)
    x=torch.tensor([-90.,-2.,.4,.2,1.,5.,90.])
    y=torch.tensor([0.,1.,0.,1.,0.,1.,1.])
    z=x*model.weight.flatten()
    signed=z*(1-2*y)
    reference=(torch.nn.functional.softplus(signed)*torch.sigmoid(signed).clamp_min(1e-7).pow(gamma)
               *torch.where(y.bool(),w,1.)).mean()
    expected=torch.autograd.grad(reference,model.weight)[0]
    for loss in (['bce','focal'] if gamma==0 else ['focal']):
        model.zero_grad()
        fn=build_criterion(loss,w,'cpu',gamma)
        terms=fn(model(x[:,None]).flatten(),y)
        assert terms.shape==y.shape
        torch.testing.assert_close(terms.mean(),reference)
        for a,b in [(0,4),(4,6),(6,7)]:
            (fn(model(x[a:b,None]).flatten(),y[a:b]).mean()*((b-a)/32)).backward()
        dummy=SimpleNamespace(model=model,_optimizer_step=lambda:True)
        assert Trainer._finish_window(dummy,32,len(x))
        torch.testing.assert_close(model.weight.grad,expected)
        assert torch.isfinite(model.weight.grad).all()


def test_ties_and_bootstrap():
    from reports.size_bias_v2.audit import best, metric
    from reports.size_bias_v2.loss_results import resample
    y=np.array([0]*40+[1]*5)
    s=np.array([.7]*4+[.1]*36+[.7,.9,.6,.3,.1])
    groups=np.arange(len(y))%2
    w=np.array([[1,1],[2,1],[1,2]])
    for counts,val in zip(w,resample(y,s,groups,w), strict=False):
        idx=np.repeat(np.arange(len(y)),counts[groups])
        a,b=y[idx],s[idx]
        m=metric(a,b,b>=best(a,b))
        np.testing.assert_allclose(val,[m['recall'],m['ap']])
        assert m['fpr']<=.05
