import numpy as np
import torch

from .audit import best, folds, match, transfer
from .pilot import GNNConfig, Normalized, build_graph_pool
from .prepare import sample


def test_readout_normalization_and_repeat_invariance():
    torch.manual_seed(42)
    x=torch.randn(7,128,requires_grad=True)
    ids=torch.tensor([0,0,1,1,1,1,1])
    mean=build_graph_pool(GNNConfig())
    actual=Normalized()(x,ids)
    assert torch.allclose(actual,torch.nn.functional.layer_norm(mean(x,index=ids),(128,)))
    assert torch.allclose(actual.norm(dim=1),torch.tensor([128**.5]*2),rtol=1e-4)
    for pool in [mean,Normalized(),build_graph_pool(GNNConfig(pooling='attention'))]:
        scores=pool(x,index=ids)
        repeated=pool(x.repeat(2,1),index=ids.repeat(2))
        assert torch.allclose(scores,repeated,atol=1e-5)
        scores[:,0].sum().backward()
        assert torch.isfinite(x.grad).all() and x.grad.abs().sum()>0
        if list(pool.parameters()):
            assert all(p.grad is not None and p.grad.abs().sum()>0 for p in pool.parameters())
        x.grad=None

def test_matching_and_folds():
    y=np.arange(160)%2
    project=np.arange(160)//8
    a,b=match(dict(label=y,project=project,nodes=np.arange(160)//2),('project','nodes'))
    assert len(a)==80 and all(y[a]==1) and all(y[b]==0)
    assert all(project[a]==project[b])
    k=folds(y,project)
    assert all(len(np.unique(k[project==i]))==1 for i in set(project))
    s=np.random.default_rng(4).random(len(y))
    decisions,_=transfer(y,s,k)
    for i in range(1,6):
        mask=k==i
        assert np.array_equal(decisions[mask],s[mask]>=best(y[~mask],s[~mask]))
    assert not any(np.ones(len(y))>=best(y,np.ones(len(y))))

def test_cohort_reproducibility():
    rows=[dict(label=int(i%33==0),project=str(i%7),group=i%6,i=i) for i in range(3000)]
    a=sample(rows,1024,np.random.default_rng(42))
    assert a==sample(rows,1024,np.random.default_rng(42))
    assert len({r['i'] for r in a})==1024
    assert abs(sum(r['label'] for r in a)-1024*91/3000)<1
