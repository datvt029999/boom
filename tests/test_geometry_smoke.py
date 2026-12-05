"""Numerical, integration and fairness contracts for the config-selected CPU profile."""
import re
from time import perf_counter

import numpy as np
import pytest
import torch

from artifacts import ROOT, Run, configure, read_config
from data.dataset import Dataset
from data.generate_pool import instance_pool
from evaluation.controlled import paired
from evaluation.time_to_target import budget_rows
from losses.geometry import kl_gaussian, shape_target
from losses.reconstruction import upper_labels
from models.model import ElasticCO
from problems.tsp.operators import feasible
from search.evolution_strategy import solve
from search.gaussian import make_kernel, normals
from two_stage import build_cache, rec_loss, weights_hash


@pytest.fixture
def config():
    configure(42,2)
    return read_config(ROOT/"configs/geometry_smoke.yaml")


@pytest.mark.parametrize("b,t",[(1,1),(3,4)])
def test_tensor_contract(config,b,t):
    model = ElasticCO(config["model"])
    n=12
    x=torch.rand(b,n,3)
    d=torch.cdist(x[:,:,:2],x[:,:,:2])
    tours=torch.stack([torch.randperm(n) for _ in range(b*t)]).reshape(b,t,n)
    dense,h,c,u=model(x,d,tours,return_encoding=True)
    assert h.shape==(b,n,32) and c.shape==(b,64) and u.shape==(b,t,32)
    torch.testing.assert_close(u,model.encode_raw(h,d,tours.flip(-1).roll(3,-1)))
    q,k=model.prepare_decoder(h,c,u)
    pairs=torch.randint(n,(b,t,6,2))
    i,j=pairs.unbind(-1)
    torch.testing.assert_close(model.score_pairs(q,k,d,pairs),dense[torch.arange(b)[:,None,None],torch.arange(t)[None,:,None],i,j])
    assert (upper_labels(dense,tours)[1].sum(-1)==n).all()
    model.normalizer.update_and_snapshot(u.detach())
    torch.testing.assert_close(model.denormalize(model.normalize(u)),u)
    shape=model.M.shape(c,u[:,0])
    assert shape.shape==(b,32,32)
    torch.testing.assert_close(shape,shape.mT)
    torch.testing.assert_close(shape.diagonal(dim1=-2,dim2=-1).sum(-1),torch.full((b,),32.))
    assert torch.linalg.eigvalsh(shape).min()>0


def test_target_and_loss(config):
    a=torch.zeros(3,2,requires_grad=True)
    nb=torch.tensor([[[2.,0.],[float("nan"),0.]],[[0.,0.],[0.,0.]],[[0.,0.],[1.,2.]]])
    cost=torch.full((3,),10.,dtype=torch.float64)
    nc=torch.tensor([[8.,float("nan")],[9.,9.],[11.,12.]],dtype=torch.float64)
    valid=torch.tensor([[True,False],[True,True],[True,True]])
    t,ok,info=shape_target(a,nb,cost,nc,valid)
    assert ok.tolist()==[True,False,False] and not t.requires_grad
    torch.testing.assert_close(t[0],torch.diag(torch.tensor([1.9,.1])))
    assert kl_gaussian(t,t,ok).abs()<1e-6 and info["positive_count"].tolist()==[1,2,0]
    with pytest.raises(FloatingPointError):
        shape_target(a,nb,cost,nc,torch.ones_like(valid))


def test_smallest_training_search_integration(config,tmp_path,monkeypatch):
    """One teacher instance, one update per optimizer, both modes and a partial ES generation."""
    run=Run(tmp_path)
    rows=instance_pool(42,12,"train",0,smoke=True)
    ds=Dataset({k:v[None] for k,v in rows.items()})
    m=ElasticCO(config["model"])
    with monkeypatch.context() as p:
        p.setattr(m.M,"forward",lambda *args:pytest.fail("M called during reconstruction"))
        loss=rec_loss(m,next(ds.batches(42,0,1,True)),True)
        loss.backward()
        torch.optim.AdamW([p for part in (m.I,m.E,m.D) for p in part.parameters()]).step()
    frozen=weights_hash(m,{"I","E","D","normalizer","scale"})
    m.eval().requires_grad_(False)
    cache=build_cache(m,ds,config,float("inf"))
    ok=cache["geo_valid"]
    assert ok.any()
    m.M.requires_grad_(True)
    pred=m.M.shape(cache["context"][ok],cache["z_anchor"][ok])
    loss=kl_gaussian(cache["target_shape"][ok],pred,ok[ok])
    loss.backward()
    assert m.M.fc2.weight.grad[m.latent_dim:].abs().sum()>0
    torch.optim.AdamW(m.M.parameters()).step()
    assert weights_hash(m,{"I","E","D","normalizer","scale"})==frozen
    init=[]
    for mode in ("isotropic","full_geometry","trace_matched"):
        tr=solve(rows["coords"],m,mode,instance=0,seed=42,candidate_budget=5,alpha=.1,post_cap=2)
        assert tr["proposals_issued"]==tr["proposals_started"]==tr["proposals_completed"]==5
        assert feasible(tr["best_tour"])
        assert tr["metric_calls"]==(tr["solution_encodes"] if mode=="full_geometry" else 0)
        init.append(next(e["cost"] for e in tr["events"] if e["kind"]=="initial"))
    assert len(set(init))==1
    assert weights_hash(m,{"I","E","D","normalizer","scale"})==frozen


def test_common_noise_and_censoring(config):
    m=ElasticCO(config["model"]).eval()
    c,z=torch.randn(1,64),torch.randn(1,32)
    with torch.no_grad():
        m.M.fc2.weight.mul_(150)
        x,y=normals(42,0,1,40000,32,4)
        iso=make_kernel(m,c,z,"isotropic")(x,y)
        assert torch.equal(iso,x) and torch.equal(make_kernel(m,c,z,"trace_matched")(x,y),iso)
        eps=make_kernel(m,c,z,"full_geometry")(x,y)[0]
        torch.testing.assert_close(eps.T@eps/len(eps),m.M.shape(c,z)[0],atol=.04,rtol=.04)
    events=[dict(kind="initial",cost=10.,best=10.,seconds=.02,issued=0,started=0,completed=0),
            dict(kind="candidate",cost=9.8,best=9.8,seconds=.08,issued=4,started=1,completed=1)]
    fixed,hits=budget_rows({"events":events},"candidate",[1,4],[1.,3.],candidate_axis="started")
    assert hits[0]["hit_at"]==1 and hits[1]["censored"] and hits[1]["capped_effort"]==4
    fixed,_=budget_rows({"events":events},"time",[.01,.04,.1],[1.])
    assert [r["best_cost"] for r in fixed]==[None,10.,9.8]
    rows=[dict(instance=i,anchor=a,mode=m,x=v) for i,a,x in ((0,0,3),(0,1,1),(1,0,-1))
          for m,v in (("full_geometry",x),("isotropic",0))]
    assert paired(rows,"x")["estimate"]==.5
