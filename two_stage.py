"""Controlled TSP training. Stage two sees only cached float32 contexts and normalized latents."""
import copy
import hashlib
import logging
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm

from artifacts import file_hash
from evaluation.representation import representation
from losses.geometry import kl_gaussian, shape_target
from losses.reconstruction import balanced_edge_bce
from models.model import ElasticCO

LOG = logging.getLogger(__name__)


def weights_hash(model, prefixes):
    """Fingerprint named parameters and buffers, including shapes and dtype."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if name.split(".")[0] in prefixes:
            buf = value.detach().cpu().contiguous().numpy()
            digest.update(repr((name, buf.shape, str(buf.dtype))).encode())
            digest.update(buf.tobytes())
    return digest.hexdigest()


def rec_loss(model, batch, update):
    """Reconstruct valid anchor/neighbor tours [B,A,R,N] from shared features [B,N,F]."""
    tours, valid = batch["rec"], batch["rec_ok"]
    scores, _, _, raw = model(batch["x"], batch["d"], tours.flatten(1,2), return_encoding=True)
    if update:
        model.normalizer.update_and_snapshot(raw[valid.flatten(1,2)])
    return balanced_edge_bce(scores.unflatten(1, tours.shape[1:3]), tours, valid)


@torch.no_grad()
def build_cache(model, data, cfg, deadline):
    """Encode valid neighbors only, returning A rows of context [C], z [d] and teacher [d,d]."""
    model.eval()
    result = []
    tc = cfg["training"]
    for i in tqdm(range(len(data)), desc="Cache frozen latents", disable=None):
        if perf_counter() >= deadline:
            raise TimeoutError("latent cache deadline")
        d = data.d[i:i+1]
        h,c = model.I(data.x[i:i+1],d)
        arrays = data.arrays
        anchor = torch.from_numpy(arrays["anchors"][i]).long()
        tours = torch.from_numpy(arrays["neighbors"][i]).long()
        valid = torch.from_numpy(arrays["neighbor_valid"][i])
        z = model.normalize(model.encode_raw(h,d,anchor[None])[0])
        nb = z.new_zeros(*valid.shape, model.latent_dim)
        if valid.any():
            # A packed tour axis reuses H and D for every neighbor of this instance.
            encoded = [model.encode_raw(h,d,t[None])[0] for t in tours[valid].split(tc["neighbor_chunk_size"])]
            nb[valid] = model.normalize(torch.cat(encoded))
        target, ok, stats = shape_target(z, nb, torch.from_numpy(arrays["anchor_cost"][i]),
                torch.from_numpy(arrays["neighbor_cost"][i]),valid,tc["shrinkage"])
        result.append(dict(context=c.expand(len(z),-1),z_anchor=z,target_shape=target,geo_valid=ok,
                 instance_id=torch.full((len(z),),i),anchor_id=torch.arange(len(z)),**stats))
    return {key:torch.cat([row[key] for row in result]) for key in result[0]}


def fit(cfg, run, data, manifest, deadline, *, state=None, start=None, oracle_callback=None):
    """Train the two optimizers sequentially. Both phases share the pool-generation deadline.

    Checkpoints contain deterministic batch cursors, optimizer state and best validation weights.
    Resume builds a fresh run and verifies cache bytes and representation/pool provenance.
    """
    tc = cfg["training"]
    seed = cfg["experiment"]["seed"]
    model = ElasticCO(cfg["model"])
    start = perf_counter() if start is None else start
    previous_time = state["elapsed_s"] if state else 0.
    stage = state["stage"] if state else "representation"
    if state and (state["config"]!=cfg or state["dataset_manifest"]!=manifest):
        raise ValueError("checkpoint config or pools differ")
    rep_steps = state["rep_steps"] if state else 0
    geo_steps = state["geo_steps"] if state else 0
    if state:
        model.load_state_dict(state["model"])
        torch.set_rng_state(state["rng"])
    rep_path = state.get("representation_path") if state else None
    cache_files = state.get("cache_files",{}) if state else {}
    best_loss = state["best_loss"] if state else float("inf")
    best_weights = state["best_weights"] if state else None
    best_step = state["best_step"] if state else 0
    pending_rep_val = state.get("pending_rep_val",False) if state else False
    pending_geo_val = state.get("pending_geo_val",False) if state else False
    optim = None

    def save(name):
        run.checkpoint(name,dict(stage=stage,config=cfg,dataset_manifest=manifest,
            rep_steps=rep_steps,geo_steps=geo_steps,model=model.state_dict(),best_loss=best_loss,
            best_weights=best_weights,best_step=best_step,optimizer=optim.state_dict() if optim else None,
            rng=torch.get_rng_state(),elapsed_s=previous_time+perf_counter()-start,
            representation_path=rep_path,cache_files=cache_files,pending_rep_val=pending_rep_val,pending_geo_val=pending_geo_val))

    def optimizer(params):
        return torch.optim.AdamW(params,lr=tc["lr"] if stage=="representation" else tc["geometry_lr"],
                                 betas=tuple(tc["betas"]),eps=tc["eps"],weight_decay=tc["weight_decay"])

    def step_loss(loss, params):
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite training loss")
        optim.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params,tc["grad_clip"],error_if_nonfinite=True)
        optim.step()
        return float(norm)

    run.json("param_counts",model.counts())
    def remaining():
        if perf_counter()>=deadline:
            raise TimeoutError(f"{stage} deadline")
    try:
        if stage=="representation":
            model.M.requires_grad_(False)
            params = [p for p in model.parameters() if p.requires_grad]
            optim = optimizer(params)
            if state:
                optim.load_state_dict(state["optimizer"])
            batches = math.ceil(len(data["train"])/tc["batch_size"])
            LOG.info("Training started: stage=representation max_updates=%d",tc["representation_updates"])
            with tqdm(total=tc["representation_updates"],initial=rep_steps,desc="Representation updates",disable=None) as bar:
                while rep_steps<tc["representation_updates"] or pending_rep_val:
                    epoch, offset = divmod(rep_steps,batches)
                    if pending_rep_val:
                        epoch = (rep_steps-1)//batches
                    model.train()
                    for j,batch in enumerate(data["train"].batches(seed,epoch,tc["batch_size"],True)):
                        if pending_rep_val:
                            break
                        if j<offset:
                            continue
                        remaining()
                        loss = rec_loss(model,batch,True)
                        norm = step_loss(loss,params)
                        rep_steps += 1
                        pending_rep_val = rep_steps % batches == 0 or rep_steps == tc["representation_updates"]
                        bar.update()
                        run.log("train",dict(stage=stage,step=rep_steps,bce=loss.item(),grad_norm=norm))
                        if rep_steps==tc["representation_updates"]:
                            break
                    pending_rep_val = True
                    model.eval()
                    total = count = 0
                    with torch.no_grad():
                        for b in data["val"].batches(seed,0,tc["batch_size"],False):
                            remaining()
                            weight = int(b["rec_ok"].sum())
                            total += rec_loss(model,b,False).item()*weight
                            count += weight
                    val = total/count
                    run.csv("val_representation",dict(epoch=epoch+1,step=rep_steps,bce=val))
                    LOG.info("Completed representation epoch %d at step %d, validation BCE %.6f",epoch+1,rep_steps,val)
                    if val<best_loss:
                        best_loss,best_step,best_weights = val,rep_steps,copy.deepcopy(model.state_dict())
                    pending_rep_val = False
                    save("last")
            model.load_state_dict(best_weights)
            run.checkpoint("representation",dict(model=model.state_dict(),config=cfg,dataset_manifest=manifest,
                selected_update=best_step,selection="min validation reconstruction BCE",val_bce=best_loss))
            rep_path = str(run.file("representation","pt"))
            stage, optim = "cache", None
            best_weights,best_loss,best_step = None,float("inf"),0
        model.eval().requires_grad_(False)
        frozen = weights_hash(model,{"I","E","D","normalizer","scale"})
        rep_ck = torch.load(rep_path,map_location="cpu",weights_only=False)
        if any(not torch.equal(v,rep_ck["model"][k]) for k,v in model.state_dict().items() if k.split(".")[0]!="M"):
            raise ValueError("representation checkpoint differs from frozen weights")
        rep_hash = file_hash(rep_path)
        if stage=="cache":
            remaining()
            gate = representation(model,data["val"],run,"selected",perturb=False)
            gate["representation_sha256"] = rep_hash
            run.json("representation_gate",gate)
            LOG.info("Representation gate %s: delta F1 %.5f, BCE reduction %.5f",gate["status"],
                     gate["mean_f1_delta"],gate["mean_bce_reduction"])
            if gate["status"]!="passed":
                save("last")
                return model,gate["status"]
        caches = {}
        for split in ("train","val"):
            meta = dict(split=split,pool=manifest["splits"][split]["sha256"],representation=rep_hash,
                        normalizer=weights_hash(model,{"normalizer"}),formula="trace-d-second-moment-v1",
                        latent_dim=model.latent_dim,shrinkage=tc["shrinkage"],tol=cfg["problem"]["improve_tol"])
            if split in cache_files:
                path,digest = cache_files[split]
                if file_hash(path)!=digest:
                    raise ValueError("stale cache fingerprint")
                payload = torch.load(path,map_location="cpu",weights_only=False)
                if payload["metadata"]!=meta:
                    raise ValueError("stale cache provenance")
                caches[split] = payload["rows"]
            else:
                rows = build_cache(model,data[split],cfg,deadline)
                run.checkpoint(split+"_latents",dict(metadata=meta,rows=rows))
                path = run.file(split+"_latents","pt")
                cache_files[split] = (str(path),file_hash(path))
                caches[split] = rows
                run.json(split+"_cache_manifest",dict(**meta,sha256=cache_files[split][1],
                         rows=len(rows["geo_valid"]),valid=int(rows["geo_valid"].sum()),
                         by_anchor=rows["geo_valid"].view(len(data[split]),-1).float().mean(0).tolist()))
        if stage=="cache" and oracle_callback:
            remaining()
            oracle_callback(model)
        stage = "geometry"
        model.M.train().requires_grad_(True)
        params = list(model.M.parameters())
        optim = optimizer(params)
        if state and state["stage"]=="geometry" and state["optimizer"]:
            optim.load_state_dict(state["optimizer"])
        ids = {k:v["geo_valid"].nonzero().flatten() for k,v in caches.items()}
        if any(not len(i) for i in ids.values()):
            save("last")
            return model,"no_valid_geometry"
        train_rows,val_rows = caches["train"],caches["val"]
        size = tc["geometry_batch_size"]
        batches = math.ceil(len(ids["train"])/size)
        def validate_geometry():
            """Evaluate all valid frozen validation targets before recording the best metric weights."""
            nonlocal best_loss,best_step,best_weights,pending_geo_val
            with torch.no_grad():
                idx = ids["val"]
                c,z,t = [val_rows[k][idx] for k in ("context","z_anchor","target_shape")]
                pred = model.M.shape(c,z)
                ok = val_rows["geo_valid"][idx]
                val = kl_gaussian(t,pred,ok).item()
                eye = torch.eye(model.latent_dim).expand_as(t)
                eig = torch.linalg.eigvalsh(pred[:size])
                teig = torch.linalg.eigvalsh(t[:size])
                p = eig/eig.sum(-1,keepdim=True)
                run.csv("val_geometry",dict(step=geo_steps,kl=val,iso_kl=kl_gaussian(t,eye,ok).item(),
                    pred_min=eig.min().item(),pred_max=eig.max().item(),target_min=teig.min().item(),
                    target_max=teig.max().item(),condition=(eig[:,-1]/eig[:,0]).max().item(),
                    rank=(-(p*p.log()).sum(-1)).exp().mean().item(),
                    U_norm=model.M(c[:size],z[:size])[2].flatten(1).norm(dim=1).mean().item(),
                    trace_error=(eig.sum(-1)-model.latent_dim).abs().max().item()))
            LOG.info("Completed geometry epoch %d at step %d, validation KL %.6f",math.ceil(geo_steps/batches),geo_steps,val)
            if val<best_loss:
                best_step,best_loss,best_weights = geo_steps,val,copy.deepcopy(model.M.state_dict())
            pending_geo_val = False
            save("last")

        if pending_geo_val:
            validate_geometry()
        LOG.info("Training started: stage=geometry max_updates=%d, valid train anchors=%d",tc["geometry_updates"],len(ids["train"]))
        for update in tqdm(range(geo_steps,tc["geometry_updates"]),desc="Geometry updates",disable=None):
            remaining()
            epoch,offset = divmod(update,batches)
            order = np.random.default_rng([seed,661,epoch]).permutation(len(ids["train"]))
            idx = ids["train"][order[offset*size:(offset+1)*size]]
            pred = model.M.shape(train_rows["context"][idx],train_rows["z_anchor"][idx])
            loss = kl_gaussian(train_rows["target_shape"][idx],pred,train_rows["geo_valid"][idx])
            norm = step_loss(loss,params)
            geo_steps += 1
            pending_geo_val = geo_steps%batches==0 or geo_steps==tc["geometry_updates"]
            run.log("train",dict(stage=stage,step=geo_steps,kl=loss.item(),grad_norm=norm))
            if pending_geo_val:
                validate_geometry()
        model.M.load_state_dict(best_weights)
        assert frozen==weights_hash(model,{"I","E","D","normalizer","scale"})
        run.checkpoint("best_val",dict(model=model.state_dict(),config=cfg,dataset_manifest=manifest,
            stage="inference",representation_path=rep_path,representation_sha256=rep_hash,frozen_hash=frozen,
            rep_steps=rep_steps,geo_steps=geo_steps,selected_update=best_step,val_kl=best_loss))
        return model.eval(),"completed"
    except (TimeoutError,KeyboardInterrupt):
        save("last")
        raise
