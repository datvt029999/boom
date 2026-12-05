import torch


@torch.inference_mode()
def shape_bank(model,data,run,checkpoint_hash):
    model.eval()
    shapes = []
    for i in range(len(data)):
        d = data.d[i:i+1]
        h,c = model.I(data.x[i:i+1],d)
        tours = torch.from_numpy(data.arrays["anchors"][i:i+1]).long()
        z = model.normalize(model.encode_raw(h,d,tours))
        cov = model.metric_covariance(model.M(c[:,None].expand(-1,8,-1),z),model.scale.snapshot())
        normalized = 32*cov/cov.diagonal(dim1=-2,dim2=-1).sum(-1)[...,None,None]
        shapes.append(normalized[0])
    bank = torch.cat(shapes)
    result = dict(global_chol=torch.linalg.cholesky(bank.mean(0)),train_chols=torch.linalg.cholesky(bank),
                  checkpoint_sha256=checkpoint_hash,count=len(bank),source="all training anchors, instance-major")
    run.checkpoint("shape_bank",result)
    run.json("shape_bank_metadata",{k:v for k,v in result.items() if not torch.is_tensor(v)})
    return result


def control_args(bank,instance,seed):
    idx = (instance*137+seed)%len(bank["train_chols"])
    return dict(global_chol=bank["global_chol"],wrong_chol=bank["train_chols"][idx])
