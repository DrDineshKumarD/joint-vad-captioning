"""One TEVAD training update; pending full model/GPU and independent validation."""
import torch

def _finite(obj):
    if torch.is_tensor(obj): return bool(torch.isfinite(obj).all()) if obj.is_floating_point() else True
    if isinstance(obj,dict): return all(_finite(v) for v in obj.values())
    if isinstance(obj,(list,tuple)): return all(_finite(v) for v in obj)
    return True

def train_update(model,optimizer,normal,anomaly,device):
    for batch,label in ((normal,0),(anomaly,1)):
        v,t,y=batch
        if v.shape!=(32,10,32,2048) or t.shape!=(32,10,32,768) or y.shape!=(32,): raise ValueError('incorrect batch geometry')
        if v.dtype!=torch.float32 or t.dtype!=torch.float32 or y.dtype!=torch.float32 or not bool((y==label).all()): raise ValueError('incorrect labels or precision')
        if not _finite((v,t,y)): raise ValueError('non-finite input')
    if not model.training: raise ValueError('training mode required')
    visual=torch.cat((normal[0],anomaly[0]),dim=0).to(device)
    text=torch.cat((normal[1],anomaly[1]),dim=0).to(device)
    labels=torch.cat((normal[2],anomaly[2]),dim=0).to(device)
    optimizer.zero_grad(set_to_none=True)
    output=model(visual,text)
    abnormal,normal_score,features_a,features_n=output[:4]
    scores=output[6].reshape(64*32,-1).squeeze(); abnormal_scores=scores[32*32:]
    classification=torch.nn.functional.binary_cross_entropy(torch.cat((normal_score,abnormal),dim=0).squeeze(),labels)
    magnitude=((torch.abs(100-torch.norm(features_a.mean(dim=1),p=2,dim=1))+torch.norm(features_n.mean(dim=1),p=2,dim=1))**2).mean()
    sparse=0.008*torch.mean(torch.norm(abnormal_scores,dim=0))
    shifted=torch.cat((abnormal_scores[1:],abnormal_scores[-1:]))
    smooth=0.0008*torch.sum((shifted-abnormal_scores)**2)
    loss=classification+0.0001*magnitude+sparse+smooth
    if not _finite((loss,classification,magnitude,sparse,smooth)): raise RuntimeError('non-finite loss')
    loss.backward()
    if any(p.grad is None or not _finite(p.grad) for p in model.parameters() if p.requires_grad): raise RuntimeError('missing or non-finite gradient')
    optimizer.step()
    if not _finite(model.state_dict()) or not _finite(optimizer.state_dict()): raise RuntimeError('non-finite state after update; stop without checkpoint')
    return {'loss':float(loss.detach()),'classification':float(classification.detach()),'magnitude':float(magnitude.detach()),'sparsity':float(sparse.detach()),'smoothness':float(smooth.detach())}
