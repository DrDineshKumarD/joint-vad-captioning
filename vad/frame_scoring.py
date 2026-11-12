"""Native-frame overlap aggregation independent of labels and FPS assumptions."""
import torch


def overlap_mean_scores(frame_count, frame_indices, valid_mask, clip_scores):
    """Map scalar window probabilities to every original frame, excluding padding."""
    raw_indices=torch.as_tensor(frame_indices)
    raw_mask=torch.as_tensor(valid_mask)
    if raw_indices.dtype not in (torch.uint8,torch.int8,torch.int16,torch.int32,torch.int64):
        raise ValueError('Original frame indices must be integers without rounding.')
    if raw_mask.dtype!=torch.bool:
        raise ValueError('Padding validity masks must be Boolean.')
    indices=raw_indices.detach().to(device='cpu',dtype=torch.long)
    mask=raw_mask.detach().to(device='cpu')
    scores=torch.as_tensor(clip_scores,dtype=torch.float64).detach().cpu()
    if isinstance(frame_count,bool) or not isinstance(frame_count,int) or frame_count < 1 or indices.ndim!=2 or mask.shape!=indices.shape or scores.shape!=(len(indices),):
        raise ValueError('Need frame_count>0, window index/mask matrices and one score per window.')
    if not torch.isfinite(scores).all() or ((scores<0)|(scores>1)).any():
        raise ValueError('Window probabilities must be finite and within [0,1].')
    if ((indices[mask]<1)|(indices[mask]>frame_count)).any():
        raise ValueError('Valid original frame index is out of bounds.')
    for row,valid in zip(indices,mask):
        if len(row[valid])!=len(row[valid].unique()):
            raise ValueError('A window must not count a valid frame more than once.')
    total=torch.zeros(frame_count,dtype=torch.float64)
    count=torch.zeros(frame_count,dtype=torch.long)
    expanded=scores[:,None].expand_as(indices)
    total.scatter_add_(0,indices[mask]-1,expanded[mask])
    count.scatter_add_(0,indices[mask]-1,torch.ones_like(indices[mask]))
    if (count==0).any():
        raise ValueError('At least one source frame has no prediction coverage.')
    return total/count,count
