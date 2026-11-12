"""Caption grounding losses using only mismatched training video/caption pairs.

Same-video intervals and identical tokenized captions are never used as
negatives. Detaching the negative video representation prevents this auxiliary
loss from making an unrelated video's encoder representation deliberately bad.
The decoder still learns to assign lower likelihood to a mismatched caption.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F


def caption_nll(logits: Tensor, targets: Tensor, pad_id: int) -> Tensor:
    """Return mean non-padding next-token NLL separately for each caption.

    Computing cross entropy in float32 keeps this loss stable under autocast.
    An all-padding caption returns differentiable finite zero; ordinary caption
    training should still supply at least one non-padding target, usually EOS.
    """
    if logits.ndim != 3 or targets.ndim != 2 or logits.shape[:2] != targets.shape:
        raise ValueError('Expected logits [B,L,V] and matching targets [B,L].')
    if logits.shape[-1] < 1:
        raise ValueError('Caption vocabulary must be nonempty.')
    if logits.shape[0] == 0 or logits.shape[1] == 0:
        return logits.float().sum(dim=(1, 2)) * 0.0
    valid = targets.ne(pad_id)
    token_losses = F.cross_entropy(
        logits.float().transpose(1, 2), targets, ignore_index=pad_id,
        reduction='none',
    )
    return (token_losses * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1)


def negative_video_indices(sample_ids: Sequence[str], tokens: Tensor) -> tuple[Tensor, Tensor]:
    """Choose the first cyclic candidate with another video and another caption.

    The deterministic choice is independent for each row; this is not required
    to be a one-to-one permutation. An invalid row retains its own index and is
    explicitly masked out by the grounding loss. Identical means equality of
    the entire supplied, consistently padded token sequence.
    """
    if tokens.ndim != 2 or len(sample_ids) != tokens.shape[0]:
        raise ValueError('Supply one parent sample ID per token-sequence row.')
    batch = tokens.shape[0]
    # Batch sizes are small, so compare captions on CPU once instead of issuing
    # a device synchronization for every cyclic candidate during GPU training.
    sequence_values = tokens.detach().cpu().tolist()
    index_values = list(range(batch))
    valid_values = [False] * batch
    for row in range(batch):
        for offset in range(1, batch):
            candidate = (row + offset) % batch
            if (sample_ids[candidate] != sample_ids[row]
                    and sequence_values[candidate] != sequence_values[row]):
                index_values[row] = candidate
                valid_values[row] = True
                break
    return (torch.tensor(index_values, dtype=torch.long, device=tokens.device),
            torch.tensor(valid_values, dtype=torch.bool, device=tokens.device))


def mismatch_caption_loss(
    model,
    encoded: dict[str, Any],
    inputs: Tensor,
    targets: Tensor,
    sample_ids: Sequence[str],
    pad_id: int,
    margin: float = 0.2,
    correct_logits: Tensor | None = None,
) -> tuple[Tensor, dict[str, float | int]]:
    """Encourage the caption to fit its own video better than a wrong video.

    The margin is in mean token-NLL nats. Every batch-shaped encoded tensor,
    including pooled visual context and feature grids, follows the same chosen
    video indices. Negative encoded tensors are detached; decoder parameters
    remain differentiable through both correct and mismatched caption passes.
    """
    if inputs.ndim != 2 or targets.ndim != 2 or inputs.shape != targets.shape:
        raise ValueError('Caption inputs and targets must have the same [B,L] shape.')
    if not math.isfinite(float(margin)) or margin < 0:
        raise ValueError('Grounding margin must be finite and nonnegative.')
    indices, valid = negative_video_indices(sample_ids, targets)
    attention_mask = inputs.ne(pad_id)
    if correct_logits is None:
        correct_logits = model.caption_logits(encoded, inputs, attention_mask=attention_mask)
    correct = caption_nll(correct_logits, targets, pad_id)
    # Empty targets provide no semantic comparison, even when their padded
    # sequence differs from a valid caption in another video.
    valid = valid & targets.ne(pad_id).any(dim=-1)
    valid_count = int(valid.sum().item())
    diagnostics: dict[str, float | int] = {
        'grounding_valid_pairs': valid_count,
        'grounding_total_captions': int(targets.shape[0]),
        'grounding_margin': float(margin),
        'grounding_correct_nll': 0.0,
        'grounding_wrong_nll': 0.0,
        'grounding_wrong_minus_correct_nll': 0.0,
        'grounding_fraction_correct_better': 0.0,
        'grounding_fraction_margin_satisfied': 0.0,
        'grounding_loss': 0.0,
    }
    if valid_count == 0:
        return correct_logits.float().sum() * 0.0, diagnostics
    batch = targets.shape[0]
    wrong_encoded = {}
    for key, value in encoded.items():
        if isinstance(value, Tensor):
            detached = value.detach()
            wrong_encoded[key] = (
                detached.index_select(0, indices.to(detached.device))
                if detached.ndim > 0 and detached.shape[0] == batch else detached
            )
        else:
            wrong_encoded[key] = value
    wrong_logits = model.caption_logits(wrong_encoded, inputs, attention_mask=attention_mask)
    wrong = caption_nll(wrong_logits, targets, pad_id)
    gap = wrong[valid] - correct[valid]
    hinge = F.relu(float(margin) - gap).mean()
    diagnostics.update({
        'grounding_correct_nll': float(correct[valid].detach().mean()),
        'grounding_wrong_nll': float(wrong[valid].detach().mean()),
        'grounding_wrong_minus_correct_nll': float(gap.detach().mean()),
        'grounding_fraction_correct_better': float((gap.detach() > 0).float().mean()),
        'grounding_fraction_margin_satisfied': float((gap.detach() >= margin).float().mean()),
        'grounding_loss': float(hinge.detach()),
    })
    return hinge, diagnostics
