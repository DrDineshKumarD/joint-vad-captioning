"""Matched detector-input ablations without changing the archived base model.

All variants retain the encoder, language branch, reconstruction branch and
classifier dimensions. Only the semantic/reconstruction values supplied to the
fusion classifier are masked. Auxiliary caption and normal reconstruction losses
remain available through the inherited model interfaces.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from .model import JointVADModel


def checked_fusion_mask(value: Any = None) -> dict[str, bool]:
    if value is None:
        return {'semantic': True, 'reconstruction': True}
    if (not isinstance(value, dict) or set(value) != {'semantic', 'reconstruction'}
            or any(type(enabled) is not bool for enabled in value.values())):
        raise ValueError('fusion_mask must contain exactly boolean semantic and reconstruction fields.')
    return dict(value)


class FusionAblationModel(JointVADModel):
    """Use constant fusion-input masks in training and evaluation alike.

    The full default adds no parameters or buffers and preserves base state-dict
    compatibility. Even when semantic inputs are masked, their actual soft rollout
    is computed first so variants retain the same forward call count and RNG use.
    The returned ``semantic_features`` and ``reconstruction_error`` remain the
    actual diagnostic values; masking applies only at the fusion-head input.
    """

    def __init__(self, model_config: dict[str, Any], vocab_size: int,
                 pad_id: int = 0, bos_id: int = 1, eos_id: int = 2) -> None:
        mask = checked_fusion_mask(model_config.get('fusion_mask'))
        if model_config.get('semantic_enabled', True) is not True:
            raise ValueError('Fusion ablations require semantic_enabled=true in every variant.')
        super().__init__(model_config, vocab_size, pad_id, bos_id, eos_id)
        # A plain immutable-by-convention configuration value adds no state keys.
        self.fusion_mask = mask

    def _detection_from_reconstruction(
        self, encoded: dict[str, Tensor], reconstructed: dict[str, Tensor],
    ) -> dict[str, Tensor]:
        pooled_visual = encoded['pooled_visual']
        semantic_features = self._soft_semantic_rollout(encoded)
        reconstruction_error = reconstructed['error'].detach()
        head_semantic = (semantic_features if self.fusion_mask['semantic']
                         else torch.zeros_like(semantic_features))
        head_reconstruction = (reconstruction_error if self.fusion_mask['reconstruction']
                               else torch.zeros_like(reconstruction_error))
        fusion_inputs = torch.cat(
            (pooled_visual, head_semantic, head_reconstruction.unsqueeze(-1)), dim=-1)
        return {
            'fused_logits': self.fusion_classifier(fusion_inputs).squeeze(-1),
            'visual_logits': self.visual_classifier(pooled_visual).squeeze(-1),
            'reconstruction_error': reconstruction_error,
            'semantic_features': semantic_features,
        }
