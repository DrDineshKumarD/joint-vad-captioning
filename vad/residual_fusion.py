"""Small, matched residual heads for an isolated frozen-feature pilot.

The module owns no encoder or base detector. Every supplied cached value is
detached, and the zero-initialized residual preserves the frozen base logits at
initialization. Arm configuration must travel with any saved state dict: the
parameter shapes intentionally do not identify an arm.
"""
from __future__ import annotations

import copy
from typing import Any

import torch
from torch import Tensor, nn


_ARM_MASKS = {
    'V': {'semantic': False, 'learned_gate': True},
    'S': {'semantic': True, 'learned_gate': False},
    'G': {'semantic': True, 'learned_gate': True},
}


def residual_fusion_config(arm: str) -> dict[str, Any]:
    """Return the complete configuration for one of the three matched arms."""
    if not isinstance(arm, str) or arm not in _ARM_MASKS:
        raise ValueError('Residual fusion arm must be V, S, or G.')
    return {
        'schema_version': 1,
        'arm': arm,
        'feature_dim': 256,
        'residual_hidden_dim': 128,
        'gate_hidden_dim': 32,
        'gate_initial_bias': -2.0,
        'gate_mode': ('learned' if _ARM_MASKS[arm]['learned_gate']
                      else 'fixed_initial_scale'),
        'fusion_mask': dict(_ARM_MASKS[arm]),
    }


def checked_residual_fusion_config(value: Any) -> dict[str, Any]:
    """Reject implicit masks or architecture changes in this bounded pilot."""
    if not isinstance(value, dict):
        raise ValueError('Residual fusion config must be a dictionary.')
    expected = residual_fusion_config(value.get('arm'))
    if set(value) != set(expected):
        raise ValueError('Residual fusion config must contain the complete fixed pilot configuration.')
    for key in ('schema_version', 'feature_dim', 'residual_hidden_dim', 'gate_hidden_dim'):
        if type(value[key]) is not int or value[key] != expected[key]:
            raise ValueError(f'Unsupported residual fusion {key}.')
    bias = value['gate_initial_bias']
    if type(bias) not in (int, float) or bias != expected['gate_initial_bias']:
        raise ValueError('Residual fusion gate_initial_bias must be -2.0.')
    if value['gate_mode'] != expected['gate_mode']:
        raise ValueError('Residual fusion gate_mode does not match the declared arm.')
    mask = value['fusion_mask']
    if (not isinstance(mask, dict) or set(mask) != set(expected['fusion_mask'])
            or any(type(item) is not bool for item in mask.values())
            or mask != expected['fusion_mask']):
        raise ValueError('Residual fusion mask does not match the declared arm.')
    return copy.deepcopy(expected)


class ResidualFusionHead(nn.Module):
    """Add a learned correction to immutable cached base per-clip logits.

    V masks semantic inputs and uses the learned gate. S includes semantics and
    computes the gate but fixes its effective value to sigmoid(-2), matching G's
    initial scale and first-update residual gradients. G includes semantics and
    uses the learned gate. All arms have identical parameter names and shapes;
    they differ in their active computation, not in the architecture dimensions.
    There is no dropout. Callers must initialize all matched arms from the same
    state dict (or the same reset random seed).
    """

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self._config = checked_residual_fusion_config(config)
        input_dim = 2 * self._config['feature_dim'] + 1
        self.residual = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, self._config['residual_hidden_dim']),
            nn.GELU(),
            nn.Linear(self._config['residual_hidden_dim'], 1),
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, self._config['gate_hidden_dim']),
            nn.GELU(),
            nn.Linear(self._config['gate_hidden_dim'], 1),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, self._config['gate_initial_bias'])

    @property
    def config(self) -> dict[str, Any]:
        """A defensive copy suitable for saving beside ``state_dict``."""
        return copy.deepcopy(self._config)

    def _checked_inputs(
        self, base_logits: Tensor, pooled_visual: Tensor,
        semantic_features: Tensor, reconstruction_error: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        values = {
            'base_logits': base_logits,
            'pooled_visual': pooled_visual,
            'semantic_features': semantic_features,
            'reconstruction_error': reconstruction_error,
        }
        for name, value in values.items():
            if not isinstance(value, Tensor) or not value.is_floating_point():
                raise ValueError(f'{name} must be a floating-point tensor.')
            if value.numel() == 0 or not bool(torch.isfinite(value.detach()).all()):
                raise ValueError(f'{name} must be nonempty and finite.')
        feature_dim = self._config['feature_dim']
        if pooled_visual.ndim < 2 or pooled_visual.shape[-1] != feature_dim:
            raise ValueError('pooled_visual must have shape (..., 256) with at least one batch dimension.')
        if semantic_features.shape != pooled_visual.shape:
            raise ValueError('semantic_features must have the same shape as pooled_visual.')
        scalar_shape = pooled_visual.shape[:-1]
        if base_logits.shape != scalar_shape or reconstruction_error.shape != scalar_shape:
            raise ValueError('Base logits and reconstruction error must match the feature batch dimensions.')
        parameter = self.residual[0].weight
        for name, value in values.items():
            if value.dtype != parameter.dtype or value.device != parameter.device:
                raise ValueError(f'{name} must match the residual head dtype and device.')
        return tuple(value.detach() for value in values.values())

    def forward(
        self, base_logits: Tensor, pooled_visual: Tensor,
        semantic_features: Tensor, reconstruction_error: Tensor,
    ) -> dict[str, Tensor]:
        """Consume cached features only; no labels or caption references enter."""
        base, visual, semantic, reconstruction = self._checked_inputs(
            base_logits, pooled_visual, semantic_features, reconstruction_error)
        if not self._config['fusion_mask']['semantic']:
            semantic = torch.zeros_like(semantic)
        features = torch.cat((visual, semantic, reconstruction.unsqueeze(-1)), dim=-1)
        residual = self.residual(features).squeeze(-1)
        computed_gate = torch.sigmoid(self.gate(features).squeeze(-1))
        effective_gate = (computed_gate if self._config['fusion_mask']['learned_gate']
                          else torch.sigmoid(torch.full_like(
                              computed_gate, self._config['gate_initial_bias'])))
        correction = effective_gate * residual
        return {
            'fused_logits': base + correction,
            'base_logits': base,
            'residual': residual,
            'gate': effective_gate,
            'computed_gate': computed_gate,
            'correction': correction,
        }
