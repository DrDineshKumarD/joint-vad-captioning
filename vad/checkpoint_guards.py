"""Prevent base-model inference from discarding saved fusion-mask behavior."""
from __future__ import annotations


def require_unmasked_base_checkpoint(checkpoint: dict, entrypoint: str) -> None:
    """Reject every explicit mask, including a full mask or a malformed value.

    Fusion masks are configuration values rather than state-dict buffers, so a
    strict base-model state load cannot detect that it is ignoring them.
    """
    model_config = checkpoint.get('config', {}).get('model', {})
    if 'fusion_mask' in model_config:
        raise ValueError(
            f'{entrypoint} uses the base JointVADModel and cannot load a checkpoint '
            'with model.fusion_mask. Use a mask-aware fusion study inference entry '
            'point; verification overrides cannot bypass this requirement.')
