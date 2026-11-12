"""Strict, mask-aware loading of fixed terminal study checkpoints.

This module reads training provenance, not evaluation labels. It never constructs
an optimizer, downloads weights, or replaces a saved fusion mask.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import torch

from .ablation_model import FusionAblationModel, checked_fusion_mask
from .tokenizer import WordTokenizer
from .utils import fingerprint


SEEDS = (42, 43, 44)
MASKS = {
    "B": {"semantic": False, "reconstruction": True},
    "D": {"semantic": True, "reconstruction": True},
}
INFERENCE_SOURCES = (
    "vad/model.py", "vad/ablation_model.py", "vad/data.py",
    "vad/tokenizer.py", "vad/utils.py",
)
UNLIMITED = {
    "max_optimizer_windows_per_epoch": None,
    "max_validation_batches": None,
}


def effective_config(config: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(config)
    if result.get("execution_limits", UNLIMITED) != UNLIMITED:
        raise ValueError("Partial training/validation checkpoints are not accepted.")
    result["execution_limits"] = dict(UNLIMITED)
    return result


def validate_frozen_checkpoint(
    checkpoint: dict[str, Any], config: dict[str, Any], *, seed: int,
    variant: str, provenance: dict[str, Any], parent_sha256: str,
    split_sha256: str, tokenizer: dict[str, Any],
) -> dict[str, Any]:
    """Validate terminal weights against the locked task and run provenance."""
    if type(seed) is not int or seed not in SEEDS or variant not in MASKS:
        raise ValueError("Only B/D seeds 42, 43 and 44 are supported.")
    expected = effective_config(config)
    model_options = expected.get("model", {})
    mask = checked_fusion_mask(model_options.get("fusion_mask"))
    if ("fusion_mask" not in model_options or mask != MASKS[variant]
            or expected.get("purpose") != "fusion_study"
            or expected.get("seed") != seed
            or model_options.get("semantic_enabled") is not True):
        raise ValueError("The task configuration has an unexpected purpose, seed or mask.")
    if (expected.get("training", {}).get("epochs")
            != {"reconstruction": 1, "caption": 8, "joint": 10}
            or any(value is not None for value in
                   expected.get("training", {}).get("steps_per_epoch", {}).values())):
        raise ValueError("Expected the complete locked ten-epoch training schedule.")
    if (checkpoint.get("format_version") != 1
            or checkpoint.get("purpose") != "fusion_study"
            or checkpoint.get("stage") != "joint"
            or checkpoint.get("epoch_completed") != 10
            or checkpoint.get("global_step") != 1590
            or checkpoint.get("completed_stages", {}).get("joint") != 10
            or checkpoint.get("config") != expected
            or checkpoint.get("config_sha256") != fingerprint(expected)
            or checkpoint.get("split_package_sha256") != split_sha256):
        raise ValueError("Expected the matching fixed epoch-10/1590-update checkpoint.")
    if (provenance.get("purpose") != "fusion_study"
            or provenance.get("seed") != seed
            or provenance.get("configuration") != expected
            or provenance.get("config_sha256") != fingerprint(expected)
            or provenance.get("split_package_sha256") != split_sha256
            or provenance.get("parent_checkpoint_sha256") != parent_sha256
            or provenance.get("partial_training") is not False
            or provenance.get("partial_validation") is not False):
        raise ValueError("Checkpoint and completed-run provenance disagree.")
    for name in ("test_reference_targets_parsed", "test_targets_used_in_optimization",
                 "human_caption_input_to_detector", "frame_level_ground_truth_parsed"):
        if provenance.get(name) is not False:
            raise ValueError("The source run does not satisfy the target-isolation protocol.")
    if checkpoint.get("tokenizer") != tokenizer:
        raise ValueError("Checkpoint and archived training-only vocabulary disagree.")
    vocabulary = tokenizer.get("vocabulary", [])
    WordTokenizer(vocabulary, tokenizer.get("fit_metadata"))
    if tokenizer.get("fit_metadata", {}).get("fit_split") != "train":
        raise ValueError("The vocabulary must have training-only provenance.")
    if not isinstance(checkpoint.get("model"), dict) or not checkpoint["model"]:
        raise ValueError("Checkpoint model tensors are missing.")
    return {
        "seed": seed, "variant": variant, "fusion_mask": mask,
        "epoch": 10, "global_step": 1590,
        "config_sha256": fingerprint(expected),
        "parent_checkpoint_sha256": parent_sha256,
        "source_split_package_sha256": split_sha256,
        "vocabulary_size": len(vocabulary),
    }


def instantiate_frozen_model(checkpoint: dict[str, Any], device: torch.device):
    """Use the saved mask and model tensors; no optimizer state is restored."""
    config = copy.deepcopy(checkpoint["config"]["model"])
    if "fusion_mask" not in config:
        raise ValueError("A saved fusion mask is required for study inference.")
    checked_fusion_mask(config["fusion_mask"])
    config["weights"] = "none"
    vocabulary = checkpoint["tokenizer"]["vocabulary"]
    tokenizer = WordTokenizer(vocabulary, checkpoint["tokenizer"].get("fit_metadata"))
    model = FusionAblationModel(config, tokenizer.vocab_size,
                               tokenizer.pad_id, tokenizer.bos_id, tokenizer.eos_id)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval().requires_grad_(False)


def frozen_model_hash(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        raw = value.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
        digest.update(raw.numpy().tobytes())
    return digest.hexdigest()


def aggregate_validation_windows(records, windows):
    """Aggregate target-free window probabilities with complete native coverage."""
    from .frame_scoring import overlap_mean_scores

    expected = {record["sample_id"] for record in records}
    if len(expected) != len(records) or set(windows) != expected:
        raise ValueError("Prediction sequence IDs must exactly match validation inputs.")
    predictions, coverage = [], {}
    for record in records:
        sample_id = record["sample_id"]
        values = windows[sample_id]
        if not values:
            raise ValueError("A validation sequence has no window predictions.")
        indices = torch.stack([item["indices"] for item in values])
        valid = torch.stack([item["valid"] for item in values])
        fused, count = overlap_mean_scores(record["frame_count"], indices, valid,
                                           [float(item["fused"]) for item in values])
        visual, _ = overlap_mean_scores(record["frame_count"], indices, valid,
                                        [float(item["visual"]) for item in values])
        coverage[sample_id] = {
            "frames": record["frame_count"], "windows": len(values),
            "minimum_windows_per_frame": int(count.min()),
            "maximum_windows_per_frame": int(count.max()),
        }
        predictions.extend({
            "sample_id": sample_id, "frame_index": index + 1,
            "anomaly_score": float(score), "visual_only_score": float(visual[index]),
            "windows_covering_frame": int(count[index]),
        } for index, score in enumerate(fused))
    return predictions, coverage
