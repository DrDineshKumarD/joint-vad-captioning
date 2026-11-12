#!/usr/bin/env python3
"""Execute the locked full-field pipeline on three normal Ped2 validation clips.

This target-free execution check never opens test inputs, annotations, reference
mappings, or restores an optimizer and never computes anomaly accuracy metrics.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from scripts.check_study_ped2_validation import (
    VALIDATION_IDS, audit_normal_validation_package, audit_study, check_model,
    now, read_json, verify_pins,
)
from vad.ped2_frame_data import Ped2FullFieldDataset
from vad.study_checkpoint import (
    frozen_model_hash, instantiate_frozen_model, validate_frozen_checkpoint,
)
from vad.utils import (
    amp_dtype, file_hash, load_checkpoint, seed_everything, select_device, write_json,
)


EXPECTED_SPATIAL = {
    "policy": "full_frame_letterbox", "output_size": [224, 224],
    "interpolation": "bilinear", "align_corners": False, "antialias": True,
    "rounding": "floor_dimension_times_scale_plus_half", "padding_value": 0.0,
    "padding_split": "floor_left_top_remainder_right_bottom",
}
EXPECTED_TEMPORAL = {
    "window_frames": 16, "stride_frames": 8, "native_fps": None,
    "tail_policy": "anchor_full_tail_repeat_last_only_if_short",
}
EXPECTED_INFERENCE = {
    "device": "cuda", "batch_size": 4, "num_workers": 2,
    "precision": "source_auto_autocast", "window_probability": "float32_sigmoid_fused_logit",
    "frame_aggregation": "float64_mean_of_valid_covering_window_probabilities",
}
EXPECTED_VALIDATION = {
    "clip_ids": ["Train003", "Train013", "Train014"], "clips": 3, "frames": 480, "windows": 58,
}


def validate_locked_config(config):
    """Fail on departures from the predeclared execution and source matrix."""
    expected = {
        "format_version": 1, "purpose": "ped2_strict_source_transfer_protocol",
        "protocol_id": "ped2-strict-transfer-20261020",
        "model_ids": [f"s{seed}-{variant}" for seed in (42, 43, 44) for variant in "BD"],
        "spatial": EXPECTED_SPATIAL, "temporal": EXPECTED_TEMPORAL,
        "inference": EXPECTED_INFERENCE, "validation": EXPECTED_VALIDATION,
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Configuration differs from the locked full-field validation protocol.")
    for name in ("package", "source_study_manifest", "source_study_status"):
        if not isinstance(config.get(name), str) or not Path(config[name]).is_absolute():
            raise ValueError("Locked source and package paths must be absolute.")
    return config


def audit_locked_config(config_path, protocol_path):
    config_path, protocol_path = Path(config_path).resolve(), Path(protocol_path).resolve()
    config = validate_locked_config(read_json(config_path))
    if not protocol_path.is_file() or not protocol_path.read_text().strip():
        raise ValueError("A nonempty final protocol must be locked before GPU execution.")
    return config, {str(path): file_hash(path) for path in (config_path, protocol_path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("Use a positive batch size and a nonnegative worker count.")
    output = args.output_directory.resolve()
    if output.exists():
        raise FileExistsError("Use a fresh output directory; existing artifacts are preserved.")
    started = time.monotonic()
    config, locked_pins = audit_locked_config(args.config, args.protocol)
    options = config["inference"]
    if (args.device != options["device"] or args.batch_size != options["batch_size"]
            or args.num_workers != options["num_workers"]):
        raise ValueError("CLI inference settings must equal the locked configuration.")
    models, pins = audit_study(config["source_study_manifest"], config["source_study_status"])
    if [item["model_id"] for item in models] != config["model_ids"]:
        raise ValueError("The six source checkpoints differ from the locked matrix.")
    rows, dataset, package_protocol, package_pins, frame_hashes = audit_normal_validation_package(config["package"])
    dataset = Ped2FullFieldDataset(rows, {"frames": 16, "size": 224}, 16, 8)
    pins.update(locked_pins)
    pins.update(package_pins)
    for relative in ("vad/frame_scoring.py", "vad/study_checkpoint.py", "vad/ped2_frame_data.py",
                     "scripts/check_study_ped2_validation.py", "scripts/check_ped2_locked_validation.py"):
        pins[str(ROOT / relative)] = file_hash(ROOT / relative)
    output.mkdir(parents=True, exist_ok=False)
    public_models = [{key: value for key, value in item.items()
                      if key not in ("config", "provenance", "tokenizer")} for item in models]
    plan = {
        "purpose": "locked_full_field_ped2_normal_validation_pipeline_check_only",
        "created_utc": now(), "models": public_models, "pinned_files": pins,
        "package": str(Path(config["package"]).resolve()),
        "configuration_file": str(args.config.resolve()), "protocol_file": str(args.protocol.resolve()),
        "configuration_sha256": file_hash(args.config), "protocol_sha256": file_hash(args.protocol),
        "spatial_policy": config["spatial"], "configuration": config, "validation_clip_ids": sorted(VALIDATION_IDS),
        "validation_frames": 480, "window_count": 58,
        "window_frames": 16, "stride_frames": 8, "native_fps": None,
        "aggregation": "mean of float32-sigmoid window probabilities covering each valid original frame",
        "source_sampling_distinction": "Target windows use contiguous native frames; source training used eight sparse two-second video clips.",
        "test_inputs_inferred": False, "test_annotation_values_read": False,
        "test_reference_files_opened": False, "hard_caption_generation_performed": False,
        "training_performed": False, "anomaly_metrics_computed": False,
        "thresholds_calibrated": False, "validation_raw_frame_sha256": frame_hashes,
    }
    write_json(output / "frozen_check_plan.json", plan)
    status_path = output / "status.json"
    write_json(status_path, {"status": "running", "started_utc": now(), "completed_models": []})
    reports = []
    try:
        device = select_device(args.device)
        for info in models:
            verify_pins(pins)
            path = Path(info["checkpoint"])
            if file_hash(path) != info["checkpoint_sha256"]:
                raise RuntimeError("A frozen terminal checkpoint changed before inference.")
            seed_everything(info["seed"])
            checkpoint = load_checkpoint(path)
            validate_frozen_checkpoint(
                checkpoint, info["config"], seed=info["seed"], variant=info["variant"],
                provenance=info["provenance"], parent_sha256=info["parent_checkpoint_sha256"],
                split_sha256=info["source_split_package_sha256"], tokenizer=info["tokenizer"],
            )
            model = instantiate_frozen_model(checkpoint, device)
            del checkpoint
            if (model.fusion_mask != info["fusion_mask"]
                    or sum(parameter.numel() for parameter in model.parameters()) != info["parameter_count"]):
                raise RuntimeError("Loaded model mask or parameter count differs from training provenance.")
            initial_hash = frozen_model_hash(model)
            dtype = amp_dtype(device, info["config"]["training"].get("precision", "auto"))
            loader_options = {"prefetch_factor": 2} if args.num_workers else {}
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=device.type == "cuda",
                                **loader_options)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            model_started = time.monotonic()
            predictions, coverage = check_model(model, loader, rows, device, dtype)
            if (len(predictions) != 480 or frozen_model_hash(model) != initial_hash
                    or file_hash(path) != info["checkpoint_sha256"]):
                raise RuntimeError("Validation coverage, model state or checkpoint changed.")
            verify_pins(pins)
            predictions_path = output / (info["model_id"] + ".predictions.jsonl")
            with predictions_path.open("x") as stream:
                for row in predictions:
                    stream.write(json.dumps({"model_id": info["model_id"], **row}, allow_nan=False) + "\n")
            report = {
                "model_id": info["model_id"], "seed": info["seed"], "variant": info["variant"],
                "passed": True, "fusion_mask": info["fusion_mask"],
                "checkpoint_sha256": info["checkpoint_sha256"],
                "model_state_sha256_before_and_after": initial_hash,
                "checkpoint_and_model_unchanged": True, "frames": 480, "windows": len(dataset),
                "source_autocast_dtype": str(dtype), "output_score_dtype_before_overlap_mean": "torch.float32",
                "overlap_mean_accumulation_dtype": "torch.float64", "spatial_policy": config["spatial"],
                "coverage": coverage, "predictions_file": str(predictions_path),
                "predictions_sha256": file_hash(predictions_path),
                "elapsed_seconds": time.monotonic() - model_started,
                "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            }
            write_json(output / (info["model_id"] + ".report.json"), report)
            reports.append(report)
            write_json(status_path, {"status": "running", "completed_models": [item["model_id"] for item in reports]})
            del model, loader
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        verify_pins(pins)
        verify_pins(frame_hashes)
        for info in models:
            if file_hash(info["checkpoint"]) != info["checkpoint_sha256"]:
                raise RuntimeError("A pinned checkpoint changed during the six-model check.")
        report = {
            "passed": True, "purpose": plan["purpose"], "completed_utc": now(),
            "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "models_checked": len(reports), "model_results": reports,
            "validation_clips": 3, "validation_frames_per_model": 480,
            "validation_source_frames_rehashed": len(frame_hashes),
            "test_inputs_inferred": False, "test_annotation_values_read": False,
            "test_reference_files_opened": False, "hard_caption_generation_performed": False,
            "training_performed": False, "anomaly_metrics_computed": False,
            "thresholds_calibrated": False, "all_pinned_files_unchanged": True,
            "spatial_policy": config["spatial"], "configuration_sha256": file_hash(args.config),
            "protocol_sha256": file_hash(args.protocol), "optimizer_created": False,
            "elapsed_seconds": time.monotonic() - started,
            "interpretation": "Execution and coverage check on normal validation frames only. These are not Ped2 anomaly accuracy or caption-fusion effectiveness results.",
        }
        write_json(output / "report.json", report)
        write_json(status_path, {"status": "completed", "passed": True, "completed_models": [item["model_id"] for item in reports], "finished_utc": now()})
        print(json.dumps(report, indent=2), flush=True)
        return 0
    except Exception as error:
        write_json(status_path, {"status": "failed", "error": f"{type(error).__name__}: {error}",
                                "completed_models": [item["model_id"] for item in reports], "finished_utc": now()})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
