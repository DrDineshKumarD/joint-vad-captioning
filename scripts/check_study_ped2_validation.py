#!/usr/bin/env python3
"""Check six frozen B/D study models on Ped2 normal validation inputs only.

No anomaly metrics, caption generation, target adaptation, test inference, or
annotation parsing is performed. Window probabilities are execution diagnostics.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from vad.data import read_jsonl
from vad.frame_data import FrameSequenceDataset
from vad.study_checkpoint import (
    INFERENCE_SOURCES, MASKS, SEEDS, aggregate_validation_windows,
    effective_config, frozen_model_hash, instantiate_frozen_model,
    validate_frozen_checkpoint,
)
from vad.utils import (
    amp_dtype, autocast_context, file_hash, fingerprint, load_checkpoint,
    load_config, seed_everything, select_device, write_json,
)


VALIDATION_IDS = {"Train003", "Train013", "Train014"}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text())


def completed_study_tasks(manifest, status, manifest_sha256):
    """Return the six predeclared terminal branches, never a favorable subset."""
    if (manifest.get("seeds") != list(SEEDS)
            or manifest.get("primary_epoch") != 10
            or manifest.get("joint_epochs_per_variant") != 10
            or manifest.get("test_evaluation_allowed") is not False
            or status.get("test_evaluation_allowed") is not False
            or status.get("status") not in ("completed", "completed_with_caption_failures")
            or status.get("exit_code") != 0
            or status.get("current_task") is not None
            or status.get("manifest_sha256") != manifest_sha256):
        raise ValueError("A completed, intact three-seed study is required.")
    tasks = manifest.get("tasks", [])
    live_tasks = status.get("tasks", [])
    if (len({task["id"] for task in tasks}) != len(tasks)
            or len({task["id"] for task in live_tasks}) != len(live_tasks)):
        raise ValueError("Duplicated study task IDs.")
    expected_joint = {f"s{seed}-{variant}" for seed in SEEDS for variant in "ABCD"}
    if {task["id"] for task in tasks if task.get("stage") == "joint"} != expected_joint:
        raise ValueError("The locked four-variant/three-seed matrix is incomplete.")
    original = {task["id"]: task for task in tasks}
    completed = {task["id"]: task for task in live_tasks}
    selected = []
    for seed in SEEDS:
        for variant in MASKS:
            task_id = f"s{seed}-{variant}"
            task, job = original[task_id], completed.get(task_id, {})
            if (task.get("seed") != seed or task.get("variant") != variant
                    or job.get("status") not in ("completed", "completed_caption_ineligible")
                    or any(job.get(key) != task.get(key) for key in (
                        "seed", "variant", "stage", "config", "run_directory", "initializer"))
                    or job.get("outcome", {}).get("epochs_completed") != 10
                    or job.get("outcome", {}).get("global_step") != 1590):
                raise ValueError("A selected branch is not a completed fixed-budget task: " + task_id)
            selected.append(task)
    return selected


def audit_study(manifest_path, status_path):
    """Read completed-run metadata and pin the exact six checkpoint files."""
    manifest_path, status_path = Path(manifest_path).resolve(), Path(status_path).resolve()
    manifest, status = read_json(manifest_path), read_json(status_path)
    tasks = completed_study_tasks(manifest, status, file_hash(manifest_path))
    if (Path(manifest["study_directory"]).resolve() != manifest_path.parent
            or Path(status["manifest"]).resolve() != manifest_path):
        raise ValueError("Study manifest locations disagree.")
    pins = {str(path): file_hash(path) for path in (manifest_path, status_path)}
    split_registry = Path(manifest["split_root"]) / "package_hashes.json"
    if file_hash(split_registry) != manifest["split_package_sha256"]:
        raise ValueError("The source split registry changed.")
    pins[str(split_registry)] = file_hash(split_registry)
    protocol = Path(manifest["protocol"])
    if file_hash(protocol) != manifest["protocol_sha256"]:
        raise ValueError("The locked source training protocol changed.")
    pins[str(protocol)] = manifest["protocol_sha256"]
    models = []
    for task in tasks:
        run = Path(task["run_directory"]).resolve()
        config_path = Path(task["config"]).resolve()
        config = load_config(config_path)
        if fingerprint(config) != manifest["config_sha256"].get(str(config_path)):
            raise ValueError("A locked source configuration changed.")
        pins[str(config_path)] = file_hash(config_path)
        provenance_path = run / "provenance.json"
        tokenizer_path = run / "tokenizer.json"
        configuration_path = run / "configuration.yaml"
        completion_path = run / "completion.json"
        provenance = read_json(provenance_path)
        tokenizer = read_json(tokenizer_path)
        if load_config(configuration_path) != effective_config(config):
            raise ValueError("Archived run configuration differs from its locked task.")
        completion = read_json(completion_path)
        if (completion.get("purpose") != "fusion_study"
                or completion.get("global_step") != 1590
                or completion.get("completed_stages", {}).get("joint") != 10
                or completion.get("test_evaluation_performed") is not False):
            raise ValueError("The selected terminal branch has no valid completion record.")
        for path in (provenance_path, tokenizer_path, configuration_path, completion_path):
            pins[str(path)] = file_hash(path)
        parent = Path(task["initializer"]).resolve()
        parent_record = status["seed_initializers"].get(str(task["seed"]), {})
        if (Path(parent_record.get("path", "")).resolve() != parent
                or file_hash(parent) != parent_record.get("sha256")):
            raise ValueError("The shared caption initializer changed.")
        pins[str(parent)] = parent_record["sha256"]
        source_hashes = {}
        for relative in INFERENCE_SOURCES:
            digest = manifest["source_sha256"].get(relative)
            if not digest or provenance["source_snapshot_sha256"].get(relative) != digest:
                raise ValueError("Run and study inference-source provenance disagree: " + relative)
            for path in (ROOT / relative, manifest_path.parent / "source_snapshot" / relative,
                         run / "source_snapshot" / relative):
                if file_hash(path) != digest:
                    raise ValueError("Pinned inference implementation changed: " + str(path))
                pins[str(path)] = digest
            source_hashes[relative] = digest
        checkpoint_path = run / "checkpoints/last.pt"
        checkpoint_sha = file_hash(checkpoint_path)
        checkpoint = load_checkpoint(checkpoint_path)
        info = validate_frozen_checkpoint(
            checkpoint, config, seed=task["seed"], variant=task["variant"],
            provenance=provenance, parent_sha256=parent_record["sha256"],
            split_sha256=manifest["split_package_sha256"], tokenizer=tokenizer,
        )
        if file_hash(checkpoint_path) != checkpoint_sha:
            raise ValueError("Checkpoint changed while its metadata was read.")
        del checkpoint
        info.update(model_id=task["id"], checkpoint=str(checkpoint_path),
                    checkpoint_sha256=checkpoint_sha, config=config,
                    provenance=provenance, tokenizer=tokenizer,
                    parameter_count=provenance["model_parameter_count"],
                    source_sha256=source_hashes)
        models.append(info)
    return models, pins


def audit_normal_validation_package(package):
    """Do not open reference mappings, mask pixels, .m files, or test inputs."""
    package = Path(package).resolve()
    registry_path = package / "package_hashes.json"
    registry = read_json(registry_path)
    pins = {str(registry_path): file_hash(registry_path)}
    required = ("protocol.json", "inputs/val.jsonl", "audit/input_frame_hashes.jsonl")
    for name in required:
        path = package / name
        if file_hash(path) != registry.get(name):
            raise ValueError("Prepared validation metadata changed: " + name)
        pins[str(path)] = registry[name]
    protocol = read_json(package / "protocol.json")
    required_protocol = {
        "protocol": "ped2_frames_v1", "normal_only_train_validation": True,
        "native_fps": None, "window_frames": 16, "stride_frames": 8,
        "model_frames": 16, "model_size": 224, "resize_short_side": 256,
    }
    if any(protocol.get(key) != value for key, value in required_protocol.items()):
        raise ValueError("Expected the previously prepared native-index Ped2 protocol.")
    adapter = ROOT / "vad/frame_data.py"
    if file_hash(adapter) != protocol["frame_adapter_sha256"]:
        raise ValueError("The frame adapter changed after preparation.")
    pins[str(adapter)] = protocol["frame_adapter_sha256"]
    audit = Path(protocol["independent_decoded_input_audit"])
    if file_hash(audit) != protocol["independent_decoded_input_audit_sha256"]:
        raise ValueError("The independent input-integrity audit changed.")
    pins[str(audit)] = protocol["independent_decoded_input_audit_sha256"]
    rows = read_jsonl(package / "inputs/val.jsonl")
    if (len(rows) != 3 or {row["sample_id"] for row in rows} != VALIDATION_IDS
            or sum(row["frame_count"] for row in rows) != 480
            or any(row.get("source_split") != "val" for row in rows)):
        raise ValueError("Only the three frozen normal validation clips are accepted.")
    # Constructor enforces the target-free allowlist and original numeric order.
    dataset = FrameSequenceDataset(rows, {"frames": 16, "size": 224}, 16, 8)
    if len(dataset) != 58:
        raise ValueError("Unexpected validation window count.")
    raw_audit = read_jsonl(package / "audit/input_frame_hashes.jsonl")
    expected_paths = set()
    source = Path(protocol["dataset_root"]).resolve()
    for row in rows:
        directory = source / "Train" / row["sample_id"]
        for path in row["frame_paths"]:
            absolute = Path(path).resolve()
            if absolute.parent != directory or absolute.suffix.lower() not in (".tif", ".tiff"):
                raise ValueError("Validation pixels must come from their official normal training clip.")
            expected_paths.add(str(absolute))
    observed = set()
    frame_hashes = {}
    for entry in raw_audit:
        if entry["sample_id"] not in VALIDATION_IDS:
            continue
        path = str(Path(entry["path"]).resolve())
        if path not in expected_paths or path in observed or file_hash(path) != entry["sha256"]:
            raise ValueError("Normal validation raw-frame audit mismatch.")
        observed.add(path)
        frame_hashes[path] = entry["sha256"]
    if observed != expected_paths or len(observed) != 480:
        raise ValueError("Incomplete normal validation input-frame hashing.")
    return rows, dataset, protocol, pins, frame_hashes


@torch.no_grad()
def check_model(model, loader, rows, device, dtype):
    windows = {row["sample_id"]: [] for row in rows}
    for batch in loader:
        video = batch["video"].to(device, non_blocking=True)
        with autocast_context(device, dtype):
            result = model.detection(model.encode(video), video)
            fused = result["fused_logits"].float().sigmoid().cpu()
            visual = result["visual_logits"].float().sigmoid().cpu()
        if (not torch.isfinite(fused).all() or not torch.isfinite(visual).all()
                or fused.shape != (len(batch["sample_id"]),)
                or visual.shape != fused.shape):
            raise RuntimeError("Invalid window-probability outputs.")
        for index, sample_id in enumerate(batch["sample_id"]):
            windows[sample_id].append({
                "indices": batch["original_frame_indices"][index],
                "valid": batch["valid_frame_mask"][index],
                "fused": fused[index], "visual": visual[index],
            })
    return aggregate_validation_windows(rows, windows)


def verify_pins(pins):
    for name, digest in pins.items():
        if file_hash(name) != digest:
            raise RuntimeError("A pinned input or implementation changed: " + name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-manifest", type=Path,
                        default=ROOT / "studies/fusion-study-20261016/manifest.json")
    parser.add_argument("--study-status", type=Path,
                        default=ROOT / "logs/fusion-study-20261016.job.json")
    parser.add_argument("--package", type=Path, default=ROOT / "datasets/ped2_frames_v1")
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("Use a positive batch size and a nonnegative worker count.")
    output = args.output_directory.resolve()
    if output.exists():
        raise FileExistsError("Use a fresh output directory; existing artifacts are preserved.")
    started = time.monotonic()
    models, pins = audit_study(args.study_manifest, args.study_status)
    rows, dataset, protocol, package_pins, frame_hashes = audit_normal_validation_package(args.package)
    pins.update(package_pins)
    for relative in ("vad/frame_scoring.py", "vad/study_checkpoint.py",
                     "scripts/check_study_ped2_validation.py"):
        pins[str(ROOT / relative)] = file_hash(ROOT / relative)
    output.mkdir(parents=True, exist_ok=False)
    public_models = [{key: value for key, value in item.items()
                      if key not in ("config", "provenance", "tokenizer")} for item in models]
    plan = {
        "purpose": "study_ped2_normal_validation_pipeline_check_only",
        "created_utc": now(), "models": public_models, "pinned_files": pins,
        "package": str(args.package.resolve()), "validation_clip_ids": sorted(VALIDATION_IDS),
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
