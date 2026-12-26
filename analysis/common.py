"""Shared settings for the additional analyses. Paths come from a local JSON file (see paths.example.json)."""
import json
import os
from pathlib import Path

SEEDS = (42, 43, 44)
ARMS = "ABCD"
MODELS = tuple(f"s{seed}-{arm}" for seed in SEEDS for arm in ARMS)
# (semantic input, reconstruction input) available to the detector.
MASKS = {"A": (False, False), "B": (False, True), "C": (True, False), "D": (True, True)}


def rows(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def config():
    path = os.environ.get("JVC_ANALYSIS_PATHS", "analysis/paths.local.json")
    if not Path(path).is_file():
        raise SystemExit("Copy analysis/paths.example.json to analysis/paths.local.json and fill in your paths.")
    return json.loads(Path(path).read_text())


def output(*parts):
    path = Path(config()["output"]).joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def groups(path, dataset):
    """{sample_id: group}. Accepts a plain mapping, or a file that stores it as cluster_by_sample."""
    data = json.loads(Path(path).read_text())
    if "cluster_by_sample" in data:
        return data["cluster_by_sample"]
    if "base_configuration" in data:
        return next(d for d in data["base_configuration"]["datasets"] if d["name"] == dataset)["future_test"]["cluster_by_sample"]
    return data


def load_model(model_id, device):
    """Load a completed epoch-10 model, and check its input mask (and weights, if a registry is given)."""
    from vad.study_checkpoint import frozen_model_hash, instantiate_frozen_model
    from vad.utils import amp_dtype, load_checkpoint, seed_everything
    settings = config()
    seed, arm = int(model_id[1:3]), model_id[-1]
    seed_everything(seed)
    checkpoint = load_checkpoint(settings["checkpoint"].format(model=model_id))
    if checkpoint["stage"] != "joint" or checkpoint["epoch_completed"] != 10 or checkpoint["config"]["seed"] != seed:
        raise ValueError(f"{model_id}: expected the completed joint-epoch-10 checkpoint.")
    model = instantiate_frozen_model(checkpoint, device)
    if (model.fusion_mask["semantic"], model.fusion_mask["reconstruction"]) != MASKS[arm]:
        raise ValueError(f"{model_id}: the saved input mask does not match arm {arm}.")
    if settings.get("weight_registry"):
        known = {m["id"]: m["model_state_before"] for m in json.loads(Path(settings["weight_registry"]).read_text())["models"]}
        if frozen_model_hash(model) != known[model_id]:
            raise ValueError(f"{model_id}: weights differ from the recorded test model.")
    precision = checkpoint["config"]["training"].get("precision", "auto")
    return model, amp_dtype(device, precision), checkpoint
