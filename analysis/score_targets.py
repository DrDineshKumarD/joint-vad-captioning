"""Models A-D on the target datasets: seed means, contrasts and group bootstrap intervals. CPU only.

    python -m analysis.score_targets Ped1        (also Ped2, Avenue, ShanghaiTech, UBnormal)
    python -m analysis.score_targets XD

The intervals resample whole groups of related videos and keep the trained seeds fixed.
XD-Violence uses the metric functions in vad/xd_metrics.py; its main measure is the legacy trapezoidal PR-AUC.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from analysis.common import ARMS, MODELS, SEEDS, config, groups, output, rows

DRAWS = 10000
DRAW_SEED = {"Ped1": 20261022, "Ped2": 20261020, "Avenue": 20261021, "ShanghaiTech": 20261021, "UBnormal": 20261022, "XD": 20261021}
CONTRASTS = (("D", "B"), ("C", "A"), ("B", "A"), ("D", "C"), ("D", "A"))


def frame_scores(dataset, model_id, records):
    """Mean probability of all windows that cover a frame.

    An optional "saved" path in the settings, {"path": ..., "models": [...]}, reads frame scores made earlier:
    one .npz per video with fused_probability, or one .jsonl per model with frame_index and anomaly_score.
    """
    import torch
    from vad.frame_scoring import overlap_mean_scores
    saved = config()["datasets"][dataset].get("saved")
    if saved and model_id in saved["models"]:
        if saved["path"].endswith(".jsonl"):
            found = {}
            for row in rows(saved["path"].format(model=model_id)):
                found.setdefault(row["sample_id"], []).append((row["frame_index"], row["anomaly_score"]))
            return [np.array([score for _, score in sorted(found[r["sample_id"]])]) for r in records]
        return [np.load(saved["path"].format(model=model_id, sample=r["sample_id"]))["fused_probability"] for r in records]
    result = []
    for record in records:
        data = np.load(output("windows", dataset, record["sample_id"] + ".npz"))
        place = data["start_end"]
        index = torch.tensor(place[:, :1] + np.arange(16))
        valid = index <= torch.tensor(place[:, 1:])
        probability = torch.tensor(data[model_id]).sigmoid().double()
        result.append(overlap_mean_scores(record["frame_count"], index, valid, probability)[0].numpy())
    return result


def reference_labels(dataset, records):
    """Frame labels, and for Ped1 the frames that count in the evaluation."""
    settings = config()["datasets"][dataset]
    if dataset in ("Ped1", "UBnormal"):
        files = [np.load(settings["labels"].format(sample=r["sample_id"])) for r in records]
        return [f["frame_targets"].astype(int) for f in files], [f["endpoint_frame_mask"] if dataset == "Ped1" else slice(None) for f in files]
    if dataset == "Ped2":
        from vad.ped2_reference_struct_adapter import load_evaluation_references
    elif dataset == "Avenue":
        from vad.avenue_references import load_evaluation_references
    else:
        from vad.shanghaitech_references import load_evaluation_references
    found = load_evaluation_references(records, rows(settings["mapping"]), include_pixel_masks=False)
    return [np.asarray(found[r["sample_id"]].frame_targets).astype(int) for r in records], [slice(None)] * len(records)


def group_pairs(scores, labels, group, count):
    """wins[i, j]: anomalous frames of group i scored above normal frames of group j (ties count half)."""
    def join(value, k):
        return np.concatenate([s[l == value] for s, l, g in zip(scores, labels, group) if g == k])
    positive = [join(1, k) for k in range(count)]
    negative = [np.sort(join(0, k)) for k in range(count)]
    wins = np.array([[((np.searchsorted(n, p, "left") + np.searchsorted(n, p, "right")) / 2).sum() if len(p) and len(n) else 0.
                      for n in negative] for p in positive])
    return wins, np.array([len(p) for p in positive]), np.array([len(n) for n in negative])


def weighted_auc(pairs, weights):
    wins, positive, negative = pairs
    return np.einsum("...i,ij,...j->...", weights, wins, weights, optimize=True) / ((weights @ positive) * (weights @ negative))


def summarize(values):
    """values: {model: array}, first entry is the point estimate, the others are bootstrap draws."""
    result = {"per_model": {m: float(v[0]) for m, v in values.items()}, "arm": {}, "contrast": {}}
    for arm in ARMS:
        points = [values[f"s{s}-{arm}"][0] for s in SEEDS]
        result["arm"][arm] = {"mean": float(np.mean(points)), "sd": float(np.std(points, ddof=1))}
    for a, b in CONTRASTS:
        difference = np.array([values[f"s{s}-{a}"] - values[f"s{s}-{b}"] for s in SEEDS])
        mean = difference.mean(0)
        result["contrast"][f"{a}-{b}"] = {"mean": float(mean[0]), "by_seed": difference[:, 0].tolist(),
                                          "ci95": np.percentile(mean[1:], [2.5, 97.5]).tolist()}
    return result


def score_dataset(dataset):
    from sklearn.metrics import average_precision_score, roc_auc_score
    settings = config()["datasets"][dataset]
    records = rows(settings["inputs"])
    labels, keep = reference_labels(dataset, records)
    labels = [l[k] for l, k in zip(labels, keep)]
    # Ped2 has no recorded groups: every video is its own group.
    by_sample = groups(settings["groups"], dataset) if settings.get("groups") else {r["sample_id"]: r["sample_id"] for r in records}
    names = list(dict.fromkeys(by_sample[r["sample_id"]] for r in records))
    group = [names.index(by_sample[r["sample_id"]]) for r in records]
    count, truth = len(names), np.concatenate(labels)
    positive = np.bincount(group, [l.sum() for l in labels], count)
    negative = np.bincount(group, [(1 - l).sum() for l in labels], count)
    rng, weights = np.random.default_rng(DRAW_SEED[dataset]), np.empty((0, count))
    while len(weights) < DRAWS:
        draw = rng.multinomial(count, np.full(count, 1 / count), size=DRAWS - len(weights))
        weights = np.r_[weights, draw[(draw @ positive > 0) & (draw @ negative > 0)]]
    roc, precision = {}, {}
    for model in MODELS:
        scores = [s[k] for s, k in zip(frame_scores(dataset, model, records), keep)]
        joined, pairs = np.concatenate(scores), group_pairs(scores, labels, group, count)
        point = weighted_auc(pairs, np.ones(count))
        if abs(point - roc_auc_score(truth, joined)) > 1e-10:
            raise ValueError("The two ROC-AUC calculations disagree.")
        roc[model] = 100 * np.r_[point, weighted_auc(pairs, weights)]
        precision[model] = 100 * average_precision_score(truth, joined)
    return {"dataset": dataset, "videos": len(records), "frames": len(truth), "anomalous_frames": int(truth.sum()),
            "groups": count, "frame_roc_auc": summarize(roc), "average_precision_per_model": precision}


def xd_model(model):
    from vad import xd_metrics as X
    from vad.xd_references import load_evaluation_references
    settings = config()["datasets"]["XD"]
    records = rows(settings["inputs"])
    found = load_evaluation_references(rows(settings["all_inputs"]), rows(settings["mapping"]), settings["annotations"])
    labels = {r["sample_id"]: np.asarray(found[r["sample_id"]].frame_targets) for r in records}
    by_sample = groups(settings["groups"], "XD")
    truth, group, legacy, names, _ = X._canonical_data(records, labels, {k: by_sample[k] for k in labels})
    weights, _ = X._draw_multiplicities(truth, group, legacy, names, DRAWS, DRAW_SEED["XD"], X.MAX_BOOTSTRAP_ATTEMPTS)
    scores = np.concatenate(frame_scores("XD", model, records))
    values = {}
    for view, mask in (("legacy", legacy), ("native", np.ones(len(truth), bool))):
        prepared = X.build_ranked_cluster_counts(truth[mask], scores[mask], group[mask], len(names))
        point = X.weighted_rank_metrics(prepared, np.ones((1, len(names)), int))
        check = X._sklearn_metrics(truth[mask], scores[mask])
        if any(abs(point[k][0] - check[k]) > 1e-10 for k in point):
            raise ValueError("The metric calculations disagree.")
        draws = X.weighted_rank_metrics(prepared, weights)
        values.update({f"{view}_{k}": 100 * np.r_[point[k], draws[k]] for k in point})
    info = {"dataset": "XD", "videos": len(records), "frames": len(truth), "anomalous_frames": int(truth.sum()), "groups": len(names)}
    return model, info, values


def score_xd(processes=6):
    with ProcessPoolExecutor(processes) as pool:
        found = {model: (info, values) for model, info, values in pool.map(xd_model, MODELS)}
    result = dict(found[MODELS[0]][0])
    for measure in ("legacy_trapezoidal_pr_auc", "native_roc_auc", "native_average_precision"):
        result[measure] = summarize({m: found[m][1][measure] for m in MODELS})
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in DRAW_SEED:
        raise SystemExit(__doc__)
    answer = score_xd() if sys.argv[1] == "XD" else score_dataset(sys.argv[1])
    Path(output(f"score_{sys.argv[1]}.json")).write_text(json.dumps(answer, indent=1) + "\n")
    print(json.dumps({k: v for k, v in answer.items() if k != "average_precision_per_model"}, indent=1))
