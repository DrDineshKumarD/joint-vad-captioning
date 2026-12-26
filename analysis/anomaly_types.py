"""UCF-Crime frame ROC-AUC by anomaly type, models B and D, from saved frame scores. CPU only.

    python -m analysis.anomaly_types

Each type is compared with three sets of normal frames: all normal frames (as in the overall result),
frames of normal videos only, and normal frames of anomalous videos only. The bootstrap resamples videos.
Types with fewer than 10 videos get no interval. This analysis is exploratory.
"""
import csv
import os
import re

import numpy as np

from analysis.common import SEEDS, config, output, rows

DRAWS = 5000


def video_pairs(scores, labels):
    """wins[i, j]: anomalous frames of video i scored above normal frames of video j (ties count half)."""
    positive = [s[l == 1] for s, l in zip(scores, labels)]
    negative = [np.sort(s[l == 0]) for s, l in zip(scores, labels)]
    wins = np.zeros((len(scores), len(scores)))
    for i, p in enumerate(positive):
        if len(p):
            for j, n in enumerate(negative):
                if len(n):
                    wins[i, j] = ((np.searchsorted(n, p, "left") + np.searchsorted(n, p, "right")) / 2).sum()
    return wins, np.array([len(p) for p in positive]), np.array([len(n) for n in negative])


def auc(pairs, positive_weights, negative_weights):
    wins, positive, negative = pairs
    total = np.einsum("...i,ij,...j->...", positive_weights, wins, negative_weights, optimize=True)
    return 100 * total / ((positive_weights @ positive) * (negative_weights @ negative))


def load_ucf():
    settings = config()["ucf"]
    records = rows(settings["inputs"])
    store = np.load(settings["labels"])
    labels = [store[r["sample_id"]] for r in records]
    scores = {(s, a): [np.load(settings["scores"].format(model=f"s{s}-{a}", sample=r["sample_id"]))["native_frame_scores"] for r in records]
              for s in SEEDS for a in "BD"}
    for values in scores.values():
        if any(len(v) != len(l) or not np.isfinite(v).all() for v, l in zip(values, labels)):
            raise ValueError("Scores do not cover every frame.")
    types = [re.match("[A-Za-z]+", os.path.basename(r["video_path"])).group(0) for r in records]
    return records, np.array(types), labels, scores


def analyse(types, pairs, draws=DRAWS, seed=0):
    normal, rng = types == "Normal", np.random.default_rng(seed)
    weights = np.zeros((draws, len(types)))
    for members in (np.flatnonzero(normal), np.flatnonzero(~normal)):
        weights[:, members] = rng.multinomial(len(members), np.full(len(members), 1 / len(members)), size=draws)
    result = []
    for name, background in (("all normal frames", np.ones(len(types))), ("normal videos only", normal * 1.), ("anomalous videos only", ~normal * 1.)):
        for kind in ["ALL"] + sorted(set(types) - {"Normal"}):
            chosen = (~normal if kind == "ALL" else types == kind) * 1.
            value = {k: auc(p, chosen, background) for k, p in pairs.items()}
            difference = np.array([value[s, "D"] - value[s, "B"] for s in SEEDS])
            low = high = None
            if chosen.sum() >= 10:
                drawn = np.mean([auc(pairs[s, "D"], weights * chosen, weights * background) - auc(pairs[s, "B"], weights * chosen, weights * background)
                                 for s in SEEDS], axis=0)
                low, high = np.nanpercentile(drawn, [2.5, 97.5])
            result.append({"normal_frames_used": name, "type": kind, "videos": int(chosen.sum()),
                           "B_mean": np.mean([value[s, "B"] for s in SEEDS]), "D_mean": np.mean([value[s, "D"] for s in SEEDS]),
                           **{f"D_minus_B_s{s}": d for s, d in zip(SEEDS, difference)},
                           "D_minus_B_mean": difference.mean(), "D_minus_B_sd": difference.std(ddof=1), "ci95_low": low, "ci95_high": high})
    return result


if __name__ == "__main__":
    _, types, labels, scores = load_ucf()
    table = analyse(types, {k: video_pairs(v, labels) for k, v in scores.items()})
    with open(output("anomaly_types_B_D.csv"), "w", newline="") as stream:
        writer = csv.DictWriter(stream, table[0])
        writer.writeheader()
        writer.writerows([{k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()} for r in table])
    for row in table:
        print({k: round(float(v), 2) if isinstance(v, float) else v for k, v in row.items()})
