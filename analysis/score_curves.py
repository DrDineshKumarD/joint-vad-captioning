"""Score curves of two good and two failed UCF-Crime test videos, as an SVG file. CPU only.

    python -m analysis.score_curves

Rule: only anomalous videos in which anomalous and normal frames are each at least 10% of the video.
Videos are ranked by ROC-AUC within the video, averaged over the six B and D models. The figure shows the two
highest and the two lowest, with at most one video per anomaly type in each pair.
"""
import os

import numpy as np

from analysis.anomaly_types import load_ucf, video_pairs
from analysis.common import SEEDS, output

COLOR, INK, MUTED = {"B": "#257de0", "D": "#f47230"}, "#0b0b0b", "#52514e"
WIDTH, HEIGHT, PANEL_W, PANEL_H = 1000, 690, 410, 200


def candidates():
    records, types, labels, scores = load_ucf()
    result = []
    for i, record in enumerate(records):
        if types[i] == "Normal" or not .1 <= labels[i].mean() <= .9:
            continue
        own, within = {k: v[i] for k, v in scores.items()}, {}
        for key, value in own.items():
            wins, positive, negative = video_pairs([value], [labels[i]])
            within[key] = 100 * wins[0, 0] / positive[0] / negative[0]
        result.append({"name": os.path.basename(record["video_path"]).replace("_x264.mp4", ""), "type": types[i], "fps": float(record["fps"]),
                       "labels": labels[i], "scores": own, "mean": np.mean(list(within.values())),
                       **{a: np.mean([within[s, a] for s in SEEDS]) for a in "BD"}})
    return sorted(result, key=lambda v: -v["mean"])


def choose(videos):
    def two(ordered):
        picked = []
        for video in ordered:
            if video["type"] not in [p["type"] for p in picked]:
                picked.append(video)
            if len(picked) == 2:
                return picked
    return two(videos), two(videos[::-1])


def draw(good, failed):
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" '
             f'font-family="Arial, Helvetica, sans-serif"><rect width="{WIDTH}" height="{HEIGHT}" fill="#fff"/>']

    def text(x, y, value, size=13, anchor="start", fill=INK, weight=400):
        parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{fill}" font-weight="{weight}">{value}</text>')

    dash = {"B": "", "D": ' stroke-dasharray="7 3"'}
    x = 70
    for arm, label in (("B", "B: no caption input"), ("D", "D: with caption input")):
        parts.append(f'<line x1="{x}" x2="{x + 24}" y1="24" y2="24" stroke="{COLOR[arm]}" stroke-width="2.5"{dash[arm]}/>')
        text(x + 32, 28, label)
        x += 190
    parts.append(f'<rect x="{x}" y="16" width="24" height="16" fill="#dddcd8"/>')
    text(x + 32, 28, "Labelled anomaly")
    x += 165
    for shift, arm in ((0, "B"), (26, "D")):
        parts.append(f'<rect x="{x + shift}" y="16" width="24" height="16" fill="{COLOR[arm]}" opacity=".2"/>')
    text(x + 58, 28, "Range over three seeds")
    for k, (video, kind) in enumerate([(v, "Good") for v in good] + [(v, "Failed") for v in failed]):
        left, top, count = 70 + (k % 2) * (PANEL_W + 80), 100 + (k // 2) * 300, len(video["labels"])
        duration = count / video["fps"]
        values = {a: np.array([video["scores"][s, a] for s in SEEDS]) for a in "BD"}
        highest = max(v.max() for v in values.values())
        limit = 1 if highest > .5 else np.ceil(highest * 20) / 20
        text(left, top - 32, f'({"abcd"[k]}) {kind}: {video["name"]}', 15, weight=700)
        text(left, top - 13, f'ROC-AUC within this video: B {video["B"]:.1f}%, D {video["D"]:.1f}%' + (f". Axis ends at {limit:g}" if limit < 1 else ""), 12.5, fill=MUTED)
        edges = np.flatnonzero(np.diff(np.r_[0, video["labels"], 0]))
        for i, j in zip(edges[::2], edges[1::2]):
            parts.append(f'<rect x="{left + PANEL_W * i / count:.1f}" y="{top}" width="{PANEL_W * (j - i) / count:.1f}" height="{PANEL_H}" fill="#dddcd8"/>')
        for level in (0, .5, 1):
            y = top + PANEL_H * (1 - level)
            parts.append(f'<line x1="{left}" x2="{left + PANEL_W}" y1="{y}" y2="{y}" stroke="{MUTED if level == 0 else "#c3c2b7"}" stroke-width="{1 if level == 0 else .6}"/>')
            text(left - 8, y + 4, f"{level * limit:g}", 12, "end", MUTED)
        step = next(s for s in (5, 10, 15, 20, 30, 60, 120, 300, 600) if duration / s <= 6)
        for t in range(0, int(duration) + 1, step):
            text(left + PANEL_W * t / duration, top + PANEL_H + 18, str(t), 12, "middle", MUTED)
        text(left + PANEL_W / 2, top + PANEL_H + 37, "Time (seconds)", 12.5, "middle", MUTED)
        if k % 2 == 0:
            parts.append(f'<text transform="translate({left - 46},{top + PANEL_H / 2}) rotate(-90)" font-size="12.5" text-anchor="middle" fill="{MUTED}">Anomaly score</text>')
        index = np.unique(np.linspace(0, count - 1, min(count, 900)).astype(int))
        across = left + PANEL_W * (index + .5) / count

        def points(xs, line):
            ys = top + PANEL_H * (1 - line[index] / limit)
            return list(zip(xs, ys))

        def path(pairs):
            return " ".join(f"{p:.1f},{q:.1f}" for p, q in pairs)

        for arm in "BD":
            band = points(across, values[arm].max(0)) + points(across, values[arm].min(0))[::-1]
            parts.append(f'<polygon points="{path(band)}" fill="{COLOR[arm]}" opacity=".2"/>')
        for arm in "BD":
            parts.append(f'<polyline points="{path(points(across, values[arm].mean(0)))}" fill="none" stroke="{COLOR[arm]}" stroke-width="2" stroke-linejoin="round"{dash[arm]}/>')
    return "\n".join(parts + ["</svg>"]) + "\n"


if __name__ == "__main__":
    videos = candidates()
    good, failed = choose(videos)
    print(f"{len(videos)} eligible videos, median ROC-AUC {np.median([v['mean'] for v in videos]):.1f}, below 50: {sum(v['mean'] < 50 for v in videos)}")
    for video in good + failed:
        print(video["name"], f"mean {video['mean']:.1f}, B {video['B']:.1f}, D {video['D']:.1f}")
    output("score_curves.svg").write_text(draw(good, failed))
