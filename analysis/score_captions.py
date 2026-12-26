"""BLEU, METEOR, ROUGE-L and CIDEr-D, with a chance level. Needs Java and:  pip install --no-deps pycocoevalcap==1.2

    python -m analysis.score_captions [generated_captions.jsonl]

Chance level: every reference is paired once with a caption that was made for a different video (random seed 0).
The Cider class in pycocoevalcap uses count clipping and a length penalty, so its result is CIDEr-D.
"""
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor

from analysis.common import config, output, rows


def other_video_order(videos, seed=0):
    """A permutation in which no clip keeps a caption from its own video."""
    rng, count = random.Random(seed), len(videos)
    if max(videos.count(v) for v in set(videos)) * 2 > count:
        raise ValueError("One video has more than half of the clips.")
    order = list(range(count))
    rng.shuffle(order)
    while True:
        same = [i for i in range(count) if videos[i] == videos[order[i]]]
        if not same:
            return order
        for i in same:
            j = rng.randrange(count)
            order[i], order[j] = order[j], order[i]


def official_scores(references, captions):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    tokenizer = PTBTokenizer()
    truth = tokenizer.tokenize({i: [{"caption": t.replace("\n", " ")}] for i, t in enumerate(references)})
    made = tokenizer.tokenize({i: [{"caption": t}] for i, t in enumerate(captions)})
    bleu, _ = Bleu(4).compute_score(truth, made, verbose=0)
    result = {f"BLEU-{n}": 100 * v for n, v in enumerate(bleu, 1)}
    result["METEOR"] = 100 * Meteor().compute_score(truth, made)[0]
    result["ROUGE-L"] = 100 * float(Rouge().compute_score(truth, made)[0])
    result["CIDEr-D"] = 100 * float(Cider().compute_score(truth, made)[0])
    return result


if __name__ == "__main__":
    generated = rows(sys.argv[1] if len(sys.argv) > 1 else output("generated_captions.jsonl"))
    text = {r["annotation_id"]: r["caption"] for r in rows(config()["caption_references"])}
    references = [text[g["annotation_id"]] for g in generated]
    order = other_video_order([g["sample_id"] for g in generated])
    jobs = []
    for model in generated[0]["generated"]:
        captions = [g["generated"][model] for g in generated]
        jobs += [(model, "generated", captions), (model, "chance", [captions[i] for i in order])]
    with ThreadPoolExecutor(4) as pool:
        scores = list(pool.map(lambda job: official_scores(references, job[2]), jobs))
    result = [{"model": m, "captions": kind, **s} for (m, kind, _), s in zip(jobs, scores)]
    output("caption_scores.json").write_text(json.dumps({"clips": len(generated), "scores": result}, indent=1) + "\n")
    for row in result:
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()})
