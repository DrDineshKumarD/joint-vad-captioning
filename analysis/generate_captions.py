"""Greedy captions for the UCF-Crime test clips that have a UCA description.

    python -m analysis.generate_captions [--limit 12]

The clip times come from the reference, so this is captioning with known event times. Each clip gives
16 evenly spaced frames, resized to 256 on the shorter side with a 224x224 center crop.
The output holds only annotation IDs and generated text, never the reference sentences.
"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from analysis.common import MODELS, config, load_model, output, rows

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    from vad.caption_evaluation import TestCaptionReferenceDataset
    from vad.tokenizer import WordTokenizer
    from vad.utils import autocast_context
    device = torch.device(args.device)
    models = {m: load_model(m, device) for m in args.models.split(",")}
    checkpoints = [c for _, _, c in models.values()]
    vocabulary = checkpoints[0]["tokenizer"]["vocabulary"]
    if any(c["tokenizer"]["vocabulary"] != vocabulary for c in checkpoints):
        raise ValueError("All models must share one vocabulary.")
    tokenizer = WordTokenizer(vocabulary, checkpoints[0]["tokenizer"].get("fit_metadata"))
    data = TestCaptionReferenceDataset(rows(config()["caption_references"])[:args.limit], tokenizer, checkpoints[0]["config"]["video"])
    limit = min(data.max_length, next(iter(models.values()))[0].max_caption_tokens) - 1
    path = output("generated_captions.jsonl" if args.limit is None else "generated_captions_partial.jsonl")
    temporary = path.with_suffix(".tmp")
    with open(temporary, "w", encoding="utf-8") as stream, torch.no_grad():
        for number, batch in enumerate(DataLoader(data, batch_size=1, num_workers=args.workers), 1):
            record, video, text = data.records[int(batch["index"])], batch["video"].to(device), {}
            for name, (model, dtype, _) in models.items():
                with autocast_context(device, dtype):
                    tokens = model.generate(model.encode(video), max_tokens=limit)["token_ids"][0]
                text[name] = tokenizer.decode(tokens.cpu().tolist())
            stream.write(json.dumps({"annotation_id": record["annotation_id"], "sample_id": record["sample_id"], "generated": text}) + "\n")
            if number % 100 == 0:
                print(f"{number}/{len(data)} clips", flush=True)
    os.replace(temporary, path)
