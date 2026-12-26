"""GPU time and memory for one 16-frame 224x224 window (and for four). Seed 42 models.

    python -m analysis.measure_speed

The value is the median of 100 runs after 20 warm-up runs. It covers the encoder, reconstruction, the soft
caption rollout and the detector. Video decoding, resizing and copying to the GPU are not included.
"""
import itertools
import json
import statistics
import time

import torch

from analysis.common import ARMS, config, load_model, output, rows


def clock(function, runs=100, warmup=20):
    times = []
    for _ in range(runs + warmup):
        torch.cuda.synchronize()
        start = time.perf_counter()
        function()
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
    times = sorted(times[warmup:])
    return {"median_ms": statistics.median(times), "p95_ms": times[int(.95 * runs)]}


if __name__ == "__main__":
    from vad.native_dense_data import NativeVideoWindowDataset
    from vad.utils import autocast_context
    device = torch.device("cuda")
    record = rows(config()["datasets"]["UBnormal"]["inputs"])[0]
    videos = [w["video"] for w in itertools.islice(NativeVideoWindowDataset([record], {"frames": 16, "size": 224}, 16, 8), 4)]
    result = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "rows": []}
    for arm in ARMS:
        torch.cuda.empty_cache()
        model, dtype, _ = load_model(f"s42-{arm}", device)
        for batch in (1, 4):
            video = torch.stack(videos[:batch]).to(device)
            with torch.no_grad(), autocast_context(device, dtype):
                torch.cuda.reset_peak_memory_stats()
                full = clock(lambda: model.detection(model.encode(video), video))
                peak = torch.cuda.max_memory_allocated() / 2**20
                encoded = model.encode(video)
                row = {"model": arm, "batch": batch, "parameters": sum(p.numel() for p in model.parameters()), "full": full,
                       "encoder": clock(lambda: model.encode(video)),
                       "reconstruction": clock(lambda: model.reconstruction(encoded, video)),
                       "soft_caption_rollout": clock(lambda: model._soft_semantic_rollout(encoded)), "peak_MiB": peak}
            result["rows"].append(row)
            print(json.dumps(row), flush=True)
        del model
    output("speed.json").write_text(json.dumps(result, indent=1) + "\n")
