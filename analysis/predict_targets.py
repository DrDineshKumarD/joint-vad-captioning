"""Window scores on the six target datasets. No labels are read.

    python -m analysis.predict_targets Ped1,Ped2 --models s42-A,s42-C [--limit 2]

Windows have 16 consecutive frames and stride 8, with the last window anchored to the end of the video.
Frames are resized to 224x224 with the aspect ratio kept and black padding.
Finished videos are skipped, so the same command continues an interrupted run.
"""
import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from analysis.common import MODELS, config, load_model, output, rows

SIZE = {"frames": 16, "size": 224}


def windows(dataset, record):
    from vad.native_dense_data import NativeVideoWindowDataset
    from vad.native_locked_inference import parent_windows
    if dataset in ("Avenue", "ShanghaiTech"):
        return parent_windows(record, dataset)
    if dataset in ("UBnormal", "XD"):
        return iter(NativeVideoWindowDataset([record], SIZE, 16, 8))
    if dataset == "Ped2":
        from vad.ped2_frame_data import Ped2FullFieldDataset
        data = Ped2FullFieldDataset([record], SIZE, 16, 8)
    else:
        from vad.ped1_native import KNOWN_FAILURE_SHA256, MISSING_FRAME_POLICY, Ped1ImputedFrameDataset
        data = Ped1ImputedFrameDataset([record], SIZE, 16, 8, missing_frame_policy=MISSING_FRAME_POLICY,
                                       declared_failure_sha256=KNOWN_FAILURE_SHA256)
    return (data[i] for i in range(len(data)))


def expected_windows(frame_count):
    return 1 + max(0, -(-(frame_count - 16) // 8))


class Feed(IterableDataset):
    """Shares whole videos between the workers."""

    def __init__(self, dataset, records):
        self.dataset, self.records = dataset, records

    def __iter__(self):
        from vad.native_locked_inference import batches
        torch.set_num_threads(1)
        worker = get_worker_info()
        index, count = (worker.id, worker.num_workers) if worker else (0, 1)
        # The video reader also splits its records between workers. Videos are already shared out here,
        # so hide the worker from the reader. Otherwise most videos would silently give no windows.
        torch.utils.data._utils.worker._worker_info = None
        for record in self.records[index::count]:
            for group in batches(windows(self.dataset, record), 4):
                positions = [(int(w["clip_start_frame"]), int(w["clip_end_frame"])) for w in group]
                yield record["sample_id"], torch.stack([w["video"] for w in group]), positions, False
            yield record["sample_id"], None, None, True


def run(dataset, models, device, limit, workers):
    from vad.utils import autocast_context
    folder = output("windows", dataset, "x").parent
    folder.mkdir(parents=True, exist_ok=True)
    records = rows(config()["datasets"][dataset]["inputs"])[:limit]

    def finished(record):
        path = folder / (record["sample_id"] + ".npz")
        return path.exists() and set(models) <= set(np.load(path).files)

    records = [r for r in records if not finished(r)]
    frames = {r["sample_id"]: r["frame_count"] for r in records}
    pending, done, start = {}, 0, time.time()
    with torch.no_grad():
        for sample, video, positions, end in DataLoader(Feed(dataset, records), batch_size=None, num_workers=workers,
                                                        pin_memory=device.type == "cuda"):
            entry = pending.setdefault(sample, {"positions": [], **{m: [] for m in models}})
            if not end:
                video = video.to(device, non_blocking=True)
                entry["positions"] += positions
                for name, (model, dtype) in models.items():
                    with autocast_context(device, dtype):
                        entry[name].append(model.detection(model.encode(video), video)["fused_logits"].float())
                continue
            entry = pending.pop(sample)
            place = np.array(entry.pop("positions"))
            if len(place) != expected_windows(frames[sample]):
                raise ValueError(f"{sample}: {len(place)} windows, expected {expected_windows(frames[sample])}.")
            result = {name: torch.cat(parts).cpu().numpy() for name, parts in entry.items()}
            if not all(len(v) == len(place) and np.isfinite(v).all() for v in result.values()):
                raise ValueError(f"{sample}: incomplete or invalid scores.")
            path = folder / (sample + ".npz")
            if path.exists():  # keep scores of models that were run earlier
                old = np.load(path)
                if not np.array_equal(old["start_end"], place):
                    raise ValueError(f"{sample}: window positions differ from the earlier run.")
                result = {**{k: old[k] for k in old.files if k != "start_end"}, **result}
            temporary = folder / (sample + ".tmp.npz")
            np.savez(temporary, start_end=place, **result)
            os.replace(temporary, path)
            done += 1
            print(f"{dataset} {done}/{len(records)} videos, {time.time() - start:.0f} s", flush=True)
    if pending or done != len(records):
        raise RuntimeError(f"{dataset}: some videos were not finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", help="comma-separated: Ped1,Ped2,Avenue,ShanghaiTech,UBnormal,XD")
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    loaded = {m: load_model(m, device)[:2] for m in args.models.split(",")}
    for name in args.datasets.split(","):
        run(name, loaded, device, args.limit, args.workers)
