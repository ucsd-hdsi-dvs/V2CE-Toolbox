#!/usr/bin/env python3
"""Event time stamps (paper Tables III and IV) for every chunk of the test split.

The samplers are the authors' (train/scripts/stage2/sample_methods), called as in their
stage2_metrics.py. Their metric ts_diff_metric is a Python loop over single events (hours
for the whole split); fast_metric below gives the same numbers, and --check compares both.
The samplers allocate (all voxels) x (largest voxel value), too much memory when one hot
pixel has hundreds of events; as they treat every pixel on its own, such frames are given
to them in horizontal strips (in_strips), which does not change the distribution.

The source is "gt" (voxels of the real events, Table III) or "v2ce" (predicted voxels,
Table IV); each chunk and source gives one JSON file, so an interrupted run can go on.

usage: python3 stage2.py <data_dir> <out_dir> --source gt|v2ce [--limit-seconds N] [--check]
"""
import argparse
import json
import logging
import pathlib
import pickle  # nosec B403 (files written by fetch_data.py)
import sys
import time

import numpy as np
import torch

TRAIN = pathlib.Path(__file__).resolve().parent.parent / "train"
sys.path[:0] = [str(TRAIN / "scripts/stage2"), str(TRAIN)]
import stage2_metrics  # noqa: E402  (authors' code)
from scripts.utils.events_utils import gen_discretized_event_volume  # noqa: E402

SHAPE = (1, 2, 10, 260, 346)
MAX_COUNT = 12      # largest voxel value for which a whole frame is sampled at once
METHODS = {
    "Even": lambda v, fps: stage2_metrics.baseline_sample(v, fps=fps, even=True)[0],
    "Random": lambda v, fps: stage2_metrics.baseline_sample(v, fps=fps, random=True)[0],
    "LDATI-random": lambda v, fps: stage2_metrics.our_sample(
        v, fps=fps, additional_events_strategy="random", bidirectional=False)[0],
    "LDATI-slope": lambda v, fps: stage2_metrics.our_sample(
        v, fps=fps, additional_events_strategy="slope", bidirectional=False)[0],
}


def in_strips(sample, voxel, fps):
    """Call a sampler on the whole frame, or on strips if the largest voxel value is high."""
    parts = min(SHAPE[3], int(np.ceil(float(voxel.max()) / MAX_COUNT)) or 1)
    if parts == 1:
        return sample(voxel, fps)
    events, row = [], 0
    for strip in torch.tensor_split(voxel, parts, dim=3):
        found = np.array(sample(strip.contiguous(), fps))
        found["y"] += row
        row += strip.shape[3]
        events.append(found)
    return np.concatenate(events)


def fast_metric(truth, pred, fps):
    """Mean distance (us) to the nearest predicted event of the pixel and polarity; overflows."""
    span = 1 << 40

    def keys(events):
        pixel = (events["x"].astype(np.int64) * 260 + events["y"]) * 2 + (events["polarity"] > 0)
        return pixel * span + events["timestamp"].astype(np.int64) + (span >> 1)

    known, wanted = np.sort(keys(pred)), keys(truth)
    cap = 1e6 / fps / 10 * 3
    diff = np.full(len(wanted), 1e6)
    if len(known):
        place = np.searchsorted(known, wanted)
        for index in (np.clip(place - 1, 0, None), np.clip(place, None, len(known) - 1)):
            same = known[index] // span == wanted // span
            diff = np.where(same, np.minimum(diff, np.abs(known[index] - wanted)), diff)
    over = diff > cap
    return np.array([np.where(over, cap, diff).mean(), over.sum()])


def run_chunk(path, voxels, source, device, check):
    """Return {method: [METE, NOE, PGER]} averaged over the frames of one chunk."""
    with open(path, "rb") as src:
        data = pickle.load(src)  # nosec B301 (own file)
    predicted = np.load(voxels)["voxel"].astype(np.float32) if source == "v2ce" else None
    stamps = data["timestamps"] // 10
    total, gap = {}, 0.0
    for i, events in enumerate(data["events"]):
        if source == "gt":
            voxel = gen_discretized_event_volume(events, (20, 260, 346))
        else:
            voxel = torch.from_numpy(predicted[i])
        voxel = voxel.reshape(SHAPE).to(device)
        events["timestamp"] = events["timestamp"] // 10 - stamps[i]
        fps = 30 / (stamps[i + 1] - stamps[i]) * 33333
        for name, sample in METHODS.items():
            if source == "v2ce" and name == "LDATI-random":
                continue        # not in the paper's Table IV
            pred = in_strips(sample, voxel, fps)
            value = fast_metric(events, pred, fps)
            if check:
                slow = stage2_metrics.ts_diff_metric(events.copy(), pred, fps=fps)
                gap = max(gap, float(np.abs(slow - value).max()))
            total[name] = total.get(name, 0) + np.append(value, len(pred) / len(events))
        if check and i == 1:
            print(f"[check] {path.stem}: largest difference to ts_diff_metric {gap:.1e}")
            return None
    return {k: (v / len(data["events"])).tolist() for k, v in total.items()}


def main():
    """Process the chunks that have no result yet, within the time limit."""
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=pathlib.Path)
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--source", choices=("gt", "v2ce"), required=True)
    parser.add_argument("--limit-seconds", type=float, default=float("inf"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    stage2_metrics.logger = logging.getLogger("stage2")     # set only under __main__ upstream
    torch.random.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folder, start = args.out / "stage2" / args.source, time.time()
    folder.mkdir(parents=True, exist_ok=True)
    paths = sorted((args.data / "event_chunks_10t").glob("*.pkl"))
    if args.check:
        for path in (paths[0], paths[-1]):
            with torch.no_grad():
                run_chunk(path, args.out / "voxels" / f"{path.stem}.npz", args.source, device, True)
        return
    for path in paths:
        target = folder / f"{path.stem}.json"
        if target.exists():
            continue
        if time.time() - start > args.limit_seconds:
            print("[stage2] time limit, run again to continue")
            break
        with torch.no_grad():
            result = run_chunk(path, args.out / "voxels" / f"{path.stem}.npz", args.source, device, False)
        target.write_text(json.dumps(result), encoding="utf-8")
    print(f"[stage2] {args.source}: {len(list(folder.glob('*.json')))}/{len(paths)} chunks done on {device}")


if __name__ == "__main__":
    main()
