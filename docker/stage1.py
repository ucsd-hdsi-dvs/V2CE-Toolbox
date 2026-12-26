#!/usr/bin/env python3
"""Run the authors' train/main.py --test_only with the released weights.

main.py, the data set class and the metrics run unchanged. Around them this script
 - wraps the released state dict as a Lightning checkpoint, the format main.py loads;
 - lets the default collate function pass the None that the data set returns for
   'physical_att' (the released test command stops there otherwise);
 - makes the authors' recorder callback write the predicted voxels only, compressed
   (their full records would take about 80 GB), and also accumulates the binary
   metrics with the threshold 0.001 stated in the paper (their code uses 0.01).

usage: python3 stage1.py <data_dir> <out_dir>
"""
import json
import os
import pathlib
import runpy
import sys

import numpy as np
import torch
from torch.utils.data._utils import collate

TRAIN = pathlib.Path(__file__).resolve().parent.parent / "train"


def main():
    """Prepare the checkpoint, patch the two hooks and run main.py."""
    data, out = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    voxels = out / "voxels"
    voxels.mkdir(parents=True, exist_ok=True)
    weights = torch.load(data / "v2ce_3d.pt", map_location="cpu", weights_only=True)
    folder = out / "checkpoints"
    folder.mkdir(exist_ok=True)
    torch.save({"state_dict": {f"model.{k}": v for k, v in weights.items()}, "hyper_parameters": {},
                "pytorch-lightning_version": "1.9.0"}, folder / "best-epoch=00-released.ckpt")

    collate.default_collate_fn_map[type(None)] = lambda batch, collate_fn_map=None: None
    os.chdir(TRAIN)
    sys.path.insert(0, str(TRAIN))
    from scripts.model.metrics import BinaryMatch, BinaryMatchF1  # noqa: E402
    from scripts.utils import callbacks  # noqa: E402
    paper = {}

    def save_record(_self, _module, outputs, batch, _idx, _mode):
        """Keep the prediction of one chunk and its metrics at the paper's threshold."""
        pred, truth = outputs["pred"]["voxels"][0].float(), batch["voxels"].float()
        stem = pathlib.Path(batch["data_path"][0]).stem
        # float16 on the GPU (main.py uses 16-bit precision), float32 on the CPU. Rounding float32 to
        # float16 would matter: the LDATI sampler makes extra events from rounding errors.
        np.savez_compressed(voxels / f"{stem}.npz", voxel=outputs["pred"]["voxels"][0][0].cpu().numpy())
        # BinaryMatch has 0.01 written in the code: scaling both inputs by 10 gives 0.001.
        row = {f"F1_{k}": BinaryMatchF1(threshold=0.001, op_type=k)(pred, truth).item()
               for k in ("sum_cp", "sum_c", "raw")}
        row.update({f"Acc_{k}": BinaryMatch(op_type=k)(pred * 10, truth * 10).item()
                    for k in ("sum_cp", "sum_c", "raw")})
        row["pred_sum"], row["gt_sum"] = pred.sum().item(), truth.sum().item()
        paper[stem] = row

    callbacks.RecorderCallback.save_record = save_record
    sys.argv = ["main.py", f"--data_dir={data / 'event_chunks_10t'}", "--model_name=v2ce_3d",
                "--batch_size=2", f"--load_dir={folder}", "--recorder_types", "test", "--test_only",
                "--load_weights_only", "--load_best", f"--log_dir={out / 'logs'}", "--num_workers=1",
                "--exp_name=released"]
    if not torch.cuda.is_available():       # slow: about a minute per chunk
        sys.argv += ["--accelerator=cpu", "--devices=1", "--precision=32",
                     "--strategy=ddp_find_unused_parameters_false"]
    runpy.run_path("main.py", run_name="__main__")
    with open(out / "stage1_threshold_0.001.json", "w", encoding="utf-8") as dst:
        json.dump(paper, dst, indent=1)


if __name__ == "__main__":
    main()
