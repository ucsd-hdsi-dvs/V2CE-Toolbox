---
venue: ICRA
year: 2024
repo: ucsd-hdsi-dvs__V2CE-Toolbox
url: https://github.com/ucsd-hdsi-dvs/V2CE-Toolbox
commit: 67f1624
paper: "V2CE: Video to Continuous Events Simulator"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/fetch_data.py, docker/run_demo.sh, docker/stage1.py, docker/stage2.py, docker/summary.py, docker/chunk_images.py
base_image: python:3.10-slim-bookworm
gpu_required: "yes"
data: "downloaded: the authors' weights (212 MB, Google Drive) and their complete MVSEC test split, 308 chunks cut from the public bags with HTTP range requests (3.04 GB received)"
demo: "the authors' test code with the released weights on their full test split, then event time stamps with their samplers, against Tables I, III and IV"
run_command: "docker build -t osrr/ucsd-hdsi-dvs__v2ce-toolbox:demo . && python3 docker/fetch_data.py <data> && docker run --rm --init --gpus all --shm-size=2g -v <data>:/data -v <out>:/out osrr/ucsd-hdsi-dvs__v2ce-toolbox:demo"
result: success
result_detail: "308/308 test chunks, PASS: Table I TPF1 0.5323, TF1 0.5058, RF1 0.3015 (paper 0.5323, 0.5058, 0.3014); Table IV V2CE+LDATI C-METE 10038.7 us, PGER 0.997 (paper 10039.3, 0.997); Table III LDATI C-METE 132.6 us (paper 142.9). Baseline methods and ablation not run"
fixes: "test split rebuilt from the public bags; None in the test batches accepted by the collate function; released weights wrapped as a Lightning checkpoint; path of the split list linked; libnvrtc.so linked for cuDNN; time stamp metric vectorised; hot-pixel frames sampled in strips; package versions pinned"
image_size: 5.55 GB
build_minutes: 25
work_minutes: 351
date: "2026-12-25"
---

## Summary

V2CE turns video into an event camera stream. A 3D U-Net predicts event voxels from 16 consecutive frame pairs (stage 1), and LDATI, a sampler without learning, gives each event a time stamp (stage 2).

The authors publish the weights, the test code and the exact list of their test split. With the split rebuilt from the public MVSEC bags, all V2CE numbers of Table I agree with the paper to about 0.0001 (PMSE-2 within 1 %), and those of Table IV to about 0.1 %. Table III (sampling from real voxels) comes out 2 to 9 % lower in error than the paper, with the same order of methods. All values are inside the limits fixed before the first run.

Nothing was trained. The compared methods (ESIM, EventGAN, v2e), the ablation of Table II and the speed figures were not tested.

## Repository

- `v2ce.py`, `scripts/`: the released tool, video or images in, event stream out.
- `train/`: raw training and test code. `main.py --test_only` computes the Table I metrics; `scripts/stage2/` holds the samplers and the time stamp metric; `scripts/data/data_paths_new.pkl` lists the split (2463 / 308 / 308 chunks).
- The preprocessed data set is only on the authors' disk; the code that made it is in `train/scripts/tools/MVSEC_data_utils.py`.

## Steps

1. **Pass criterion**, written before the first run and not changed. All 308 chunks, and: Table I F1 values within 0.02, accuracies within 0.01, PMSE within 15 %; Table III C-METE within 20 %, PGER within 0.02, LDATI-slope C-NOE below 1, same order of methods; Table IV C-METE within 10 %, C-NOE within 15 %, PGER within 0.05.
2. **Data.** Chunk k is frames 16k to 16k+16 of the left DAVIS camera and the 16 event packets between them. The frame counts of the eight bags explain the largest chunk number of every sequence in the list. The bags are 91 GB together, and the public hdf5 folder has no files for the motorcycle, night 2 and night 3 sequences, so `fetch_data.py` reads the bag indexes and fetches only the messages needed.
3. **Checks of the data.** Two indoor_flying1 chunks equal the official hdf5 file: images, frame times, x, y and polarity identical, event times within 0.25 us. The authors' unmodified `event_chunk()` (optical flow stubbed) gives the same packets for one chunk. The other seven sequences were not compared with an hdf5 file. The optical flow and IMU arrays are zeros; the network does not read them.
4. **Released test command.** Its data loader stops with `TypeError: default_collate: batch must contain tensors ... found <class 'NoneType'>`, because the data set returns `physical_att: None`. `docker/stage1.py` lets the collate function pass `None`, wraps the weights as a checkpoint, and runs `main.py` otherwise unchanged. The recorder writes only the predicted voxels, as the full records would take about 80 GB.
5. **GPU.** The first GPU run aborted in cuDNN (`libnvrtc.so: cannot open shared object file`); the PyTorch wheel ships this library under another name, so the image links it.
6. **Stage 1** ran on a Quadro P3000 in about 17 minutes. An earlier try was stopped by our own limit of 900 s.
7. **Stage 2** ran on the CPU. The authors' metric `ts_diff_metric` loops over single events in Python, too slow for 118 million events. `docker/stage2.py` uses a vectorised rewrite. On two frames of each of two chunks, for every method and both sources, the two differ by at most 1.4e-8.
8. **Strips.** Some motorcycle pixels have up to 682 events in one frame, and the samplers allocate memory for the largest count at every voxel. Such frames are sampled in horizontal strips. The samplers treat each pixel on its own; on one frame, strips and whole frame agreed within sampling noise.

## Result

```
Table I, row 'Ours' (308/308 chunks)
metric   paper     ours      at threshold 0.001
TPF1     0.5323    0.53232   0.5326   ok
TF1      0.5058    0.50581   0.5060   ok
RF1      0.3014    0.30150   0.3026   ok
TPAcc    0.8891    0.88907   0.8890   ok
TAcc     0.9266    0.92655   0.9264   ok
RAcc     0.9709    0.97088   0.9706   ok
PMSE-2   0.00267   0.00270   -        ok
PMSE-4   0.00074   0.00074   -        ok

Table III, real voxels to events (308/308 chunks)
method         C-METE us (paper)      C-NOE (paper)      PGER (paper)
Even             3927.9 (   4003.5)    2368.3 ( 2362)    1.000 (1.000) ok
Random           3583.2 (   3657.3)    2356.5 ( 2350)    1.000 (1.000) ok
LDATI-random      774.8 (    851.7)     609.5 (  638)    1.000 (1.000) ok
LDATI-slope       132.6 (    142.9)       0.0 (    0)    1.000 (1.000) ok

Table IV, video to events, V2CE rows (308/308 chunks)
method         C-METE us (paper)      C-NOE (paper)      PGER (paper)
Even            11132.3 (  11131.6)   12569.7 (12568)    0.719 (0.720) ok
Random          11079.7 (  11079.6)   12487.6 (12487)    0.719 (0.720) ok
LDATI-slope     10038.7 (  10039.3)   10363.0 (10364)    0.997 (0.997) ok

[demo] Table I ok, Table III ok, Table IV ok
[demo] RESULT: PASS
```

**Whose code gives which number:**

- Table I: the authors' `main.py` and metric classes.
- METE and NOE: our vectorised rewrite of the authors' `ts_diff_metric`, checked against it as described in step 7.
- PGER and the averages over frames and chunks: the formulas of `stage2_metrics.py`, computed in our script. The factor max(1, PGER) for C-METE and C-NOE follows the paper's text and is applied to the final averages; the paper does not say at which level.
- The column for threshold 0.001: the authors' metric classes, information only. The paper states 0.001, the code uses 0.01; it hardly matters.

The released tool `v2ce.py` also ran on one test chunk (outdoor_day1, 17 images): 163950 events against 205089 from the sensor.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ucsd-hdsi-dvs__V2CE-Toolbox.git
cd ucsd-hdsi-dvs__V2CE-Toolbox
docker build -t osrr/ucsd-hdsi-dvs__v2ce-toolbox:demo .
python3 docker/fetch_data.py <data>       # Python 3 with numpy; can be interrupted and resumed
docker run --rm --init --gpus all --shm-size=2g -v <data>:/data -v <out>:/out \
    osrr/ucsd-hdsi-dvs__v2ce-toolbox:demo
```

`<out>` must be writable for uid 1001, or add `--user "$(id -u):$(id -g)"`. Add `-e STAGE=0`, `1`, `2` or `summary` for one part. `v2ce.py` needs CUDA; stage 2 does not.

## Limitations / notes

- The stages were run one by one, with the scripts mounted from the repository folder; the default command that runs all of them in one go was not run as such.
- One full run per table. The samplers draw random numbers, so the last digits of Tables III and IV will change.
- Why is Table III 2 to 9 % lower in C-METE? Not found; see "Test of this branch" for what was ruled out.
- The paper's split is random over chunks, so test chunks lie between training chunks of the same recordings. The numbers say little about other cameras or scenes.
- `work_minutes` is clock time from start to end, including slow downloads, a queue for the shared GPU and a pause of about two hours. `build_minutes` is mostly download time.
- No speed comparison with the paper: other GPU, shared machine.
- Review: TPF1 0.5323, TF1 0.5058 and TPAcc 0.8891 come out the same with separate code that uses only the saved predictions and the raw events.

## Test of this branch

Done on 2026-12-25 and 26 on another computer (RTX 3090, 2 CPU cores), from a fresh download of the data and the weights. The files of this branch differ from the tested setup above in small points: the demo skips `v2ce.py` when there is no GPU, `summary.py` ends with exit code 1 if a limit is not met, the predictions are saved with the precision of the network output (16 bits on the GPU, 32 bits on the CPU), and the weights are loaded with `weights_only=True`.

The three stages were run one after the other, not as one command: `v2ce.py` on one chunk (163948 events against 205089 from the sensor), stage 1 on the GPU (400 s for the 308 chunks), stage 2 on the CPU (about 45 minutes for each table). `STAGE=summary` then gave exit code 0 and:

```
Table I, row 'Ours' (308/308 chunks)
metric   paper     ours      at threshold 0.001
TPF1     0.5323    0.53232   0.5326   ok
TF1      0.5058    0.50581   0.5060   ok
RF1      0.3014    0.30150   0.3026   ok
TPAcc    0.8891    0.88907   0.8890   ok
TAcc     0.9266    0.92655   0.9264   ok
RAcc     0.9709    0.97088   0.9706   ok
PMSE-2   0.00267   0.00270   -        ok
PMSE-4   0.00074   0.00074   -        ok

Table III, real voxels to events (308/308 chunks)
method         C-METE us (paper)      C-NOE (paper)      PGER (paper)
Even             3927.2 (   4003.5)    2366.6 ( 2362)    1.000 (1.000) ok
Random           3582.1 (   3657.3)    2356.5 ( 2350)    1.000 (1.000) ok
LDATI-random      774.9 (    851.7)     609.7 (  638)    1.000 (1.000) ok
LDATI-slope       132.6 (    142.9)       0.0 (    0)    1.000 (1.000) ok

Table IV, video to events, V2CE rows (308/308 chunks)
method         C-METE us (paper)      C-NOE (paper)      PGER (paper)
Even            11132.8 (  11131.6)   12570.8 (12568)    0.719 (0.720) ok
Random          11080.0 (  11079.6)   12488.5 (12487)    0.720 (0.720) ok
LDATI-slope     10038.7 (  10039.3)   10363.0 (10364)    0.997 (0.997) ok

[demo] RESULT: PASS
```

The stages were run while the last small changes of the scripts were made. The final `stage1.py` was run on six chunks and gives exactly the predictions of the full run.

**Checks with separate code**

- **Paper values.** Read again from the page images of the arXiv version (2309.08891v2). All values in `docker/summary.py` are right.
- **Table I.** All eight numbers were computed again from the saved predictions and the raw events with own NumPy code (own voxels, F1, accuracy and pooling): 0.53232, 0.50581, 0.30150, 0.88907, 0.92655, 0.97088, 0.00270, 0.00074.
- **Threshold.** With 0.001, as in the paper's text, RF1 is 0.3026, TPF1 0.5326 and TF1 0.5060. The printed 0.3014, 0.5323 and 0.5058 correspond to the 0.01 of the code.
- **Data.** The test list is the authors' `data_paths_new.pkl` (308 names, none of them in the training or validation lists). Seven chunks of outdoor_day1 (3), outdoor_night1 (2), indoor_flying2 and indoor_flying3 were compared with the official hdf5 files: images, number of events in all 16 packets, x, y and polarity are identical, and the times agree within 0.25 us. With the indoor_flying1 check above, five of the eight sequences are confirmed. There are no hdf5 files for motorcycle1, outdoor_night2 and outdoor_night3 (161 of the 308 chunks).
- **Time stamp metric.** The authors' original `ts_diff_metric` and a third version, written separately (it compares each real event with all predicted events of its pixel), give identical values on 70 pairs of frame and method: one frame of each of 10 random chunks, for Table III and again for Table IV. The vectorised version of `docker/stage2.py` differs from the third one by at most 7e-9 on all 320 frames of these chunks.
- **Where the factor max(1, PGER) belongs.** On the final averages, LDATI in Table IV gives 10038.7 us (paper 10039.3). Applied to each chunk, it would be 10746.5. So the paper seems to use the final averages, as we do.

**Table III.** The paper has 142.9 us for LDATI and we have 132.6. What we tried:

- *Random numbers*: no. A second run of all 308 chunks with another seed, scored with own code, gives 3927.6 / 3582.8 / 775.0 / 132.5 us (Even, Random, LDATI-random, LDATI-slope), against 3927.2 / 3582.1 / 774.9 / 132.6 in the first run.
- *Way of averaging*: no. Weighting the frames of a chunk by their events gives 3918.6 / 3574.8 / 791.5 / 134.7; all events of the split together, 4791 / 4384 / 1317 / 217; the factor max(1, PGER) for each frame changes at most 0.2 %.
- *Chunks lost for lack of memory* (hot pixels, see below): no. Without the ten chunks that have more than 50 events in a voxel, LDATI has 129.7 us.
- *Voxels in half precision*: no. LDATI then makes 21 % more events than the sensor (52 chunks), and the paper has a PGER of 1.000.
- *Another set of chunks*: possible, not shown. The error depends strongly on the scene, from 4.5 us (indoor_flying2) to 461 us (outdoor_night1). If the 308 chunks are drawn again at random, with repetition, the mean changes by 6 % (one standard deviation) for LDATI and 2.6 % for Even. On the other hand, C-NOE of Even and Random agrees with the paper within 0.3 %, which speaks for the same chunks.

**Released test command.** As released, `main.py --test_only` stops with `default_collate: ... found <class 'NoneType'>`. Two changes in `train/scripts/data/event_pack_dataset.py` are enough: remove the line `'physical_att': None` and open `data_paths_new.pkl` next to the script instead of in `/tsukimi/datasets/MVSEC`. With them, and the weights wrapped as a Lightning checkpoint, six chunks on the GPU give the same metrics as `docker/stage1.py` in all printed digits. Training was not tested. `pip install -r train/requirements.txt` cannot work as it is: `core==1.0.1` is not on PyPI and `skimage==0.0` refuses to install.

**Hot pixels.** For one frame of motorcycle1 with 84 events in one voxel, LDATI needs a peak of 6.1 GB (CPU, whole process), against 1.0 GB for a frame with at most 4. Whole frames and strips give the same METE within the spread of three repetitions (four frames, up to that one). In `stage2_metrics.py` a failed chunk would not be noticed, because `pool.apply_async` does not show errors.

Not checked: the training, the other methods of Tables I and IV, the ablation, the speed.
