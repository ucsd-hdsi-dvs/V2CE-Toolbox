#!/usr/bin/env bash
# Paper Tables I, III and IV (V2CE rows) on the authors' MVSEC test split.
# Stages: STAGE=1 (network, GPU), 2 (event time stamps), 0 (the released v2ce.py on one
# chunk), summary, or all. LIMIT stops stage 2 after that many seconds; run again to go on.
# SOURCES=gt does Table III only (no network needed), SOURCES=v2ce Table IV only.
set -eo pipefail
data="${DATA_DIR:-/data}"
out="${OUT_DIR:-/out}"
stage="${STAGE:-all}"
cd "$(dirname "$0")/.."
mkdir -p "$out"

if [[ $stage == all ]] && ! python3 -c 'import sys, torch; sys.exit(not torch.cuda.is_available())'; then
    echo "== v2ce.py needs CUDA and no GPU was found: skipped"
elif [[ $stage == 0 || $stage == all ]]; then
    echo "== v2ce.py, the released tool, on one test chunk (17 images)"
    name=outdoor_day1_data_left-103
    python3 docker/chunk_images.py "$data/event_chunks_10t/$name.pkl" "$out/images/$name"
    python3 v2ce.py -f "$out/images/$name" -o "$out/v2ce" -m "$data/v2ce_3d.pt" --stage2_batch_size 4
    python3 docker/chunk_images.py --count "$data/event_chunks_10t/$name.pkl" "$out/v2ce"
fi
if [[ $stage == 1 || $stage == all ]]; then
    echo "== stage 1: train/main.py --test_only"
    python3 docker/stage1.py "$data" "$out" 2>&1 | tr '\r' '\n' | tee "$out/stage1.log"
fi
if [[ $stage == 2 || $stage == all ]]; then
    echo "== stage 2: event time stamps"
    for source in ${SOURCES:-gt v2ce}; do
        python3 docker/stage2.py "$data" "$out" --source "$source" --check
        python3 docker/stage2.py "$data" "$out" --source "$source" ${LIMIT:+--limit-seconds "$LIMIT"}
    done
fi
if [[ $stage == summary || $stage == all ]]; then
    python3 docker/summary.py "$data" "$out"
fi
