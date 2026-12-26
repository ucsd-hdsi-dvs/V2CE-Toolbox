#!/usr/bin/env python3
"""Compare the results with the paper; the limits were fixed before the first run.

usage: python3 summary.py <data_dir> <out_dir>
"""
import json
import pathlib
import re
import sys

import numpy as np

CHUNKS = 308
# Table I, row "Ours": main.py metric, paper value, limit, limit is relative
STAGE1 = [("TPF1", "BinaryMatchF1_sum_cp", 0.5323, 0.02, False),
          ("TF1", "BinaryMatchF1_sum_c", 0.5058, 0.02, False),
          ("RF1", "BinaryMatchF1_raw", 0.3014, 0.02, False),
          ("TPAcc", "BinaryMatch_sum_cp", 0.8891, 0.01, False),
          ("TAcc", "BinaryMatch_sum_c", 0.9266, 0.01, False),
          ("RAcc", "BinaryMatch_raw", 0.9709, 0.01, False),
          ("PMSE-2", "PoolMSE_2", 0.00267, 0.15, True),
          ("PMSE-4", "PoolMSE_4", 0.00074, 0.15, True)]
# C-METE (us), C-NOE, PGER
TABLE3 = {"Even": (4003.528, 2362, 1.0), "Random": (3657.325, 2350, 1.0),
          "LDATI-random": (851.679, 638, 1.0), "LDATI-slope": (142.884, 0, 1.0)}
TABLE4 = {"Even": (11131.586, 12568, 0.720), "Random": (11079.564, 12487, 0.720),
          "LDATI-slope": (10039.262, 10364, 0.997)}


def stage1(out):
    """Print Table I next to the values of main.py; return True if all are within limits."""
    text = (out / "stage1.log").read_text(encoding="utf-8", errors="replace")
    found = dict(re.findall(r"test_(\w+)\s+[│|]?\s*([0-9][0-9.e+-]*)", text))
    rows = json.loads((out / "stage1_threshold_0.001.json").read_text(encoding="utf-8"))
    good = len(rows) == CHUNKS
    print(f"\nTable I, row 'Ours' ({len(rows)}/{CHUNKS} chunks)")
    print("metric   paper     ours      at threshold 0.001")
    for name, key, paper, limit, relative in STAGE1:
        ours = float(found[key])
        fine = abs(ours - paper) <= limit * (paper if relative else 1)
        good &= fine
        short = key.replace("BinaryMatch", "").replace("F1_", "F1_", 1)
        short = short if short.startswith("F1") else "Acc" + short
        other = f"{np.mean([r[short] for r in rows.values()]):.4f}" if key[0] == "B" else "-"
        print(f"{name:7}  {paper:<8g}  {ours:<8.5f}  {other:8} {'ok' if fine else 'OUTSIDE'}")
    ratio = np.mean([r["pred_sum"] for r in rows.values()]) / np.mean([r["gt_sum"] for r in rows.values()])
    print(f"events predicted / real, over all voxels: {ratio:.3f}")
    return good


def stage2(out, source, table, limits, title):
    """Print one stage 2 table; return the values and True if all are within limits."""
    rows = [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((out / "stage2" / source).glob("*.json"))]
    print(f"\n{title} ({len(rows)}/{CHUNKS} chunks)")
    print("method         C-METE us (paper)      C-NOE (paper)      PGER (paper)")
    good, values = len(rows) == CHUNKS, {}
    for name, paper in table.items():
        mete, noe, pger = np.mean([r[name] for r in rows], axis=0)
        scale = max(1.0, pger)
        ours = (mete * scale, noe * scale, pger)
        values[name] = ours
        fine = abs(ours[0] / paper[0] - 1) <= limits[0] and abs(pger - paper[2]) <= limits[2]
        if limits[1] is not None:
            fine &= abs(ours[1] / paper[1] - 1) <= limits[1]
        good &= bool(fine)
        print(f"{name:13} {ours[0]:9.1f} ({paper[0]:9.1f}) {ours[1]:9.1f} ({paper[1]:5d}) "
              f"{pger:8.3f} ({paper[2]:.3f}) {'ok' if fine else 'OUTSIDE'}")
    return good, values


def main():
    """Print the three tables and the verdict."""
    out = pathlib.Path(sys.argv[2])
    first = stage1(out)
    second, values = stage2(out, "gt", TABLE3, (0.20, None, 0.02), "Table III, real voxels to events")
    order = [values[k][0] for k in ("Even", "Random", "LDATI-random", "LDATI-slope")]
    second &= values["LDATI-slope"][1] < 1 and order == sorted(order, reverse=True)
    third, _ = stage2(out, "v2ce", TABLE4, (0.10, 0.15, 0.05), "Table IV, video to events, V2CE rows")
    print(f"\n[demo] Table I {'ok' if first else 'FAIL'}, Table III {'ok' if second else 'FAIL'}, "
          f"Table IV {'ok' if third else 'FAIL'}")
    print(f"[demo] RESULT: {'PASS' if first and second and third else 'FAIL'}")
    sys.exit(0 if first and second and third else 1)


if __name__ == "__main__":
    main()
