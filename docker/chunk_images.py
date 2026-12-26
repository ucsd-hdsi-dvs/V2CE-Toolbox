#!/usr/bin/env python3
"""Write the images of one test chunk as PNG files, or compare event counts (--count).

usage: python3 chunk_images.py [--count] <chunk.pkl> <folder>
"""
import pathlib
import pickle  # nosec B403 (files written by fetch_data.py)
import sys

import cv2
import numpy as np


def main():
    """Read the chunk and do one of the two jobs."""
    count = sys.argv[1] == "--count"
    source, folder = (pathlib.Path(a) for a in sys.argv[-2:])
    with open(source, "rb") as src:
        data = pickle.load(src)  # nosec B301 (own file)
    if not count:
        folder.mkdir(parents=True, exist_ok=True)
        for i, image in enumerate(data["images"]):
            cv2.imwrite(str(folder / f"{i:03d}.png"), image)
        return
    made = np.load(sorted(folder.glob("*-events.npz"))[-1])["event_stream"]
    real = sum(len(e) for e in data["events"])
    print(f"[v2ce.py] {len(made)} events, real sensor {real}, ratio {len(made) / real:.3f}")


if __name__ == "__main__":
    main()
