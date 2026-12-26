#!/usr/bin/env python3
"""Rebuild the authors' MVSEC test split (308 chunks of 17 frames) from the public bags.

train/scripts/data/data_paths_new.pkl lists the test chunks as <sequence>_data_left-<k>.pkl.
Chunk k holds the frames 16k .. 16k+16 of the left DAVIS camera and the 16 event packets
between them (train/scripts/tools/MVSEC_data_utils.py, event_chunk). The eight bags are
91 GB in all; this script reads their indexes and downloads, with HTTP range requests, only
the images and event packets of the listed chunks. Only numpy is needed besides Python.

Differences from the authors' files: the arrays the network does not use (IMU, optical flow)
are zeros, and timestamps are in 0.1 us, as in their "event_chunks_10t" folder.

usage: python3 fetch_data.py <data_dir>      (safe to interrupt and run again)
"""
import bisect
import collections
import concurrent.futures
import pathlib
import pickle  # nosec B403 (own output format; the split list is read without classes)
import re
import struct
import sys
import threading
import time
import urllib.request

import numpy as np

BASE = "https://visiondata.cis.upenn.edu/mvsec/"
WEIGHTS = ("https://drive.usercontent.google.com/download"
           "?id=1-aC6CTGZgAZk3snANZ46FAGNkPzu_Scw&export=download&confirm=t")
WEIGHTS_SIZE = 211737165
SPLIT = pathlib.Path(__file__).resolve().parent.parent / "train/scripts/data/data_paths_new.pkl"
FRAMES = 16         # event packets per chunk
MAGIC = b"#ROSBAG V2.0\n"
CHUNK_HEAD = 49     # bytes from the chunk record start to its data (compression=none)
THREADS = 8
TRIES = 10
RAW = np.dtype([("x", "<u2"), ("y", "<u2"), ("sec", "<u4"), ("nsec", "<u4"), ("p", "u1")])
OUT = np.dtype([("timestamp", "<i8"), ("x", "<i2"), ("y", "<i2"), ("polarity", "i1")])
_bytes = [0]
_lock = threading.Lock()


class PlainUnpickler(pickle.Unpickler):  # nosec B301 (refuses every class)
    """Load only built-in containers and strings."""

    def find_class(self, module, name):
        """Refuse any class or function."""
        raise pickle.UnpicklingError(f"unexpected {module}.{name}")


def request(url, ranges):
    """GET byte ranges [(first, last)]; return {first: bytes} and the total size."""
    spec = "bytes=" + ",".join(f"{a}-{b}" for a, b in ranges)
    for attempt in range(TRIES):
        try:
            req = urllib.request.Request(url, headers={"Range": spec})
            with urllib.request.urlopen(req, timeout=120) as res:  # nosec B310 (https URL)
                body, ctype = res.read(), res.headers.get("Content-Type", "")
                crange, status = res.headers.get("Content-Range", ""), res.status
            if status != 206:
                raise OSError(f"HTTP {status} instead of 206")
            with _lock:
                _bytes[0] += len(body)
            parts, total = split(body, ctype, crange)
            if all(len(parts.get(a, b"")) == b - a + 1 for a, b in ranges):
                return parts, total
            raise OSError("short answer")
        except (OSError, ValueError) as err:
            print(f"  {err}, waiting {5 * (attempt + 1)} s", flush=True)
        time.sleep(5 * (attempt + 1))
    raise SystemExit("[fetch] the server kept failing; run the script again to resume")


def split(body, ctype, crange):
    """Split a 206 answer (plain or multipart/byteranges) into its ranges."""
    found = re.match(r"bytes (\d+)-(\d+)/(\d+)", crange)
    if found:
        return {int(found[1]): body}, int(found[3])
    if "multipart/byteranges" not in ctype:
        raise ValueError("not a byte-range answer")
    parts, pos, total = {}, 0, 0
    pattern = re.compile(rb"content-range: *bytes (\d+)-(\d+)/(\d+)", re.I)
    while True:
        head = pattern.search(body, pos)
        if not head:
            return parts, total
        first, last, total = (int(v) for v in head.groups())
        start = body.index(b"\r\n\r\n", head.end()) + 4
        pos = start + last - first + 1
        parts[first] = body[start:pos]


def fields(header):
    """Parse the header fields of a bag record."""
    out, i = {}, 0
    while i < len(header):
        size = struct.unpack_from("<I", header, i)[0]
        key, value = header[i + 4:i + 4 + size].split(b"=", 1)
        out[key.decode()] = value
        i += 4 + size
    return out


def record(buf, i):
    """Read the record at offset i; return header fields, data and the next offset."""
    size = struct.unpack_from("<I", buf, i)[0]
    head = fields(buf[i + 4:i + 4 + size])
    i += 4 + size
    size = struct.unpack_from("<I", buf, i)[0]
    return head, buf[i + 4:i + 4 + size], i + 4 + size


def fetch_all(url, spans, max_ranges=60, max_bytes=2_000_000):
    """Download the spans [(first, last)] in groups; return {first: bytes}."""
    # The server joins ranges that touch, so spans that touch are joined here first.
    joined = []
    for span in sorted(spans):
        if joined and joined[-1][-1][1] + 1 == span[0]:
            joined[-1].append(span)
        else:
            joined.append([span])
    groups, size = [[]], 0
    for part in joined:
        length = part[-1][1] - part[0][0] + 1
        if groups[-1] and (len(groups[-1]) >= max_ranges or size + length > max_bytes):
            groups.append([])
            size = 0
        groups[-1].append(part)
        size += length
    out = {}
    for group in groups:
        if not group:
            continue
        got = request(url, [(p[0][0], p[-1][1]) for p in group])[0]
        for part in group:
            base = part[0][0]
            out.update({a: got[base][a - base:b - base + 1] for a, b in part})
    return out


def stamp(data):
    """Return the float seconds of a message header stamp and the offset after the header."""
    _, sec, nsec, size = struct.unpack_from("<IIII", data, 0)
    return sec + nsec * 1e-9, 16 + size


def read_image(data):
    """Decode a mono8 sensor_msgs/Image."""
    when, i = stamp(data)
    height, width, size = struct.unpack_from("<III", data, i)
    encoding = data[i + 12:i + 12 + size]
    step = struct.unpack_from("<I", data, i + 13 + size)[0]
    if encoding != b"mono8" or step != width:
        raise SystemExit(f"[fetch] unexpected image format {encoding} {step}")
    pixels = np.frombuffer(data, np.uint8, height * width, i + 21 + size)
    return when, pixels.reshape(height, width).copy()


def read_events(data):
    """Decode a dvs_msgs/EventArray: float seconds, x, y, polarity (+1/-1)."""
    _, i = stamp(data)
    count = struct.unpack_from("<I", data, i + 8)[0]
    raw = np.frombuffer(data, RAW, count, i + 12)
    return raw["sec"] + raw["nsec"] * 1e-9, raw


class Bag:
    """The index of one remote bag."""

    def __init__(self, url):
        self.url = url
        head, total = request(url, [(0, 4200)])
        self.end = struct.unpack("<Q", record(head[0], len(MAGIC))[0]["index_pos"])[0]
        spans = [(a, min(a + 999_999, total - 1)) for a in range(self.end, total, 1_000_000)]
        with concurrent.futures.ThreadPoolExecutor(THREADS) as pool:
            tail = b"".join(pool.map(lambda s: request(url, [s])[0][s[0]], spans))
        i = 0
        topics, self.chunks = {}, []
        while i < len(tail):
            items, data, i = record(tail, i)
            if items["op"] == b"\x07":
                topics[items["topic"].decode()] = struct.unpack("<I", items["conn"])[0]
            elif items["op"] == b"\x06":
                start, stop = (a + b * 1e-9 for a, b in (struct.unpack("<II", items[k])
                                                        for k in ("start_time", "end_time")))
                pos = struct.unpack("<Q", items["chunk_pos"])[0]
                self.chunks.append((pos, start, stop, dict(struct.iter_unpack("<II", data))))
        self.chunks.sort(key=lambda c: c[0])
        self.image, self.event = topics["/davis/left/image_raw"], topics["/davis/left/events"]
        self.before = [0]       # images before each bag chunk
        for chunk in self.chunks:
            self.before.append(self.before[-1] + chunk[3].get(self.image, 0))
        starts = [c[1] for c in self.chunks]
        # File order must be time order, or the image count would not be the frame number.
        if any(c[2] > n + 1e-6 for c, n in zip(self.chunks, starts[1:])):
            print("[fetch] note: some bag chunks overlap in time", flush=True)

    def messages(self, first, last):
        """Return [(conn, frame number or -1, time, (first, last byte))] of bag chunks."""
        spans, base = [], {}
        for n in range(first, last + 1):
            pos, _, _, counts = self.chunks[n]
            stop = self.chunks[n + 1][0] if n + 1 < len(self.chunks) else self.end
            start = stop - sum(55 + 12 * c for c in counts.values())
            spans.append((start, stop - 1))
            base[start] = (pos + CHUNK_HEAD, n)
        out = []
        for start, data in sorted(fetch_all(self.url, spans).items()):
            i, entries = 0, []
            while i < len(data):
                items, body, i = record(data, i)
                if items["op"] != b"\x04":
                    raise SystemExit("[fetch] unexpected record in the bag index")
                conn = struct.unpack("<I", items["conn"])[0]
                entries += [(off, conn, sec + nsec * 1e-9)
                            for sec, nsec, off in struct.iter_unpack("<III", body)]
            entries.sort()
            origin, n = base[start]
            stops = [e[0] for e in entries[1:]] + [start - origin]
            frame = self.before[n]
            for (off, conn, when), stop in zip(entries, stops):
                if conn in (self.image, self.event):
                    out.append((conn, frame if conn == self.image else -1, when,
                                (origin + off, origin + stop - 1)))
                    frame += conn == self.image
        return out


def build(bag, number, path):
    """Download one chunk and write it in the authors' format."""
    want = range(number * FRAMES, (number + 1) * FRAMES + 1)
    first = bisect.bisect_right(bag.before, want[0]) - 1
    last = bisect.bisect_right(bag.before, want[-1]) - 1
    low, high = bag.chunks[first][1] - 0.3, bag.chunks[last][2] + 0.5
    while first > 0 and bag.chunks[first - 1][2] > low:
        first -= 1
    while last + 1 < len(bag.chunks) and bag.chunks[last + 1][1] < high:
        last += 1
    entries = bag.messages(first, last)
    images = sorted(e for e in entries if e[1] in want)
    t0, t1 = images[0][2], images[-1][2]
    events = [e for e in entries if e[0] == bag.event and t0 - 0.2 < e[2] < t1 + 0.4]
    raw = fetch_all(bag.url, sorted(e[3] for e in images + events))

    def body(entry):
        items, data, _ = record(raw[entry[3][0]], 0)
        if items["op"] != b"\x02" or struct.unpack("<I", items["conn"])[0] != entry[0]:
            raise SystemExit("[fetch] a downloaded record is not the expected message")
        return data

    frames = [read_image(body(e)) for e in images]
    stamps = [f[0] for f in frames]
    if len(frames) != FRAMES + 1 or any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise SystemExit(f"[fetch] {path.name}: wrong frames")
    packets = [read_events(body(e)) for e in sorted(events, key=lambda e: e[3][0])]
    when = np.concatenate([p[0] for p in packets])
    data = np.concatenate([p[1] for p in packets])
    if not when[0] < stamps[0] or not when[-1] >= stamps[-1]:
        raise SystemExit(f"[fetch] {path.name}: the events do not cover the frames")
    # The same rule as event_chunk(): a packet ends at the first event not before the next frame.
    cuts = [int(np.argmax(when >= stamps[0]))]
    for value in stamps[1:]:
        cuts.append(cuts[-1] + 1 + int(np.argmax(when[cuts[-1] + 1:] >= value)))
    chunk = []
    for a, b in zip(cuts, cuts[1:]):
        packet = np.zeros(b - a, OUT)
        packet["timestamp"] = when[a:b] * 1e7
        packet["x"], packet["y"] = data["x"][a:b], data["y"][a:b]
        packet["polarity"] = np.where(data["p"][a:b] > 0, 1, -1)
        chunk.append(packet)
    pictures = np.stack([f[1] for f in frames])
    flow = np.zeros((FRAMES, 2) + pictures.shape[1:], np.uint8)
    result = {"images": pictures, "events": chunk, "timestamps": np.array(stamps) * 1e7,
              "accelerometers": np.zeros((FRAMES + 1, 3)), "gyroscopes": np.zeros((FRAMES + 1, 3)),
              "optical_flow": flow, "acc_flow": flow}
    temp = path.with_suffix(".tmp")
    with open(temp, "wb") as out:
        pickle.dump(result, out, protocol=4)
    temp.rename(path)
    return sum(len(p) for p in chunk)


def main():
    """Fetch the weights and every chunk of the test split."""
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    root = pathlib.Path(sys.argv[1])
    folder = root / "event_chunks_10t"
    folder.mkdir(parents=True, exist_ok=True)
    weights = root / "v2ce_3d.pt"
    if not weights.exists() or weights.stat().st_size != WEIGHTS_SIZE:
        urllib.request.urlretrieve(WEIGHTS, weights)  # nosec B310 (fixed https URL)
        if weights.stat().st_size != WEIGHTS_SIZE:
            raise SystemExit("[fetch] Google Drive did not return the weights file")
    with open(SPLIT, "rb") as src:
        names = PlainUnpickler(src).load()["test"]
    todo = collections.defaultdict(list)
    for name in names:
        sequence, number = re.fullmatch(r"(\w+)_data_left-(\d+)\.pkl", name).groups()
        if not (folder / name).exists():
            todo[sequence].append((int(number), folder / name))
    for sequence, items in sorted(todo.items()):
        stem = "motorcycle" if sequence == "motorcycle1" else sequence
        bag = Bag(f"{BASE}{stem.rstrip('0123456789')}/{stem}_data.bag")
        print(f"[fetch] {sequence}: {bag.before[-1]} frames, {len(items)} chunks to fetch", flush=True)
        with concurrent.futures.ThreadPoolExecutor(THREADS) as pool:
            counts = list(pool.map(lambda item, bag=bag: build(bag, *item), sorted(items)))
        print(f"[fetch] {sequence}: {sum(counts)} events, {_bytes[0] / 1e9:.2f} GB received", flush=True)
    print(f"[fetch] {len(names)} test chunks in {folder}")


if __name__ == "__main__":
    main()
