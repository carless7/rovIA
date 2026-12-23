"""Download only the parts of AI4Mars 0.6 that martIA needs.

The official archive is a single 16 GB zip on Zenodo. The server accepts HTTP range requests, so we read the
zip index first and then fetch just the selected files. Every file is checked against its CRC-32.

Usage:
    python scripts/download_ai4mars.py labels masks test mer
    python scripts/download_ai4mars.py images            # about 6 GB
    python scripts/download_ai4mars.py images --sample 300

Dataset: https://zenodo.org/records/15995036 (CC BY 4.0). Only the standard library is used.
"""

from __future__ import annotations

import argparse
import random
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

URL = "https://zenodo.org/api/records/15995036/files/ai4mars-dataset-merged-0.6.zip/content"
SIZE = 16_232_481_989
ROOT = "ai4mars-dataset-merged-0.6/"
NCAM = ROOT + "msl/ncam/"
MER = ROOT + "mer/"
M2020 = ROOT + "m2020/"

# group -> list of (prefix inside the zip, folder under the output directory)
GROUPS: dict[str, list[tuple[str, str]]] = {
    "labels": [(NCAM + "labels/train/", "msl/labels_train")],
    "test": [(NCAM + f"labels/test/masked-gold-min{k}-100agree/", f"msl/labels_test_min{k}") for k in (1, 2, 3)],
    "masks": [(NCAM + "images/mxy/", "msl/rover_mask"), (NCAM + "images/rng-30m/", "msl/range_mask")],
    "images": [(NCAM + "images/edr/", "msl/images")],
    "mer": [
        (MER + "images/test/", "mer/images"),
        (MER + "labels/test/masked-gold-min1-100agree/", "mer/labels_test_min1"),
        (MER + "labels/test/masked-gold-min2-100agree/", "mer/labels_test_min2"),
        (MER + "labels/test/masked-gold-min3-100agree/", "mer/labels_test_min3"),
    ],
    "m2020_labels": [(M2020 + "labels/NAV/", "m2020/labels_nav")],
    "m2020_images": [(M2020 + "images/ncam/", "m2020/images"), (M2020 + "images/HAFIQ/", "m2020/images")],
}
SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class Entry:
    name: str
    method: int
    crc: int
    csize: int
    offset: int
    header: int  # length of name and extra field in the index


def fetch(start: int, end: int, retries: int = 6) -> bytes:
    """Bytes start..end, both included."""
    for attempt in range(retries):
        try:
            request = urllib.request.Request(
                URL, headers={"Range": f"bytes={start}-{end}", "User-Agent": "zip-range-reader"}
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status != 206:
                    raise OSError(f"expected a partial response, got {response.status}")
                data = response.read()
            if len(data) != end - start + 1:
                raise OSError("incomplete response")
            return data
        except (OSError, urllib.error.URLError) as error:
            if attempt == retries - 1:
                raise
            wait = 5 * 2**attempt
            print(f"  retry in {wait}s: {error}", file=sys.stderr, flush=True)
            time.sleep(wait)
    raise AssertionError("unreachable")


def read_index() -> list[Entry]:
    tail = fetch(SIZE - 65536, SIZE - 1)
    pos = tail.rfind(b"PK\x06\x06")
    _, size, offset = struct.unpack("<QQQ", tail[pos + 32 : pos + 56])
    index = fetch(offset, offset + size - 1)
    entries, p = [], 0
    while index[p : p + 4] == b"PK\x01\x02":
        method = struct.unpack("<H", index[p + 10 : p + 12])[0]
        crc, csize, usize, nlen, xlen, clen = struct.unpack("<IIIHHH", index[p + 16 : p + 34])
        local = struct.unpack("<I", index[p + 42 : p + 46])[0]
        name = index[p + 46 : p + 46 + nlen].decode("utf-8", "replace")
        extra = index[p + 46 + nlen : p + 46 + nlen + xlen]
        p += 46 + nlen + xlen + clen
        q = 0
        while q + 4 <= len(extra):  # zip64 fields hold the values that do not fit in 32 bits
            tag, length = struct.unpack("<HH", extra[q : q + 4])
            if tag == 1:
                values = list(struct.unpack(f"<{length // 8}Q", extra[q + 4 : q + 4 + length // 8 * 8]))
                if usize == 0xFFFFFFFF:
                    values.pop(0)
                if csize == 0xFFFFFFFF:
                    csize = values.pop(0)
                if local == 0xFFFFFFFF:
                    local = values.pop(0)
            q += 4 + length
        if not name.endswith("/"):
            entries.append(Entry(name, method, crc, csize, local, nlen + xlen))
    return entries


def spans(entries: list[Entry], max_bytes: int = 24 << 20, max_gap: int = 256 << 10) -> list[list[Entry]]:
    """Group neighbouring files so that one request fetches many of them."""
    groups: list[list[Entry]] = []
    for entry in sorted(entries, key=lambda e: e.offset):
        if groups:
            first, last = groups[-1][0], groups[-1][-1]
            gap = entry.offset - (last.offset + last.csize)
            if gap <= max_gap and entry.offset + entry.csize - first.offset <= max_bytes:
                groups[-1].append(entry)
                continue
        groups.append([entry])
    return groups


def extract(group: list[Entry], targets: dict[str, Path]) -> int:
    start = group[0].offset
    end = min(SIZE - 1, max(e.offset + 30 + e.header + 512 + e.csize for e in group))
    blob = fetch(start, end)
    for entry in group:
        p = entry.offset - start
        if blob[p : p + 4] != b"PK\x03\x04":
            raise OSError(f"bad local header: {entry.name}")
        nlen, xlen = struct.unpack("<HH", blob[p + 26 : p + 30])
        body = blob[p + 30 + nlen + xlen : p + 30 + nlen + xlen + entry.csize]
        data = zlib.decompress(body, -15) if entry.method == 8 else body
        if zlib.crc32(data) != entry.crc:
            raise OSError(f"checksum mismatch: {entry.name}")
        target = targets[entry.name]
        partial = target.with_name(target.name + ".part")
        partial.write_bytes(data)
        partial.replace(target)
    return len(blob)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("groups", nargs="+", choices=sorted(GROUPS))
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--sample", type=int, help="only this many random files per folder")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    print("reading the zip index", flush=True)
    index = read_index()
    targets: dict[str, Path] = {}
    wanted: list[Entry] = []
    for group in args.groups:
        for prefix, folder in GROUPS[group]:
            out = args.out / folder
            out.mkdir(parents=True, exist_ok=True)
            found = [
                e
                for e in index
                if e.name.startswith(prefix)
                and "/" not in e.name[len(prefix) :]
                and PurePosixPath(e.name).suffix.lower() in SUFFIXES
            ]
            if args.sample and len(found) > args.sample:
                found = random.Random(0).sample(sorted(found, key=lambda e: e.name), args.sample)
            for entry in found:
                target = out / PurePosixPath(entry.name).name  # base name only: never trust paths in a zip
                targets[entry.name] = target
                if not target.exists():
                    wanted.append(entry)
            print(f"{group}: {len(found)} files -> {out}", flush=True)

    total = sum(e.csize for e in wanted)
    print(f"to download: {len(wanted)} files, {total / 1e6:.0f} MB", flush=True)
    done, lock, start, last = 0, threading.Lock(), time.time(), 0.0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(extract, group, targets) for group in spans(wanted)]
        for future in as_completed(futures):
            with lock:
                done += future.result()
            if time.time() - last > 15:
                last = time.time()
                print(f"  {done / 1e6:.0f} MB, {done / 1e6 / (last - start):.1f} MB/s", flush=True)
    missing = [str(t) for t in targets.values() if not t.exists()]
    if missing:
        sys.exit(f"{len(missing)} files are missing, for example {missing[0]}")
    print(f"done: {len(targets)} files ready in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
