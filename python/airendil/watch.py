"""Apple Watch ground truth: beat times from an Apple Health export.

During a Mindfulness session (Reflect or Breathe) the watch stores each heartbeat
(PPG pulse arrival at the wrist) with 10 ms resolution. Health -> profile -> Export All
Health Data gives export.zip; those beats sit in export.xml as
<InstantaneousBeatsPerMinute bpm=".." time=".."/> under heart-rate-variability records.

    python3 -m airendil.watch --export ~/Downloads/export.zip --list            # what is there (test T4)
    python3 -m airendil.watch --export ~/Downloads/export.zip --data ../data/raw   # write *.beats.json

For every recording day*_s*.bin with host-clock frames, writes day*_s*.beats.json:
{"source": "apple_watch", "beats_wall": [Unix s...], "coverage": [[start, end], ...]}
Coverage = stretches of consecutive beats without a gap > 2.5 s; only those stretches
are used for training and scoring.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import zipfile
import xml.etree.ElementTree as ET

import numpy as np

from .proto import load_session

GAP_S = 2.5
_TIME = re.compile(r"(?P<a1>AM|PM|am|pm|오전|오후)?\s*(?P<h>\d{1,2}):(?P<m>\d{2}):(?P<s>\d{2}(?:[.,]\d+)?)\s*(?P<a2>AM|PM|am|pm|오전|오후)?")


def _parse_date(s):
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S %z")


def _time_of_day(s):
    m = _TIME.search(s)
    if not m:
        raise ValueError(f"unknown time format: {s!r}")
    h, mi = int(m["h"]), int(m["m"])
    sec = float(m["s"].replace(",", "."))
    ap = (m["a1"] or m["a2"] or "").upper()
    if ap in ("PM", "오후") and h < 12:
        h += 12
    if ap in ("AM", "오전") and h == 12:
        h = 0
    return h, mi, sec


def _open_xml(path):
    if path.endswith(".zip"):
        z = zipfile.ZipFile(path)
        xmls = [i for i in z.infolist() if i.filename.endswith(".xml") and "cda" not in i.filename.lower()]
        if not xmls:
            raise SystemExit("no export xml inside the zip")
        return z.open(max(xmls, key=lambda i: i.file_size))
    return open(path, "rb")


def read_beat_records(path, since=None):
    """Yield (start, end, source, beats_unix[]) for every record that carries beat times."""
    with _open_xml(path) as f:
        for ev, el in ET.iterparse(f, events=("end",)):
            if el.tag != "Record":
                continue
            lst = el.find("HeartRateVariabilityMetadataList")
            if lst is None:
                el.clear()
                continue
            start, end = _parse_date(el.get("startDate")), _parse_date(el.get("endDate"))
            if since and end < since:
                el.clear()
                continue
            beats = []
            for b in lst.findall("InstantaneousBeatsPerMinute"):
                h, mi, sec = _time_of_day(b.get("time"))
                cand = start.replace(hour=h, minute=mi, second=0, microsecond=0) + dt.timedelta(seconds=sec)
                # pick the calendar day that puts the beat inside the record (midnight crossing)
                for shift in (0, 1, -1):
                    c = cand + dt.timedelta(days=shift)
                    if start - dt.timedelta(minutes=5) <= c <= end + dt.timedelta(minutes=5):
                        beats.append(c.timestamp())
                        break
            if beats:
                yield start, end, el.get("sourceName", "?"), np.array(sorted(beats))
            el.clear()


def coverage(beats):
    if len(beats) == 0:
        return []
    cut = np.flatnonzero(np.diff(beats) > GAP_S)
    starts = np.r_[beats[0], beats[cut + 1]]
    ends = np.r_[beats[cut], beats[-1]]
    return [[float(a), float(b)] for a, b in zip(starts, ends) if b - a > 20]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, help="export.zip or export.xml from the Health app")
    ap.add_argument("--data", default="../data/raw")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--days", type=float, default=14, help="only records from the last N days")
    args = ap.parse_args()
    since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=args.days)
    recs = list(read_beat_records(args.export, since))
    if args.list:
        for st, en, src, b in recs:
            hr = 60 / np.median(np.diff(b)) if len(b) > 2 else float("nan")
            print(f"{st:%Y-%m-%d %H:%M:%S} - {en:%H:%M:%S}  {len(b):4d} beats  "
                  f"HR {hr:5.1f}  coverage {sum(e - s for s, e in coverage(b)) / 60:4.1f} min  [{src}]")
        print(f"{len(recs)} records with beat times in the last {args.days:g} days")
        return
    allb = np.unique(np.concatenate([r[3] for r in recs])) if recs else np.zeros(0)
    for p in sorted(glob.glob(os.path.join(args.data, "day*_s*.bin"))):
        s = load_session(p)
        if len(s.host_wall) < 5:
            print(os.path.basename(p), ": no host-clock frames, skipped")
            continue
        lo, hi = s.host_wall[0], s.host_wall[-1]
        b = allb[(allb >= lo) & (allb <= hi)]
        cov = coverage(b)
        with open(p[:-4] + ".beats.json", "w") as f:
            json.dump({"source": "apple_watch", "beats_wall": b.tolist(), "coverage": cov}, f)
        print(f"{os.path.basename(p)}: {len(b)} beats, {sum(e - s for s, e in cov) / 60:.1f} min covered "
              f"of {(hi - lo) / 60:.1f} min recorded")


if __name__ == "__main__":
    main()
