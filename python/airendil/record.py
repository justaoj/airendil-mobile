"""Record one session of CSI from the RX board, with prompts for the protocol.

    python3 -m airendil.record --day 1 --session 1            # full protocol (~16 min)
    python3 -m airendil.record --day 1 --session 1 --free 5   # 5 min, no prompts

Writes data/raw/day<D>_s<S>.bin (raw frames plus a HOST frame per second that pairs
the Mac's wall clock with the board's clock) and .json (segments in device seconds).
Ground truth comes from Apple Watch Mindfulness sessions; the prompts say when to
start each one (protocol.py). Afterwards export Health data and run airendil.watch.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time

from .proto import CSI_HDR, HELLO, HOST, T_CSI, T_HELLO, T_HOST, FrameParser, build_frame
from .serialio import auto_port, open_port
from .protocol import protocol_segments


class Recorder:
    def __init__(self, port, path):
        self.s = open_port(port)
        self.f = open(path, "wb")
        self.parser = FrameParser()
        self.last_dev_t = None
        self.hello = None
        self.n_csi = 0
        self.stop = False
        self.th = threading.Thread(target=self.loop, daemon=True)
        self.th.start()

    def loop(self):
        last_host = 0.0
        while not self.stop:
            b = self.s.read(65536)
            if not b:
                continue
            wall = time.time()
            for ft, pl in self.parser.feed(b):
                self.f.write(build_frame(ft, pl))       # whole frames only, so HOST frames never split one
                if ft == T_CSI:
                    self.last_dev_t = CSI_HDR.unpack_from(pl)[0] * 1e-6
                    self.n_csi += 1
                elif ft == T_HELLO:
                    self.hello = HELLO.unpack_from(pl)
            if self.last_dev_t is not None and wall - last_host >= 1.0:
                self.f.write(build_frame(T_HOST, HOST.pack(int(wall * 1e3), int(self.last_dev_t * 1e6))))
                last_host = wall

    def close(self):
        self.stop = True
        self.th.join(1)
        self.s.close()
        self.f.close()


def status(r: Recorder):
    if r.hello:
        role, fw, ch, ecg, cr, er, drop = r.hello
        return f"CSI {cr}/s  dropped {drop}  bad-crc {r.parser.bad_crc}"
    return "waiting for RX board ..."


def paced_cue(rate_hz, t):
    period = 1.0 / rate_hz
    u = (t % period) / period
    return "INHALE  ^^^" if u < 0.4 else "exhale  vvv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--day", type=int, required=True)
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--out", default="../data/raw")
    ap.add_argument("--free", type=float, help="record N minutes without the protocol")
    ap.add_argument("--distance-cm", type=float, default=100)
    ap.add_argument("--paced", type=float, help="test: N s paced breathing at --bpm, then a 20 s hold, then 15 s normal")
    ap.add_argument("--bpm", type=float, default=10)
    ap.add_argument("--session-plan", action="store_true",
                    help="16 min: Breathe 5 min, Reflect 5 min, Breathe 5 min, with prompts and 20 s breath-holds")
    ap.add_argument("--holds", default="", help="free mode: comma list of seconds at which to hold the breath for 20 s, e.g. 90,210")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    name = f"day{args.day}_s{args.session}"
    path = os.path.join(args.out, name + ".bin")
    if os.path.exists(path):
        sys.exit(f"{path} exists; pick another --session")
    port = args.port or auto_port()
    r = Recorder(port, path)
    t_wait = time.time()
    while r.last_dev_t is None:
        if time.time() - t_wait > 10:
            r.close()
            sys.exit("No CSI after 10 s: is the TX board powered and on the same channel?")
        time.sleep(0.1)
    time.sleep(2.0)        # the board restarts when the port opens; let that and the gain lock settle
    cues = []
    if args.session_plan:
        args.free = 16.0
        cues = [(0, "start BREATHE on the watch (5 min)"), (315, "start REFLECT on the watch (5 min)"),
                (630, "start BREATHE on the watch (5 min)")]
        args.holds = "90,210,405,525,720,840"
    if args.paced:
        segs = [("paced", args.paced, args.bpm / 60, f"Follow the cues: {args.bpm:g} breaths/min."),
                ("breath_hold", 20, 0.0, "Breathe out normally, then HOLD."),
                ("recover", 15, None, "Breathe normally.")]
    elif args.free:
        segs = [("free", args.free * 60, None, "Record freely.")]
    else:
        segs = protocol_segments()
    out_segs = []
    print(f"Recording {path}. Sit still, face the line between the boards. Ctrl-C aborts.")
    try:
        for label, dur, rate, prompt in segs:
            print(f"\n=== {label} ({dur:.0f} s) === {prompt}")
            if label == "watch_start":
                print("\a", end="")
            t0 = time.time()
            d0 = r.last_dev_t
            last_cue = None
            fired = set()
            while time.time() - t0 < dur:
                el = time.time() - t0
                cue = paced_cue(rate, el) if rate else None
                if cue and cue != last_cue:
                    print(f"  {cue}")
                    last_cue = cue
                if label == "free":
                    for at, msg in cues:
                        if el >= at and ("cue", at) not in fired:
                            fired.add(("cue", at))
                            print(f"\a\n  ### {msg} ###  ({el:.0f} s in)")
                if label == "free" and args.holds:
                    for h in [float(x) for x in args.holds.split(",") if x]:
                        for at, msg in ((h, "breathe out, then HOLD now (20 s)"), (h + 20, "breathe again")):
                            if el >= at and at not in fired:
                                fired.add(at)
                                print(f"\a\n  >>> {msg} <<<  ({el:.0f} s in)")
                if int(el * 10) % 50 == 0 and not cue:
                    print(f"  {dur - el:5.0f} s left | {status(r)}", end="\r")
                time.sleep(0.1)
            out_segs.append((label, d0, r.last_dev_t))
    except KeyboardInterrupt:
        print("\naborted")
    finally:
        r.close()
        with open(os.path.join(args.out, name + ".json"), "w") as f:
            json.dump({"segments": out_segs, "distance_cm": args.distance_cm, "port": port,
                       "host_time": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
    print(f"\nsaved {path} ({os.path.getsize(path) / 1e6:.1f} MB), {r.n_csi} CSI frames")


if __name__ == "__main__":
    main()
