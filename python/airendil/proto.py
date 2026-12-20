"""Binary frame protocol shared with firmware/common/airendil_proto.h and the Android app.

Frame: A5 5A | type u8 | len u16 | payload | crc16 (CCITT-FALSE over type,len,payload).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

T_CSI, T_ECG, T_SYNC, T_LOG, T_HELLO = 1, 2, 3, 4, 5
T_HOST, T_BAND = 6, 7     # written by the recorder (Mac or phone), never by the firmware
MAGIC = b"\xa5\x5a"

CSI_HDR = struct.Struct("<QIbbBBHH")      # t_us rx_ts rssi nf ch flags seq n
ECG_HDR = struct.Struct("<QIB")           # t_us first_idx count
SYNC = struct.Struct("<QIB")              # t_us edge_idx level
HELLO = struct.Struct("<BHBBHHI")         # role fw ch ecg csi_rate ecg_rate dropped
HOST = struct.Struct("<QQ")               # host wall clock (Unix ms), latest CSI t_us seen by the host
BAND = struct.Struct("<QHB")              # host wall clock (Unix ms), HR bpm, n RR values (u16, 1/1024 s) follow


def crc16(data: bytes, crc: int = 0xFFFF) -> int:
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def build_frame(ftype: int, payload: bytes) -> bytes:
    body = struct.pack("<BH", ftype, len(payload)) + payload
    return MAGIC + body + struct.pack("<H", crc16(body))


class FrameParser:
    """Incremental parser. feed(bytes) -> list of (type, payload). Resyncs on bad CRC."""

    def __init__(self):
        self.buf = bytearray()
        self.bad_crc = 0
        self.frames = 0

    def feed(self, data: bytes):
        self.buf += data
        out = []
        b = self.buf
        i = 0
        while True:
            j = b.find(MAGIC, i)
            if j < 0:
                i = max(len(b) - 1, i)
                break
            if len(b) - j < 7:
                i = j
                break
            ftype = b[j + 2]
            ln = b[j + 3] | (b[j + 4] << 8)
            if ln > 2048 or ftype not in (1, 2, 3, 4, 5, 6, 7):
                i = j + 1
                continue
            end = j + 5 + ln + 2
            if len(b) < end:
                i = j
                break
            body = bytes(b[j + 2:j + 5 + ln])
            crc = b[end - 2] | (b[end - 1] << 8)
            if crc16(body) != crc:
                self.bad_crc += 1
                i = j + 1
                continue
            out.append((ftype, bytes(b[j + 5:j + 5 + ln])))
            self.frames += 1
            i = end
        del b[:i]
        return out


def csi_amplitude(raw: bytes) -> np.ndarray:
    """int8 pairs [imag, real] -> amplitude per subcarrier (float32)."""
    v = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    im, re = v[0::2], v[1::2]
    return np.sqrt(im * im + re * re)


@dataclass
class Session:
    csi_t: np.ndarray            # seconds (device clock)
    csi_seq: np.ndarray
    csi_rssi: np.ndarray
    csi_amp: np.ndarray          # [N, K]
    ecg_read_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ecg_first_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    ecg_count: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    ecg: np.ndarray = field(default_factory=lambda: np.zeros(0))
    sync_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    sync_level: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    logs: list = field(default_factory=list)
    hellos: list = field(default_factory=list)
    host_wall: np.ndarray = field(default_factory=lambda: np.zeros(0))   # Unix s
    host_dev: np.ndarray = field(default_factory=lambda: np.zeros(0))    # device s
    band_wall: np.ndarray = field(default_factory=lambda: np.zeros(0))
    band_hr: np.ndarray = field(default_factory=lambda: np.zeros(0))
    bad_crc: int = 0
    restarts: int = 0


def parse_bytes(data: bytes) -> Session:
    p = FrameParser()
    frames = p.feed(data)
    ct, cs, cr, ca = [], [], [], []
    et, ef, ec, ev = [], [], [], []
    st, sl, logs, hellos = [], [], [], []
    hw, hd, bw, bh = [], [], [], []
    kmax = 0
    # The RX board restarts when a host opens its port (DTR/RTS), after first flushing
    # packets it buffered earlier. Its clock then jumps back. Keep only frames after the
    # last restart: every frame is tagged with the epoch it arrived in.
    epoch, last_t = 0, None
    ep_csi, ep_host = [], []
    for ftype, pl in frames:
        if ftype == T_CSI:
            t_now = CSI_HDR.unpack_from(pl)[0] * 1e-6
            if last_t is not None and t_now < last_t - 1.0:
                epoch += 1
            last_t = t_now
        if ftype == T_CSI:
            t_us, rx_ts, rssi, nf, ch, flags, seq, n = CSI_HDR.unpack_from(pl)
            raw = pl[CSI_HDR.size:CSI_HDR.size + n]
            amp = csi_amplitude(raw)
            if flags & 1 and len(amp) >= 2:      # first word invalid -> first 2 subcarriers
                amp[:2] = 0
            kmax = max(kmax, len(amp))
            ct.append(t_us * 1e-6); cs.append(seq); cr.append(rssi); ca.append(amp); ep_csi.append(epoch)
        elif ftype == T_ECG:
            t_us, first, cnt = ECG_HDR.unpack_from(pl)
            vals = np.frombuffer(pl[ECG_HDR.size:ECG_HDR.size + 4 * cnt], dtype="<i4")
            et.append(t_us * 1e-6); ef.append(first); ec.append(cnt); ev.append(vals)
        elif ftype == T_SYNC:
            t_us, idx, lvl = SYNC.unpack_from(pl)
            st.append(t_us * 1e-6); sl.append(lvl)
        elif ftype == T_LOG:
            logs.append(pl.decode(errors="replace"))
        elif ftype == T_HELLO:
            hellos.append(HELLO.unpack_from(pl))
        elif ftype == T_HOST:
            w, d = HOST.unpack_from(pl)
            hw.append(w * 1e-3); hd.append(d * 1e-6); ep_host.append(epoch)
        elif ftype == T_BAND:
            w, hr, _ = BAND.unpack_from(pl)
            bw.append(w * 1e-3); bh.append(hr)
    restarts = epoch
    if epoch:
        kc = [i for i, e in enumerate(ep_csi) if e == epoch]
        ct = [ct[i] for i in kc]; cs = [cs[i] for i in kc]; cr = [cr[i] for i in kc]; ca = [ca[i] for i in kc]
        kh = [i for i, e in enumerate(ep_host) if e == epoch]
        hw = [hw[i] for i in kh]; hd = [hd[i] for i in kh]
    amp = np.zeros((len(ca), kmax), np.float32)
    for i, a in enumerate(ca):
        amp[i, :len(a)] = a
    return Session(
        csi_t=np.array(ct), csi_seq=np.array(cs, int), csi_rssi=np.array(cr, int), csi_amp=amp,
        ecg_read_t=np.array(et), ecg_first_idx=np.array(ef, int), ecg_count=np.array(ec, int),
        ecg=np.concatenate(ev).astype(np.float64) if ev else np.zeros(0),
        sync_t=np.array(st), sync_level=np.array(sl, int), logs=logs, hellos=hellos,
        host_wall=np.array(hw), host_dev=np.array(hd), band_wall=np.array(bw), band_hr=np.array(bh, float),
        bad_crc=p.bad_crc, restarts=restarts,
    )


def load_session(path) -> Session:
    with open(path, "rb") as f:
        return parse_bytes(f.read())
