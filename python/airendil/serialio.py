"""USB serial helpers (pyserial). The RX board enumerates as /dev/cu.usbmodem* on macOS."""
from __future__ import annotations

import sys
import time

ESPRESSIF_VID = 0x303A


def find_ports():
    from serial.tools import list_ports
    out = []
    for p in list_ports.comports():
        out.append((p.device, p.vid, p.pid, p.description, p.vid == ESPRESSIF_VID))
    return out


def auto_port():
    esp = [p[0] for p in find_ports() if p[4]]
    if not esp:
        sys.exit("No ESP32-S3 (VID 303A) found. Plug the RX board in, or pass --port.")
    if len(esp) > 1:
        print("Several ESP32 ports:", esp, "-> using", esp[0], "(pass --port to choose)")
    return esp[0]


def open_port(port):
    import serial
    s = serial.Serial()
    s.port = port
    s.baudrate = 921600          # ignored by USB-Serial-JTAG, kept for UART bridges
    s.timeout = 0.05
    s.dtr = False                # DTR/RTS toggles can reset the ESP32-S3
    s.rts = False
    s.open()
    return s


def read_for(port, seconds, on_chunk=None):
    s = open_port(port)
    buf = bytearray()
    t0 = time.time()
    try:
        while time.time() - t0 < seconds:
            b = s.read(65536)
            if b:
                buf += b
                if on_chunk:
                    on_chunk(b)
    finally:
        s.close()
    return bytes(buf)
