"""Session protocol (about 16 min), built around three 5-minute Apple Watch
Mindfulness sessions, because the watch stores beat times only inside such sessions.

Each entry: (label, seconds, paced breathing rate in Hz or None, prompt).
"""

WATCH_GAP = 15      # s between watch sessions to start the next one


def protocol_segments():
    seg = []
    seg.append(("watch_start", WATCH_GAP, None, "Start a 5-min Reflect session on the watch now, then sit still."))
    seg.append(("spontaneous", 300, None, "Breathe normally."))
    seg.append(("watch_start", WATCH_GAP, None, "Start the next 5-min Reflect session now."))
    seg.append(("paced_6", 120, 6 / 60, "Follow the cues: 6 breaths/min."))
    seg.append(("paced_10", 120, 10 / 60, "Follow the cues: 10 breaths/min."))
    seg.append(("spontaneous", 60, None, "Breathe normally."))
    seg.append(("watch_start", WATCH_GAP, None, "Start the last 5-min Reflect session now."))
    seg.append(("paced_15", 120, 15 / 60, "Follow the cues: 15 breaths/min."))
    for i in range(3):
        seg.append(("breath_hold", 20, 0.0, "Breathe out normally, then HOLD."))
        seg.append(("recover", 25, None, "Breathe normally."))
    seg.append(("spontaneous", 45, None, "Breathe normally until the watch session ends."))
    return seg
