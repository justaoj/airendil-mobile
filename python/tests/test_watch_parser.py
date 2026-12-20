"""python3 tests/test_watch_parser.py : checks the Health export parser on English,
Korean and 24-hour time formats, and across midnight."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from airendil.watch import coverage, read_beat_records  # noqa: E402

XML = """<?xml version="1.0" encoding="UTF-8"?>
<HealthData locale="en_KR">
 <Record type="HKQuantityTypeIdentifierHeartRateVariabilitySDNN" sourceName="JJ Watch" unit="ms"
   startDate="2026-12-06 21:00:00 +0900" endDate="2026-12-06 21:01:00 +0900" value="40">
  <HeartRateVariabilityMetadataList>
   <InstantaneousBeatsPerMinute bpm="60" time="9:00:01.25 PM"/>
   <InstantaneousBeatsPerMinute bpm="61" time="9:00:02.23 PM"/>
  </HeartRateVariabilityMetadataList>
 </Record>
 <Record type="HKQuantityTypeIdentifierHeartRateVariabilitySDNN" sourceName="JJ Watch" unit="ms"
   startDate="2026-12-06 23:59:30 +0900" endDate="2026-12-07 00:00:30 +0900" value="40">
  <HeartRateVariabilityMetadataList>
   <InstantaneousBeatsPerMinute bpm="60" time="오후 11:59:59.50"/>
   <InstantaneousBeatsPerMinute bpm="60" time="오전 12:00:00.50"/>
   <InstantaneousBeatsPerMinute bpm="60" time="00:00:01.50"/>
  </HeartRateVariabilityMetadataList>
 </Record>
 <Record type="HKQuantityTypeIdentifierHeartRate" value="60" startDate="2026-12-06 21:00:00 +0900" endDate="2026-12-06 21:00:00 +0900"/>
</HealthData>"""


def main():
    p = os.path.join(tempfile.mkdtemp(), "export.xml")
    open(p, "w").write(XML)
    recs = list(read_beat_records(p))
    assert len(recs) == 2, recs
    b1 = recs[0][3]
    assert abs(b1[1] - b1[0] - 0.98) < 1e-6, b1
    b2 = recs[1][3]
    assert abs(b2[1] - b2[0] - 1.0) < 1e-6 and abs(b2[2] - b2[1] - 1.0) < 1e-6, b2
    import datetime as dt
    t0 = dt.datetime(2026, 12, 6, 21, 0, 1, 250000, tzinfo=dt.timezone(dt.timedelta(hours=9))).timestamp()
    assert abs(b1[0] - t0) < 1e-6
    assert coverage(b1) == []          # < 20 s: not counted
    print("watch parser OK")


if __name__ == "__main__":
    main()
