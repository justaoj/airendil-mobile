#!/bin/bash
# AIRENDIL test runner. Run from Terminal:  cd ~/Desktop/airendil/python && ./run_test.sh <test> ...
#   ./run_test.sh check                               link (10 s) + breathing check (60 s)
#   ./run_test.sh rec <session> <condition> <rx_chest_cm>       position A, 16-min Breathe/Reflect/Breathe plan
#   ./run_test.sh deployed <session> <condition> <rx_chest_cm>  position B (both under the desk), same plan
# condition: rest | exercise | caffeine | work      (DAY defaults to 2; override: DAY=3 ./run_test.sh ...)
# --distance-cm is the TX-RX spacing (35 cm); RX-to-chest goes into session_notes.md.
cd "$(dirname "$0")" || exit 1
source .venv/bin/activate || { echo "no .venv in python/"; exit 1; }
DAY=${DAY:-2}
ls /dev/cu.usbmodem* 2>/dev/null || { echo "RX not found: plug the RX board into the Mac"; exit 1; }
case "$1" in
  check)
    python3 -m airendil.devtest link --seconds 10
    sleep 5
    echo; echo ">>> sit still, hands on the desk, breathe normally for 60 s <<<"
    python3 -m airendil.devtest breath --seconds 60
    echo; echo "=== DONE: tell Claude \"done check\" and paste the PASS/FAIL lines above ==="
    ;;
  rec|deployed)
    S=$2; COND=$3; CHEST=$4
    if [ -z "$S" ] || [ -z "$COND" ] || [ -z "$CHEST" ]; then echo "usage: ./run_test.sh $1 <session> <condition> <rx_chest_cm>"; exit 1; fi
    NAME=day${DAY}_s$S
    [ -e ../data/raw/$NAME.bin ] && { echo "$NAME already exists: use another session number"; exit 1; }
    POS="A close-up"; [ "$1" = deployed ] && POS="B under desk"
    echo ">>> $NAME | $POS | $COND | RX-to-chest $CHEST cm"
    echo ">>> Start BREATHE on the watch when the cue appears (at 0 s). Hands still between cues."
    python3 -m airendil.record --day "$DAY" --session "$S" --session-plan --distance-cm 35
    echo "$(date '+%F %T') | $NAME | position: $POS | condition: $COND | TX-RX: 35 cm | RX-to-chest: $CHEST cm" >> ../data/raw/session_notes.md
    echo; echo "=== DONE: tell Claude \"done $NAME\" ==="
    ;;
  *) sed -n 2,8p "$0" ;;
esac
