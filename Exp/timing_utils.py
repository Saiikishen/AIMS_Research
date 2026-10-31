"""
Shared timing/logging utilities, imported by each independent task
script (resting_state.py, wordlist_recall.py, autobiographical_recall.py).

Each task script is run on its own (Spyder 'Run file' / F5) and creates
ITS OWN local clock via make_clock() -- there is no shared global clock
across scripts. What IS shared and kept uniform across every script is
the FORMAT of time registration:

    - clock_time : seconds since that script's own onset (core.Clock(),
                    started the moment the script begins), used to align
                    behavioural events to that script's own TTL pulses.
    - wall_time  : absolute epoch seconds (time.time()), used to cross-
                    check against the Natus system clock / other scripts
                    if multiple tasks are run back-to-back on the same day.

Every log filename also carries the exact generation timestamp so runs
never overwrite each other and can be resequenced afterwards using
wall_time.
"""
from psychopy import core
import csv
import os
import time
from datetime import datetime


def make_clock():
    """Create a fresh, script-local timing clock. Call once per task
    script, right before the task actually starts (after the subject/
    day dialog), and pass the same instance into TriggerBox and
    BehaviouralLogger for that script."""
    return core.Clock()


def timestamp_str():
    """Uniform generation-time string used in every log/audio filename."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


class BehaviouralLogger:
    """
    Minimal, uniform CSV logger used identically by every task script.
    Every row: block, trial, event, value, clock_time, wall_time

    - clock_time -> clock.getTime(), relative to THIS script's own start
                    (matches this script's own TTL sends).
    - wall_time  -> time.time(), absolute epoch seconds, for cross-
                    checking against other scripts / the Natus clock.
    """

    def __init__(self, filepath, clock, fieldnames=None):
        self.filepath = filepath
        self.clock = clock
        self._closed = False
        self.fieldnames = fieldnames or [
            "block", "trial", "event", "value", "clock_time", "wall_time"
        ]
        write_header = not os.path.exists(filepath)
        self._f = open(filepath, "a", newline="")
        self._writer = csv.DictWriter(self._f, fieldnames=self.fieldnames)
        if write_header:
            self._writer.writeheader()
            self._f.flush()

    def log(self, block, trial, event, value=""):
        if self._closed:
            return
        row = {
            "block": block,
            "trial": trial,
            "event": event,
            "value": value,
            "clock_time": f"{self.clock.getTime():.6f}",
            "wall_time": f"{time.time():.6f}",
        }
        self._writer.writerow(row)
        self._f.flush()

    def close(self):
        """Safe to call more than once -- a second call is a harmless
        no-op, and log() after close() is silently ignored rather than
        raising on an already-closed file handle."""
        if self._closed:
            return
        self._closed = True
        try:
            self._f.close()
        except Exception as e:
            print(f"[timing_utils] close() warning (safe to ignore): {e}")
