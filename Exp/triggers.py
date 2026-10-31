"""
Shared TTL trigger module, imported by each independent task script.

The Arduino (sEEG_trigger.ino) does NOT distinguish event types: it just
pulses TRIGGER_PIN HIGH for ~5 ms upon receiving ANY byte over serial.
Therefore ALL event-type information must live in that script's own
behavioural log (timing_utils.BehaviouralLogger); the serial write
timestamp recorded here is what gets cross-referenced against that log
and against the Natus DC/TTL channel offline.

Each TriggerBox is constructed with the SAME clock instance the calling
task script uses for its own BehaviouralLogger, so TTL-send timestamps
and behavioural-log timestamps stay on one consistent timeline within
that script's own run, even though the clock itself is local to that
script rather than shared globally across scripts.
"""
import serial
import time


class TriggerBox:
    def __init__(self, port, clock, baudrate=115200, logger=None, dummy=False):
        """
        port      : serial port string, e.g. 'COM5' (Windows) or
                    '/dev/ttyACM0' (Linux)
        clock     : the psychopy.core.Clock() instance created by the
                    calling script (via timing_utils.make_clock()); used
                    only to timestamp the trigger send, matching that
                    script's own behavioural log.
        logger    : a timing_utils.BehaviouralLogger instance; every
                    trigger send is mirrored into that script's own
                    behavioural CSV so trigger events are always visible
                    in the trial log too.
        dummy     : if True, skip actual serial I/O (for code testing on
                    a PC without the Arduino attached).
        """
        self.dummy = dummy
        self.logger = logger
        self.clock = clock
        self._closed = False
        if not dummy:
            self.ser = serial.Serial(port, baudrate, timeout=0)
            time.sleep(2.0)  # allow Arduino auto-reset/boot to complete
        else:
            self.ser = None

    def send(self, block="", trial="", event="", value=1):
        """
        Sends a single byte to the Arduino, which pulses TRIGGER_PIN HIGH
        for 5 ms. Logs the exact clock time of the write call (relative
        to this script's own clock) so the pulse can be aligned to the
        Natus recording afterward.
        """
        t = self.clock.getTime()
        if not self.dummy:
            self.ser.write(bytes([value]))
        if self.logger is not None:
            self.logger.log(block=block, trial=trial,
                             event=f"TTL_{event}", value=value)
        return t

    def close(self):
        """
        Safe to call more than once -- a second call is a harmless
        no-op. This matters because an ESCAPE-triggered abort and the
        script's own final cleanup could otherwise both try to close
        the same serial port, which is unnecessary even if generally
        tolerated by pyserial.
        """
        if self._closed:
            return
        self._closed = True
        if not self.dummy and self.ser is not None:
            try:
                self.ser.close()
            except Exception as e:
                print(f"[triggers] close() warning (safe to ignore): {e}")
