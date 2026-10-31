"""
Low-level audio recording via psychtoolbox.audio.Stream (PsychPortAudio),
used instead of psychopy.sound.microphone.Microphone.

WHY (mic engine): PsychoPy's high-level Microphone class wraps this exact
same PsychPortAudio driver, but its Python-side DeviceManager has a
reproducible bug where the underlying stream gets marked 'closed' almost
immediately, silently discarding every recorded sample. Calling
psychtoolbox.audio.Stream directly uses the identical low-level
PsychPortAudio engine with none of that wrapper's device-caching logic,
and captures via a background driver thread, so no poll() calls are
needed during the recording window.

WHY (wave, not soundfile): writing with the `soundfile` package failed
with 'LibsndfileError: Format not recognised' even for a guaranteed-valid
single silent PCM_16 frame, indicating a broken/missing libsndfile
binary in the target conda environment. WAV files are written here with
Python's built-in `wave` module instead, which has no external binary
dependency.

WHY close() is idempotent: a real bug was traced to close() being called
twice on the same Stream in one script run (once from an early-abort
path, once from the script's own cleanup block) -- closing an
already-closed PsychPortAudio stream can leave the driver in a bad state
for the NEXT script run in the same Spyder kernel, which was the root
cause of tasks intermittently needing a second attempt to work. close()
now tracks whether it has already run and is a safe no-op if called
again.

Usage (one Stream per script run, reused across trials):
    rec = AudioRecorder(freq=44100, channels=1, max_secs=40)
    rec.start()
    core.wait(30.0)          # or your own PsychoPy event loop
    rec.stop_and_save("recall_list00.wav", expected_secs=30.0)
    # ... repeat start()/stop_and_save() for each subsequent trial ...
    rec.close()               # once, at the very end of the whole script
                               # (safe even if something else already
                               # called it)
"""
import wave
import time
import numpy as np
from psychtoolbox import audio as ptb_audio


class AudioRecorder:
    def __init__(self, freq=44100, channels=1, max_secs=40, device_id=None,
                 open_attempts=3, retry_wait_s=1.0):
        """
        freq          : sample rate in Hz.
        channels      : number of input channels to capture (1 = mono).
        max_secs      : capacity (seconds) of the internal capture
                        buffer; must be >= the longest single recording
                        used in the task, plus a safety margin. The
                        buffer is reset at every start(), so this same
                        Stream can be reused across many trials.
        device_id     : PsychPortAudio device id, or None to let the
                        driver pick the system default capture device.
        open_attempts : if opening the device fails (e.g. because a
                        previous run's stream was not released cleanly),
                        retry this many times before giving up, with a
                        short pause between attempts, instead of the
                        whole script failing outright on a transient
                        device-busy condition.
        retry_wait_s  : seconds to wait between open attempts.
        """
        self.freq = freq
        self.channels = channels
        self.max_secs = max_secs
        self.device_id = device_id
        self._closed = False

        last_err = None
        self.stream = None
        for attempt in range(1, open_attempts + 1):
            try:
                # mode=2 -> audio CAPTURE only, matches
                # PsychPortAudio('Open', ..., 2, ...)
                self.stream = ptb_audio.Stream(device_id=device_id, mode=2,
                                                freq=freq, channels=channels)
                break
            except Exception as e:
                last_err = e
                print(f"[audio_recorder] device open attempt {attempt}/"
                      f"{open_attempts} failed: {e}")
                time.sleep(retry_wait_s)
        if self.stream is None:
            raise RuntimeError(
                "Could not open the audio capture device after "
                f"{open_attempts} attempts. If this persists, restart "
                "the Spyder kernel (Consoles > Restart kernel) before "
                "trying again -- a previous run may have left the audio "
                f"driver in a bad state. Last error: {last_err}")

        # Preallocate the capture buffer once, up front.
        self.stream.get_audio_data(max_secs)

    def start(self):
        """Begin capturing immediately; runs until stop() is called.
        Resets the internal sample-position counter for this trial."""
        self.stream.start(repetitions=0)

    def stop_and_save(self, out_path, expected_secs=None):
        """
        Stops capture and writes everything captured since start() to a
        16-bit PCM WAV file using the stdlib `wave` module. Returns
        (cstarttime, overflow):
          - cstarttime: the driver's estimated absolute system time (in
            psychtoolbox.GetSecs() units) of the FIRST captured sample --
            log this alongside the PsychoPy clock_time of the start()
            call for offline cross-validation against the TTL/Natus trace.
          - overflow: True if the driver had to drop samples because they
            were not retrieved fast enough (should always be False given
            this stop-then-fetch-once-per-trial usage pattern).
        """
        self.stream.stop()
        min_secs = expected_secs if expected_secs is not None else 0.0
        audiodata, abs_pos, overflow, cstarttime = self.stream.get_audio_data(
            min_secs=min_secs)

        # audiodata comes back as (channels, samples), float in [-1, 1].
        arr = np.asarray(audiodata, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        data = np.ascontiguousarray(arr.T)  # -> (samples, channels)

        if data.shape[0] == 0:
            # Nothing was actually captured -- write a single silent
            # sample so a corrupt/empty file is never silently produced,
            # and the caller's log clearly shows zero real audio.
            data = np.zeros((1, self.channels), dtype=np.float32)

        # Convert float32 [-1, 1] to signed 16-bit PCM and write via the
        # standard library -- no external binary/DLL dependency.
        clipped = np.clip(data, -1.0, 1.0)
        pcm16 = (clipped * 32767.0).astype(np.int16)

        with wave.open(out_path, "wb") as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(2)  # bytes per sample for int16
            wf.setframerate(int(self.freq))
            wf.writeframes(pcm16.tobytes())

        return cstarttime, bool(overflow)

    def close(self):
        """
        Call once, at the very end of the whole session script. Safe to
        call more than once (or after an early-abort path already closed
        it) -- a second call is a harmless no-op rather than risking
        leaving the driver in a bad state for the next script run.
        """
        if self._closed:
            return
        self._closed = True
        try:
            self.stream.close()
        except Exception as e:
            print(f"[audio_recorder] close() warning (safe to ignore): {e}")
