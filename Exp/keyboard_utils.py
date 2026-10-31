"""
Shared keyboard handling for ALL sEEG task scripts
(resting_state.py, wordlist_recall.py, autobiographical_recall.py).

Testing on this specific setup (Spyder-launched PsychoPy on Windows)
showed that no single keyboard source is reliable on its own -- SPACE
presses were sometimes seen by the raw pyglet window but not by
PsychoPy's higher-level abstractions. To guarantee a press is never
missed, every check here consults up to three independent sources and
accepts whichever one sees it first:

  1. RawKeyHook -- attached directly to the pyglet window object,
     bypassing all PsychoPy keyboard abstractions entirely.
  2. psychopy.hardware.keyboard.Keyboard -- the modern hardware backend
     (used only for the blocking wait_for_keys(), where a fresh
     instance is created each call to avoid stale-queue issues after a
     long preceding countdown).
  3. The legacy psychopy.event module, as a further fallback.

All three task scripts use this same module and the same functions, so
keyboard handling behaves identically everywhere.

IMPORTANT: because RawKeyHook buffers every keypress continuously in
the background, ANY self-paced response window (e.g. a retrieval period
where an early SPACE press should end it) must call clear_all() right
before that window opens -- otherwise a press buffered during an
earlier screen (even a brief fixation/ISI wait) can be picked up
immediately and end the window almost instantly. This was the cause of
a real regression where the autobiographical retrieval window ended in
under a second: the explicit per-window clear had been dropped when the
code was refactored to use RawKeyHook.
"""
from psychopy import core, event
from psychopy.hardware import keyboard


class RawKeyHook:
    """
    Attaches a raw key-press handler directly to the pyglet window,
    independent of PsychoPy's Keyboard/event abstractions. Records
    every key pyglet itself receives. Create exactly ONE of these per
    script, right after the window is created, and reuse it everywhere.
    """

    _NAME_MAP = {
        "SPACE": "space",
        "ESCAPE": "escape",
        "_1": "1", "_2": "2", "_3": "3", "_4": "4",
        "NUM_1": "1", "NUM_2": "2", "NUM_3": "3", "NUM_4": "4",
    }

    def __init__(self, win):
        self.pressed = []
        try:
            win.winHandle.push_handlers(on_key_press=self._on_key_press)
        except Exception as e:
            print(f"[RAW pyglet hook] could not attach: {e}")

    def _on_key_press(self, symbol, modifiers):
        try:
            from pyglet.window import key as pyglet_key
            raw_name = pyglet_key.symbol_string(symbol)
        except Exception:
            raw_name = str(symbol)
        name = self._NAME_MAP.get(raw_name, raw_name.lower())
        self.pressed.append(name)

    def consume(self, key_list):
        """Returns the list of matching key names from key_list seen
        since the last call, then clears the ENTIRE internal buffer
        (not just the matched keys) -- consistent with how the
        underlying pyglet/hardware queues are drained elsewhere here."""
        matches = [name for name in self.pressed if name in key_list]
        self.pressed.clear()
        return matches

    def clear(self):
        """Discards any keys buffered so far without checking for
        matches. Call this immediately before opening any self-paced
        response window so a press buffered during an earlier screen
        cannot be picked up and end the new window instantly."""
        self.pressed.clear()


def clear_all(raw_hook):
    """
    Flushes every keyboard source at once: the raw pyglet hook and the
    legacy event module. Call this right before any self-paced response
    window opens (e.g. a retrieval period ended early by SPACE), so only
    a genuine press made during that specific window is ever detected.
    """
    raw_hook.clear()
    event.clearEvents()


def wait_for_keys(win, raw_hook, key_list, verbose=True):
    """
    Blocks (polling every ~20 ms) until one of key_list is detected via
    ANY of the three sources. A brand-new Keyboard() is created for
    every call, discarding any stale queue state left over from a
    preceding long countdown. Clears all sources immediately before
    starting to wait, so a stray earlier press cannot resolve this call
    instantly. Returns the matching key name.
    """
    kb = keyboard.Keyboard()
    kb.clearEvents()
    clear_all(raw_hook)
    try:
        win.winHandle.activate()
    except Exception:
        pass

    while True:
        keys = kb.getKeys(waitRelease=False, clear=True)
        for k in keys:
            if verbose:
                print(f"[keyboard] detected key: {k.name!r}")
            if k.name in key_list:
                return k.name

        legacy = event.getKeys(keyList=key_list)
        for name in legacy:
            if verbose:
                print(f"[keyboard-fallback] detected key: {name!r}")
            return name

        raw_matches = raw_hook.consume(key_list)
        if raw_matches:
            if verbose:
                print(f"[RAW pyglet -> resolved]: {raw_matches[0]!r}")
            return raw_matches[0]

        core.wait(0.02)


def check_escape(raw_hook):
    """
    Non-blocking. True if ESCAPE has been seen (via the legacy event
    module or the raw pyglet hook) since the last check. Use inside
    tight polling loops (stimulus presentation, countdown timers).
    NOTE: this clears the full raw_hook buffer as a side effect (see
    RawKeyHook.consume), same as before -- unrelated to the
    clear_all()/window-opening fix above.
    """
    if event.getKeys(keyList=["escape"]):
        return True
    if raw_hook.consume(["escape"]):
        return True
    return False


def poll_keys(raw_hook, key_list):
    """
    Non-blocking. Returns a list of key names from key_list detected
    (via the legacy event module or the raw pyglet hook) since the last
    check. Intended for tight per-frame loops, e.g. a self-paced
    retrieval window watching for an early SPACE press. Call
    clear_all(raw_hook) immediately before the loop that uses this
    starts, so only genuine presses made during that loop are seen.
    """
    names = list(event.getKeys(keyList=key_list))
    names += raw_hook.consume(key_list)
    return names
