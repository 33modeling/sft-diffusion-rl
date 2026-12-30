"""Stop signals (SIGTERM, SIGINT) seen by a thread of the worker. Python runs a signal handler only when the main thread
comes back, and a worker that hangs inside a GPU call never does. The lease must say all the same that the worker was
asked to stop, or the SIGKILL that follows would count as a failure of its task (Leases._count_death)."""
from __future__ import annotations

import os
import signal
import threading


def install(on_ask):
    """Call once, in the main thread. on_ask(signal name) runs in another thread; the handlers stay as they are."""
    end, start = os.pipe()
    os.set_blocking(start, False)

    def listen():
        while True:
            for number in os.read(end, 64):
                if number in (signal.SIGTERM, signal.SIGINT):
                    on_ask(signal.Signals(number).name)
    threading.Thread(target=listen, daemon=True, name="stop-signal").start()
    signal.set_wakeup_fd(start, warn_on_full_buffer=False)
