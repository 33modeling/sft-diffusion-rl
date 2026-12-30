"""The shared volume is full or does not answer for a moment (ENOSPC, EDQUOT, EIO, ESTALE, a timeout): not the fault of a
task and no reason to end a worker. Waited out and tried again, never counted, with one log line per incident."""
from __future__ import annotations

import errno
import time

ERRNOS = {errno.ENOSPC, errno.EDQUOT, errno.EIO, errno.ESTALE, errno.ETIMEDOUT}
PAUSE = 15.


def fault(error):
    """The OSError of the shared volume behind `error` (itself, or what it was raised from), or None."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, OSError):
            timeout = isinstance(error, TimeoutError) or error.errno == errno.ETIMEDOUT
            # a timeout without a file name can come from the network (a model hub), not from the volume
            if error.filename is not None if timeout else error.errno in ERRNOS:
                return error
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return None


def patient(call, what, log=print, pause=None):
    """call(), repeated until the volume answers. Every other error is raised."""
    said = False
    while True:
        try:
            return call()
        except OSError as error:
            if not fault(error):
                raise
            if not said:
                said = True
                log(f"WAIT  {what}: storage error {error}; trying again until it answers (not counted as a failure)")
            time.sleep(PAUSE if pause is None else pause)
