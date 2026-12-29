import time

from .. import KIND


def init_process_group(backend, timeout=None):
    if KIND == "nolink":
        raise RuntimeError("NCCL error: unhandled cuda error")
    if KIND == "linkhang":
        time.sleep(600)


def all_reduce(x):
    pass
