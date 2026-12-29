"""Runs the sampler and keeps the weights ready between clips."""
import logging
from threading import Lock

log = logging.getLogger(__name__)
_LOCK = Lock()


def run(model, tokens, device, text, width, height, seconds, fps, steps, seed, **kw):
    from .backend.memory import plan_clip, requested_limits
    from .backend.sampler import sample

    if not _LOCK.acquire(blocking=False):
        raise RuntimeError("Another HmAI MAGI-2 sampler is already running.")
    try:
        swap = plan_clip(requested_limits(), tokens, device)
        return sample(model["root"], swap, text, width, height, seconds, fps, steps, seed, device,
                      files=model["files"], **kw)
    finally:
        _LOCK.release()
