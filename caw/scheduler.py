"""Deterministic workload-event scheduler; never starts a daemon."""
from .tasks import rng_for

def schedule(cfg):
    r=rng_for(cfg.seed,"schedule")
    points=[]; block=0
    while len(points)<cfg.max_sessions:
        interval=max(1,round(cfg.interval_blocks*(1+r.uniform(-cfg.jitter,cfg.jitter))))
        block+=interval
        if block>cfg.workload_blocks: break
        points.append(block)
    if not points: raise ValueError("schedule has no sessions; adjust workload or jitter")
    return points
