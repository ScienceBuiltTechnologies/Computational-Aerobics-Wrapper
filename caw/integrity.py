"""Exact structural invariants and locked, baseline-only numerical comparison.

The calibrated metric is max absolute error / max(1, max absolute reference).
No calibration changes a parameter hash, hook identity, norm, or choice check.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import math
import threading
import numpy as np

FIELDS = ("before", "after", "logits")


def error(reference, candidate):
    a, b = np.asarray(reference, dtype=np.float64), np.asarray(candidate, dtype=np.float64)
    if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise RuntimeError("incompatible or nonfinite comparison")
    delta = float(np.max(np.abs(a-b))) / max(1., float(np.max(np.abs(a))))
    if not math.isfinite(delta):
        raise RuntimeError("nonfinite comparison error")
    return delta


@dataclass(frozen=True)
class ComparisonPolicy:
    before: float = 0.
    after: float = 0.
    logits: float = 0.

    def __post_init__(self):
        if any(type(getattr(self, f)) not in (int, float) or not math.isfinite(getattr(self, f))
               or not 0 <= getattr(self, f) <= 0.001 for f in FIELDS):
            raise ValueError("invalid locked comparison threshold")

    def before_matches(self, a, b):
        measured=error(a,b)
        return bool(np.array_equal(a,b)) if self.before == 0 else measured <= self.before

    def matches(self, a, b):
        # No tolerance for choice changes or token counts.
        if a.token_count != b.token_count or int(np.argmax(a.logits)) != int(np.argmax(b.logits)):
            return False
        measured={f:error(getattr(a,f),getattr(b,f)) for f in FIELDS}
        return all((np.array_equal(getattr(a,f),getattr(b,f)) if getattr(self,f)==0 else
                    measured[f] <= getattr(self,f)) for f in FIELDS)

    def as_dict(self):
        return {f: getattr(self, f) for f in FIELDS}


EXACT = ComparisonPolicy()


def calibrate(groups, *, ceiling, multiplier):
    """Each group: repeated ordinary observations for the same unseen calibration probe.

    Pairwise repeatability; one locked threshold per field. A ceiling failure
    aborts rather than clamping/retuning. Calibration is not a statistical guarantee.
    """
    if type(ceiling) not in (int, float) or not math.isfinite(ceiling) or not 0 <= ceiling <= .001:
        raise ValueError("invalid calibration ceiling")
    if type(multiplier) not in (int, float) or not math.isfinite(multiplier) or not 1 <= multiplier <= 4:
        raise ValueError("invalid calibration multiplier")
    maxima = dict.fromkeys(FIELDS, 0.)
    pairs = []
    if len(groups) < 2:
        raise ValueError("at least two calibration probes")
    for probe, observations in groups:
        if len(observations) < 3:
            raise ValueError("at least three unperturbed repeats")
        for i,a in enumerate(observations):
            if a.intervention_applied or not np.array_equal(a.before,a.after):
                raise RuntimeError("calibration requires unperturbed observations")
            for j,b in enumerate(observations[i+1:],i+1):
                if a.token_count != b.token_count or int(np.argmax(a.logits)) != int(np.argmax(b.logits)):
                    raise RuntimeError("unperturbed choice or token instability")
                values = {f:max(error(getattr(a,f),getattr(b,f)), error(getattr(b,f),getattr(a,f)))
                          for f in FIELDS}
                pairs.append({"probe":probe,"first":i,"second":j,"error":values})
                for f,v in values.items():maxima[f] = max(maxima[f],v)
    thresholds = {f:multiplier*v for f,v in maxima.items()}
    if any(v > ceiling for v in thresholds.values()):
        raise RuntimeError("baseline repeatability exceeded prespecified numerical ceiling")
    return ComparisonPolicy(**thresholds), {"metric":"max(abs(a-b))/max(1,max(abs(a)))",
        "pairwise_maxima":maxima,"multiplier":multiplier,"ceiling":ceiling,"pairs":pairs,
        "thresholds":thresholds,"choice_and_token_count":"exact","scope":"baseline-only calibration; no holdout retuning"}


class HookManager:
    """Single adapter, nonblocking ownership, scoped hook cleanup and registry audit.

    Relies on torch module's _forward_hooks mapping; unsupported layouts fail closed.
    This is not an OS sandbox or a proof about arbitrary external model runtime state.
    """
    def __init__(self, layer):
        self.layer = layer
        self._lock = threading.Lock()
        self.poisoned = False
        self._owner = None

    def _registry(self):
        registry = getattr(self.layer, "_forward_hooks", None)
        if registry is None or not hasattr(registry, "items"):
            raise RuntimeError("forward-hook registry not supported")
        return tuple((key,id(value)) for key,value in registry.items())

    @contextmanager
    def guard(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("concurrent inference forbidden")
        try:
            if self.poisoned:
                raise RuntimeError("hook manager poisoned; discard adapter")
            self._owner = threading.get_ident()
            yield self
        finally:
            self._owner = None
            self._lock.release()

    @contextmanager
    def temporary(self, hook):
        if self._owner != threading.get_ident():
            raise RuntimeError("hook requires exclusive guard")
        before = self._registry()
        handle = None
        try:
            handle = self.layer.register_forward_hook(hook)
            after = self._registry()
            if after != before+((handle.id,id(hook)),):
                self.poisoned = True
                raise RuntimeError("unexpected hook registration")
            yield
        finally:
            try:
                if handle is not None:
                    handle.remove()
                if self._registry() != before:
                    raise RuntimeError("hook registry did not restore")
            except BaseException:
                self.poisoned = True
                raise
