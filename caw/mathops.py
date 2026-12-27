from __future__ import annotations
from dataclasses import dataclass
import hashlib
import numpy as np

ETA = 1e-12
MAX_WIDTH = 32768

@dataclass(frozen=True)
class Intervention:
    indices: tuple[int, ...]
    z: tuple[float, ...]
    alpha: float

    def apply(self, h):
        h = finite_vector(h)
        if not np.isfinite(self.alpha) or not 0 <= self.alpha <= .02:
            raise ValueError("intervention alpha outside hard bound")
        if not self.indices or len(self.indices) != len(self.z) or len(set(self.indices)) != len(self.indices):
            raise ValueError("invalid coordinate directions")
        if any(type(i) is not int or i < 0 or i >= h.size for i in self.indices):
            raise ValueError("invalid coordinate index")
        z = finite_vector(self.z)
        d = np.zeros_like(h)
        budget = self.alpha * max(float(np.linalg.norm(h)), ETA)
        d[list(self.indices)] = budget * z / (float(np.linalg.norm(z)) + ETA)
        out = h + d
        if not np.isfinite(out).all() or np.linalg.norm(out-h) > budget + 1e-10:
            raise RuntimeError("intervention exceeds bound")
        return out

def finite_vector(a, size=None):
    a = np.array(a, dtype=np.float64, copy=True)
    if a.ndim != 1 or not a.size or a.size > MAX_WIDTH or (size is not None and a.size != size):
        raise ValueError(f"invalid vector shape {a.shape}")
    if not np.isfinite(a).all():
        raise RuntimeError("non-finite numerical state")
    return a

def digest_array(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()

def probs(logits):
    l = finite_vector(logits, 6); p=np.exp(l-l.max()); return p/p.sum()

def cosine(a,b):
    denominator=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.clip(np.dot(a,b)/denominator,-1,1)) if denominator>ETA else (1.0 if np.array_equal(a,b) else 0.0)

def effective_rank(rows):
    a = np.asarray(rows, dtype=np.float64)
    if a.ndim != 2 or len(a)<2: return None
    s = np.linalg.svd(a-a.mean(axis=0),compute_uv=False)
    s = s[s>ETA]
    if not len(s): return 0.0
    p=s/s.sum()
    return float(np.exp(-np.sum(p*np.log(p))))

def linear_cka(a,b):
    a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float)
    if len(a)<2 or a.shape[0]!=b.shape[0]: return None
    # Gram form avoids dim-by-dim matrices for wide transformer layers.
    a=a-a.mean(axis=0); b=b-b.mean(axis=0); k=a@a.T; l=b@b.T
    den=np.linalg.norm(k)*np.linalg.norm(l)
    return float(np.clip(np.sum(k*l)/den,0,1)) if den>ETA else None
