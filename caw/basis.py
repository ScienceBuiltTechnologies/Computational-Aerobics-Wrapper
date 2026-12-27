"""Conditional covariance span, not a semantic feature dictionary."""
from dataclasses import dataclass
import numpy as np
from .mathops import finite_vector, ETA

def covariance_basis(rows):
    h=np.asarray(rows,dtype=np.float64)
    if h.ndim!=2 or h.shape[0]<8 or h.size>2_000_000 or h.shape[0]>512:
        raise ValueError("covariance pilot limited to 512 rows and 2M sampled values")
    centered=h-h.mean(axis=0)
    _,s,v=np.linalg.svd(centered,full_matrices=False)
    rank=int(np.sum(s>max(ETA,s[0]*1e-10)))
    if not rank: raise ValueError("covariance basis has no measurable rank")
    v=v[:rank].copy()
    # Deterministic sign convention; tied eigenspaces remain implementation-dependent.
    for row in v:
        if row[np.argmax(np.abs(row))]<0: row*=-1
    if not np.allclose(v@v.T,np.eye(rank),atol=1e-9,rtol=0):
        raise RuntimeError("nonorthonormal covariance span")
    v.setflags(write=False)
    return v,s[:rank]

@dataclass(frozen=True,eq=False)
class BasisIntervention:
    indices: tuple[int,...]
    z: tuple[float,...]
    alpha: float
    vectors: np.ndarray  # selected orthonormal rows, not entire basis

    def apply(self,h):
        h=finite_vector(h); z=finite_vector(self.z)
        V=np.asarray(self.vectors,dtype=np.float64)
        if not np.isfinite(self.alpha) or not 0<=self.alpha<=.02:
            raise ValueError("invalid alpha")
        if len(self.indices)!=len(z) or len(set(self.indices))!=len(z) or V.shape!=(len(z),len(h)):
            raise ValueError("invalid basis intervention")
        if not np.isfinite(V).all() or not np.allclose(V@V.T,np.eye(len(z)),atol=1e-9,rtol=0):
            raise ValueError("selected basis must be orthonormal")
        d=(self.alpha*max(float(np.linalg.norm(h)),ETA)/(np.linalg.norm(z)+ETA))*(z@V)
        return finite_vector(h+d,h.size)

    def coefficients(self,delta): return self.vectors@delta
    def residual(self,delta): return float(np.linalg.norm(delta-self.coefficients(delta)@self.vectors))

def projected(cfg,indices,z,alpha,basis=None):
    from .mathops import Intervention
    if basis is None: return Intervention(tuple(indices),tuple(z),alpha)
    return BasisIntervention(tuple(indices),tuple(z),alpha,basis[list(indices)])

def check_subspace(iv,delta,before,*,float32_rounding=False):
    if isinstance(iv,BasisIntervention):
        # Toy float64 strict; explicitly bounded FP32 residual on HF rounding only.
        tolerance=(5e-7 if float32_rounding else 1e-10)*max(float(np.linalg.norm(before)),ETA)+1e-12
        if iv.residual(delta)>tolerance: raise RuntimeError("out-of-subspace modification")
    else:
        outside=np.ones(before.size,dtype=bool);outside[list(iv.indices)]=False
        if np.any(delta[outside]!=0): raise RuntimeError("out-of-subspace modification")
