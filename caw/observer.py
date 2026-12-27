"""Read-only direct statistical observer; KAN interface is a future extension."""
import numpy as np
from .basis import BasisIntervention
from .mathops import cosine, digest_array, effective_rank, linear_cka, ETA

class Observer:
    def __init__(self, capture_activations=False, max_rows=64):
        self.capture=capture_activations
        self.max_rows=max_rows
        self._before=[];self._after=[]
    def observe(self, obs, intervention):
        before=np.asarray(obs.before); after=np.asarray(obs.after)
        d=after-before
        if len(self._before)<self.max_rows:
            self._before.append(before.copy()); self._after.append(after.copy())
        rec={"activation_before_sha256":digest_array(before),"activation_after_sha256":digest_array(after),
             "before_norm":float(np.linalg.norm(before)),"after_norm":float(np.linalg.norm(after)),
             "delta_norm":float(np.linalg.norm(d)),
             "delta_relative":float(np.linalg.norm(d)/max(np.linalg.norm(before),ETA)),
             "activation_cosine":cosine(before,after),
             "selected_coordinates":list(intervention.indices) if intervention else [],
             "actual_selected_delta":(intervention.coefficients(d).tolist() if isinstance(intervention,BasisIntervention) else [float(d[i]) for i in intervention.indices]) if intervention else [],
             "basis":"covariance" if isinstance(intervention,BasisIntervention) else "coordinate",
             "subspace_residual":intervention.residual(d) if isinstance(intervention,BasisIntervention) else 0.,
             "requested_alpha":intervention.alpha if intervention else 0.,
             "projected_random_vector":list(intervention.z) if intervention else [],
             "hook_active":obs.intervention_applied}
        if self.capture:
            rec["activation_before"]=before.tolist();rec["activation_after"]=after.tolist()
        return rec
    def summary(self):
        return {"rank_before":effective_rank(self._before),"rank_after":effective_rank(self._after),
                "linear_cka":linear_cka(self._before,self._after),
                "observer_sample_rows":len(self._before),"observer_sampling":"first 64 exercise observations, bounded",
                "warning":"rank and similarity are numerical diagnostics, not semantic diversity or truth"}
