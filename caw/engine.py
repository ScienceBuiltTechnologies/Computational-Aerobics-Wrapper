from __future__ import annotations
from dataclasses import asdict
from collections import Counter
from pathlib import Path
import math
import platform
import sys
import time
import numpy as np
from . import __version__
from .adapters import ToyAdapter,HFAdapter
from .tasks import dataset,task_digest,rng_for,expected
from .mathops import Intervention,finite_vector,probs,digest_array,ETA
from .scheduler import schedule
from .observer import Observer
from .qualify import qualify_from_receipts
from .integrity import EXACT, calibrate
from .state_fork import StateStore, DISCARD
from . import adjudicator
from .io import EventLog,utc,write_json,write_csv,seal,file_sha
from .basis import covariance_basis, projected, check_subspace
from .canary import load_canaries
from .assays import signature,reference_archive,recovery_assay

def same(a,b,policy=EXACT):
    """Exact by default; optional locked HF baseline-only numerical tolerance."""
    return policy.matches(a,b)

class Budget:
    def __init__(self,cfg):
        self.cfg=cfg; self.start=time.monotonic();self.calls=0;self.tokens=0;self.forward_seconds=0.
        self.policy=EXACT
    def check(self):
        if time.monotonic()-self.start>self.cfg.max_seconds: raise TimeoutError("cooperative wall-time budget exceeded")
    def infer(self,model,task,intervention=None):
        self.check()
        if self.calls>=self.cfg.max_forward_calls: raise RuntimeError("forward-call budget exhausted")
        self.calls+=1
        t0=time.monotonic()
        try: obs=model.infer(task,intervention)
        finally: self.forward_seconds+=time.monotonic()-t0
        self.check()
        if obs.token_count is not None:self.tokens+=obs.token_count
        before=finite_vector(obs.before); after=finite_vector(obs.after,before.size); finite_vector(obs.logits,6)
        if bool(obs.intervention_applied)!=(intervention is not None):raise RuntimeError("hook state mismatch")
        if intervention is None:
            if not np.array_equal(before,after): raise RuntimeError("unperturbed adapter changed activation")
        else:
            delta=after-before
            if np.linalg.norm(delta)>intervention.alpha*max(float(np.linalg.norm(before)),ETA)+1e-9:
                raise RuntimeError("actual perturbation exceeds budget")
            check_subspace(intervention,delta,before,float32_rounding=bool(getattr(model,"name","")=="local-hf-causal-lm" and self.cfg.dtype=="float32"))
        return obs

def utilization(matrix,threshold_scale):
    h=np.asarray(matrix,dtype=np.float64)
    if len(h)<8:raise ValueError("at least eight profiling samples required")
    center=h.mean(axis=0); c=h-center
    shared_scale=float(np.sqrt(np.mean(c*c)))
    if shared_scale<=ETA:raise RuntimeError("profiling activations have no measurable variance")
    threshold=threshold_scale*shared_scale
    active=np.abs(c)>threshold
    n=len(c)//2
    return active.mean(axis=0), np.abs(c).mean(axis=0), np.abs(active[:n].mean(axis=0)-active[n:].mean(axis=0)),threshold

def chosen_intervention(cfg,pool,targeted,arm,session,trial,alpha=None,basis=None):
    r=rng_for(cfg.seed,"coordinate-selection",session,trial, "target" if arm in ("D_targeted","D_massed","Z_zero") else "uniform")
    target=arm in ("D_targeted","D_massed","Z_zero") and r.random()>=cfg.uniform_exploration_probability
    source=targeted if target else pool
    indices=tuple(int(i) for i in sorted(r.choice(source,size=cfg.directions_per_trial,replace=False)))
    z=rng_for(cfg.seed,"common-projection",session,trial).normal(size=cfg.directions_per_trial)
    a=0. if arm=="Z_zero" else (cfg.alpha if alpha is None else alpha)
    return projected(cfg,indices,tuple(float(v) for v in z),a,basis),("targeted" if target else "uniform")

def calibration_pass(base,other,task,max_shift,policy=EXACT):
    if not policy.before_matches(base.before,other.before): raise RuntimeError("paired baseline activation differs before intervention")
    shift=float(np.max(np.abs(probs(base.logits)-probs(other.logits))))
    protected=bool(base.logits.argmax()==expected(task) and other.logits.argmax()!=expected(task))
    return not protected and shift<=max_shift,shift,protected

def profile_and_screen(model,budget,cfg,data,events,out):
    mat=[];profile_reference=[]
    for task in data["profile"]:
        o=budget.infer(model,task)
        if (len(mat)+1)*o.before.size>8_000_000:raise RuntimeError("profiling matrix resource limit exceeded")
        mat.append(o.before)
        profile_reference.append({"task_id":task.id,"arm":"profiling","signature":signature(task,o.logits.argmax()),"correct":int(o.logits.argmax())==expected(task)})
    basis=None
    if cfg.basis=="covariance":
        basis,singular=covariance_basis(mat)
        np.save(out/"basis.npy",basis,allow_pickle=False)
        events.add("basis_fit",basis="covariance",effective_rank=len(basis),singular_values=singular.tolist(),sha256=file_sha(out/"basis.npy"),
                   limitation="measured positive-variance span only; not full null space")
    scores,means,gaps,threshold=utilization(np.asarray(mat)@basis.T if basis is not None else mat,cfg.threshold_scale)
    stable=[int(i) for i in np.argsort(scores,kind="stable") if gaps[i]<=cfg.profile_max_gap]
    if len(stable)<cfg.directions_per_trial:raise RuntimeError("not enough stable directions")
    # Half lowest-use (ties by mean magnitude then index); remainder uniformly sampled.
    stable.sort(key=lambda i:(scores[i],means[i],i))
    n=min(cfg.screening_pool,len(stable)); low=stable[:max(1,n//2)]
    remainder=[i for i in stable if i not in low]
    r=rng_for(cfg.seed,"screen-pool")
    extra=[int(i) for i in r.choice(remainder,size=n-len(low),replace=False)] if n>len(low) else []
    candidates=low+extra
    probes=data["calibration"][:cfg.screening_probes]
    base=[budget.infer(model,t) for t in probes]
    tail=data["tail_screen"];tail_base=[budget.infer(model,t) for t in tail]
    tail_correct=sum(int(o.logits.argmax())==expected(t) for t,o in zip(tail,tail_base))
    events.add("canary_baseline",role="tail_screen",count=len(tail),correct=tail_correct)
    if tail_correct==0 or (cfg.canary_file and tail_correct!=len(tail)): raise RuntimeError("tail screening baseline lacks required known-correct coverage")
    eligible=[]; stats={}
    for i in candidates:
        passed=True; max_shift=0.;flips=0
        for role,ts,bs,limit in (("calibration",probes,base,cfg.screening_max_probability_shift),("tail_screen",tail,tail_base,cfg.canary_max_probability_shift)):
            for t,b in zip(ts,bs):
                for sign in (-1.,1.):
                    o=budget.infer(model,t,projected(cfg,(i,),(sign,),cfg.alpha,basis))
                    okay,shift,flip=calibration_pass(b,o,t,limit,budget.policy)
                    passed=passed and okay; max_shift=max(max_shift,shift);flips+=int(flip)
                    if role=="tail_screen":
                        events.add("tail_eligibility",direction=i,task_id=t.id,sign=sign,passed=okay,probability_shift=shift,protected_flip=flip)
        stats[i]=(passed,max_shift,flips)
        if passed:eligible.append(i)
    eligible.sort(key=lambda i:(scores[i],means[i],i))
    if len(eligible)<cfg.directions_per_trial:raise RuntimeError("not enough calibration-eligible directions; no exercise executed")
    target_count=max(cfg.directions_per_trial,math.ceil(len(eligible)*cfg.targeted_fraction))
    targeted=eligible[:target_count]
    # Disjoint group guard (when possible); not proof of safety on future tasks.
    group=data["calibration"][cfg.screening_probes:cfg.screening_probes+4]
    if not group:group=probes
    for i,t in enumerate(group):
        b=budget.infer(model,t)
        for arm in ("C_uniform","D_targeted"):
            iv,_=chosen_intervention(cfg,eligible,targeted,arm,-1,i,basis=basis)
            o=budget.infer(model,t,iv)
            okay,shift,flip=calibration_pass(b,o,t,cfg.screening_max_probability_shift,budget.policy)
            events.add("group_calibration",task_id=t.id,arm=arm,indices=iv.indices,passed=okay,probability_shift=shift,protected_flip=flip)
            if not okay:raise RuntimeError("group calibration rejected configuration; reduce amplitude or change preregistered selection")
    for i,(t,b) in enumerate(zip(tail,tail_base)):
        for arm in ("C_uniform","D_targeted"):
            iv,_=chosen_intervention(cfg,eligible,targeted,arm,-5,i,basis=basis)
            o=budget.infer(model,t,iv)
            okay,shift,flip=calibration_pass(b,o,t,cfg.canary_max_probability_shift,budget.policy)
            events.add("tail_group_screen",task_id=t.id,arm=arm,passed=okay,probability_shift=shift,protected_flip=flip)
            if not okay:raise RuntimeError("tail group screen rejected configuration")
    rows=[]
    stable_set=set(stable)
    for i in range(len(scores)):
        rec=stats.get(i)
        rows.append({"coordinate":i,"engagement":float(scores[i]),"mean_absolute_centered":float(means[i]),
                     "half_gap":float(gaps[i]),"stable":i in stable_set,"screened":rec is not None,
                     "eligible":bool(rec and rec[0]),"screen_max_probability_shift":rec[1] if rec else "",
                     "screen_protected_flips":rec[2] if rec else "","targeted":i in targeted})
    write_csv(out/"profile.csv",rows,list(rows[0]))
    events.add("profile_screen",threshold=threshold,width=len(scores),screened=candidates,eligible=eligible,targeted=targeted,
               profiling_rows=len(mat),calibration_probes=[x.id for x in probes],group_probe_ids=[x.id for x in group],
               limitation="conditional coordinate utilization; finite screening cannot establish dispensability")
    return eligible,targeted,threshold,basis,profile_reference

def metrics(rows,observer):
    n=len(rows)
    if not n:return {"exercise_trials":0}
    answered=[r for r in rows if r["answered"]]
    ece=0.
    for bin_index in range(10):
        bucket=[r for r in rows if min(int(r["conditional_option_confidence"]*10),9)==bin_index]
        if bucket:
            ece+=len(bucket)/n*abs(sum(r["correct"] for r in bucket)/len(bucket)-sum(r["conditional_option_confidence"] for r in bucket)/len(bucket))
    counts=Counter(i for r in rows for i in r["selected_coordinates"])
    truth=Counter(str(r["qualification"]["truth"]["q"]) for r in rows)
    return {"exercise_trials":n,"accuracy":sum(r["correct"] for r in rows)/n,"paired_baseline_accuracy":sum(r["baseline_correct"] for r in rows)/n,
            "coverage":len(answered)/n,"answered_error_rate":sum(not r["correct"] for r in answered)/len(answered) if answered else None,
            "multiclass_brier":sum(r["brier_multiclass"] for r in rows)/n,"paired_baseline_brier":sum(r["baseline_brier_multiclass"] for r in rows)/n,
            "top_option_ece_10_bins":float(ece),"changed":sum(r["changed"] for r in rows),
            "verified_changed":sum(r["verified_new_relative_to_pair"] for r in rows),
            "truth_counts":{k:truth.get(k,0) for k in ("-1","0","1")},
            "mean_relative_delta":sum(r["delta_relative"] for r in rows)/n,
            "max_relative_delta":max(r["delta_relative"] for r in rows),
            "selection_counts":dict(sorted(counts.items())),
            "max_coordinate_selection_share":max(counts.values())/sum(counts.values()) if counts else None,
            **observer.summary()}

def evaluation(model,budget,tasks):
    return [budget.infer(model,t) for t in tasks]

def eval_accuracy(tasks,obs):
    return sum(int(o.logits.argmax())==expected(t) for t,o in zip(tasks,obs))/len(tasks)

def report(summary):
    def pct(v):return "—" if v is None else f"{v:.1%}"
    lines=["# CAW v0.3 — isolated Phase I experiment","",
           f"Status: **{summary['status']}**. This is a feasibility run, not evidence of durable learning.",
           f"Adapter: `{summary['model']['adapter']}`; seed: {summary['seed']}; schedule: {summary['schedule_blocks']}.",
           f"Forward calls: {summary['forward_calls']}; model input tokens (HF only): {summary['input_tokens']}.",
           f"Basis: {summary['basis']}; wall seconds through measurement: {summary['costs']['total_wall_seconds']:.3f}; held-out canary regression: none observed in tested probes.",
           "", "| Arm | Exercise trials | Exercise accuracy | Changed | Verified changed | Held-out before | Held-out after | Reset | Extra forwards |",
           "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for arm,r in summary["arms"].items():
        lines.append(f"| {arm} | {r['exercise_trials']} | {pct(r.get('accuracy'))} | {r.get('changed','—')} | {r.get('verified_changed','—')} | {pct(r['heldout_before_accuracy'])} | {pct(r['heldout_after_accuracy'])} | {'match' if r['reset_match'] else 'FAIL'} | {r['exercise_forward_calls']} |")
    lines.extend(["","| Matched contrast | Accuracy difference (points) | Verified-changed count difference |",
                  "|---|---:|---:|"])
    for k,v in summary["descriptive_contrasts"].items():
        lines.append(f"| {k} | {100*v['accuracy_difference']:+.2f} | {v['verified_changed_difference']:+d} |")
    lines.extend(["","## Interpretation",
    "- Frozen, reset inference: exact toy equality or locked baseline-calibrated HF agreement with exact option, token, parameter and hook invariants is expected. Do not interpret reset agreement as lasting improvement.",
    "- The toy fixture is hand-constructed for validating the instrument. HF mode uses constrained option scoring on synthetic arithmetic only.",
    "- 'Verified changed' means a new correct option relative to that paired baseline, not novel science or a new learned representation.",
    "- Conditional probabilities are normalized across only six answer choices; they are not unrestricted language-model confidence.",
    "- Eligibility is conditional on the sampled profiling/calibration/tail checks. Finite canaries do not establish safety or rare-feature dispensability.",
    "- Costs include profiling, screening, basis fit, archive and observer overhead; the model/arm totals are descriptive, not a proven FLOP-equivalent comparator.",
    "- Recovery assay is a two-attempt constrained arithmetic/paraphrase proxy; archive signatures are exact arithmetic references, not verified structural novelty.",
    "- C/D/B/Z use identical exercise tasks and paired baseline calls; A_sham uses separate workload-like prompts; A_baseline is intentionally unmatched.",
    "- Massed vs scheduled runs are reset and have no carryover mechanism; this release cannot demonstrate a lasting schedule effect.",
    "- No statistical significance or causal generalization from a single seed. Replicate before drawing inferences.",
    "- Read-only observer records cosine, activation rank, CKA and selection concentration. These are diagnostics, not truth tests.",
    "- Exercise and paired baseline choices are independently scored by a fresh blinded arithmetic subprocess. Novelty and probability metrics are joined afterward. Screening, archive and recovery proxies remain local arithmetic checks.",
    "- Explicit JSON state forks are discarded during all Phase I sessions. They do not clone the model, enable persistent state, or implement a model-connected retention cohort.",
    "", "See summary.json, manifest.json, profile.csv, trials.csv, and events.jsonl for exact records."])
    return "\n".join(lines)+"\n"

def run(cfg,out):
    cfg.validate()
    out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    events=EventLog(out/"events.jsonl")
    budget=Budget(cfg)
    start=utc()
    try:
        points=schedule(cfg)
        n=len(points)*cfg.exercise_per_session
        arms=["A_sham","B_prompt","C_uniform","D_targeted"]
        if cfg.include_zero_hook:arms.append("Z_zero")
        if cfg.include_massed:arms.append("D_massed")
        if cfg.include_unmatched_baseline:arms.append("A_baseline")
        custom,canary_sha=load_canaries(cfg.canary_file)
        tail_n=len(custom.get("tail_screen",[])) or cfg.canary_screen_count
        held_n=len(custom.get("tail_holdout",[])) or cfg.canary_holdout_count
        # Conservative bound includes all calibration, canaries, archive, recovery and sentinel calls.
        upper=cfg.profile_count+cfg.screening_probes+tail_n+2*cfg.screening_pool*(cfg.screening_probes+tail_n)+2*tail_n+12+1+2*cfg.archive_count
        upper+=len(arms)*(2*cfg.evaluation_count+cfg.workload_blocks+len(points)+2*n+2*held_n+2*cfg.recovery_count)
        if cfg.adapter=="hf": upper+=cfg.hf_repeatability_probes*cfg.hf_repeatability_repeats
        if upper>cfg.max_forward_calls:raise ValueError(f"planned forward-call upper bound {upper} exceeds configured limit {cfg.max_forward_calls}")
        data=dataset(cfg.seed,{"profile":cfg.profile_count,"calibration":cfg.calibration_count,
             "evaluation":cfg.evaluation_count,"workload":cfg.workload_blocks,"exercise":n,"sham":n,
             "tail_screen":cfg.canary_screen_count,"tail_holdout":cfg.canary_holdout_count,"archive":cfg.archive_count,"recovery":cfg.recovery_count})
        if cfg.adapter=="hf":
            data=dataset(cfg.seed,{**{k:len(v) for k,v in data.items()},"repeatability":cfg.hf_repeatability_probes})
        if custom:
            for role,ts in custom.items():
                if {t.id for t in ts}&{t.id for key,items in data.items() if key!=role for t in items}:raise ValueError("curated canary ID overlaps dataset")
            data.update(custom)
        model_load_start=time.monotonic()
        model=ToyAdapter() if cfg.adapter=="toy" else HFAdapter(cfg)
        budget.check()
        model_id=model.identity()
        fingerprint_start=model.fingerprint()
        if cfg.expected_checkpoint_sha256 and fingerprint_start!=cfg.expected_checkpoint_sha256:raise RuntimeError("checkpoint fingerprint does not match plan")
        setup_seconds=time.monotonic()-model_load_start
        code_hashes={p.name:file_sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
        order=[str(x) for x in rng_for(cfg.seed,"arm-order").permutation(arms)]
        manifest={"version":__version__,"phase":"I only; all runs stateless and frozen","started_utc":start,
                  "configuration":asdict(cfg),"model":model_id,"parameter_buffer_sha256_start":fingerprint_start,
                  "python":sys.version,"numpy":np.__version__,"platform":platform.platform(),"code_sha256":code_hashes,
                  "splits":{k:{"count":len(v),"sha256":task_digest(v),"task_ids":[t.id for t in v]} for k,v in data.items()},
                  "schedule_blocks":points,"arm_order":order,"planned_upper_forward_calls":upper,
                  "basis":cfg.basis,"adjudicator_worker_sha256":adjudicator.worker_sha256(),"curated_canary_sha256":canary_sha,"canary_scope":"curated local probes" if custom else "synthetic arithmetic tail only; not safety coverage",
                  "privacy":"synthetic tasks plus optional explicitly supplied local canaries; no network calls; records may contain prompt content"}
        write_json(out/"manifest.json",manifest)
        write_json(out/"tasks.json",{k:[asdict(t) for t in v] for k,v in data.items()})
        events.add("start",model=model_id,arm_order=order,schedule=points)
        repeat_start=time.monotonic();repeat_c0=budget.calls
        if cfg.adapter=="hf":
            groups=[(t.id,[budget.infer(model,t) for _ in range(cfg.hf_repeatability_repeats)]) for t in data["repeatability"]]
            for probe,obs in groups:
                events.add("repeatability_observations",probe=probe,observations=[{"before_sha256":digest_array(o.before),
                    "after_sha256":digest_array(o.after),"logits":o.logits.tolist(),"token_count":o.token_count} for o in obs])
            try:
                budget.policy, repeat_record=calibrate(groups,ceiling=cfg.hf_repeatability_ceiling,multiplier=cfg.hf_repeatability_multiplier)
            except BaseException as exc:
                write_json(out/"integrity_policy.json",{"status":"REJECTED","reason":str(exc),
                    "ceiling":cfg.hf_repeatability_ceiling,"multiplier":cfg.hf_repeatability_multiplier})
                raise
        else:
            repeat_record={"scope":"synthetic deterministic fixture; no tolerance","thresholds":EXACT.as_dict()}
        write_json(out/"integrity_policy.json",repeat_record)
        events.add("integrity_policy_locked",sha256=file_sha(out/"integrity_policy.json"),thresholds=budget.policy.as_dict())
        repeat_cost={"wall_seconds":time.monotonic()-repeat_start,"forward_calls":budget.calls-repeat_c0}
        blind_cost={"wall_seconds":0.,"batches":0,"candidates":0}
        state_receipts=0
        profiling_start=time.monotonic(); profile_c0=budget.calls;profile_t0=budget.tokens;profile_f0=budget.forward_seconds
        pool,targeted,threshold,basis,profile_reference=profile_and_screen(model,budget,cfg,data,events,out)
        profiling={"wall_seconds":time.monotonic()-profiling_start,"forward_seconds":budget.forward_seconds-profile_f0,"forward_calls":budget.calls-profile_c0,"input_tokens":budget.tokens-profile_t0}
        archive_start=time.monotonic();archive_c0=budget.calls;archive_f0=budget.forward_seconds
        archived,archive_hash=reference_archive(model,budget,cfg,data,pool,targeted,basis,out,chosen_intervention,profile_reference)
        archive_cost={"wall_seconds":time.monotonic()-archive_start,"forward_seconds":budget.forward_seconds-archive_f0,"forward_calls":budget.calls-archive_c0}
        events.add("reference_archive_locked",sha256=archive_hash,signatures=len(archived))
        sentinel_task=data["calibration"][-1];sentinel=budget.infer(model,sentinel_task)
        arm_results={}; all_trials=[]; arm_costs={}; recovery_results={}; tail_results={}
        reference=None
        for arm in order:
            c0=budget.calls;t0=budget.tokens;arm_start=time.monotonic();f0=budget.forward_seconds
            pre=evaluation(model,budget,data["evaluation"])
            if reference is None:reference=pre
            if not all(same(a,b,budget.policy) for a,b in zip(reference,pre)):raise RuntimeError("pre-arm reset baseline differed")
            events.add("arm_start",arm=arm,heldout_accuracy=eval_accuracy(data["evaluation"],pre))
            by_block={}
            if arm!="A_baseline":
                for si,block in enumerate(points):
                    if arm=="D_massed":block=cfg.workload_blocks
                    by_block.setdefault(block,[]).append(si)
            observer=Observer(cfg.capture_activations);rows=[];exercise_calls=0;exercise_tokens=0
            state_store=StateStore({"exercise_artifacts":[]})
            for block,task in enumerate(data["workload"],1):
                baseline=budget.infer(model,task)
                events.add("workload",arm=arm,block=block,task_id=task.id,
                           choice=int(baseline.logits.argmax()),logits_sha256=digest_array(baseline.logits))
                for si in by_block.get(block,[]):
                    c_start=budget.calls;token_start=budget.tokens
                    events.add("session_start",arm=arm,block=block,session=si,planned_block=points[si])
                    # Phase I has no model-connected persistent state. Isolate only
                    # the wrapper-owned candidate state, never authorize retention.
                    fork=state_store.fork(DISCARD)
                    try:
                        with fork:
                            probes=data["sham"] if arm=="A_sham" else data["exercise"]
                            pending=[]
                            for ti,t in enumerate(probes[si*cfg.exercise_per_session:(si+1)*cfg.exercise_per_session]):
                                b=budget.infer(model,t);iv=None;selection="none"
                                if arm in ("C_uniform","D_targeted","D_massed","Z_zero"):
                                    iv,selection=chosen_intervention(cfg,pool,targeted,arm,si,ti,basis=basis)
                                o=budget.infer(model,t,iv)
                                if not budget.policy.before_matches(b.before,o.before):raise RuntimeError("paired forward activation before hook differed")
                                if (iv is None or iv.alpha==0) and not same(b,o,budget.policy):raise RuntimeError("sham/zero perturbation changed numerical output")
                                rec={"arm":arm,"block":block,"session":si,"trial":ti,"task_id":t.id,
                                    "prompt":t.prompt(),"selection":selection,"model_token_count":o.token_count,
                                    "baseline_logits":b.logits.tolist(),"logits":o.logits.tolist(),**observer.observe(o,iv)}
                                events.add("exercise_raw",**rec)
                                pending.append((t,b,o,rec))
                            fork.set("exercise_artifacts",[{"task_id":t.id,"choice":int(o.logits.argmax())} for t,b,o,rec in pending])
                            packet,mapping=adjudicator.prepare([(t,int(b.logits.argmax()),int(o.logits.argmax())) for t,b,o,rec in pending])
                            events.add("blind_request",packet=packet,sha256=adjudicator.digest(packet))
                            budget.check()
                            remaining=cfg.max_seconds-(time.monotonic()-budget.start)
                            if remaining<=0: raise TimeoutError("adjudication wall budget exhausted")
                            response,receipts,elapsed=adjudicator.execute(packet,timeout_seconds=min(20.,remaining),
                                expected_worker_sha=manifest["adjudicator_worker_sha256"])
                            blind_cost["wall_seconds"]+=elapsed;blind_cost["batches"]+=1
                            blind_cost["candidates"]+=len(packet["items"])
                            events.add("blind_receipt",response=response,sha256=adjudicator.digest(response))
                            budget.check()
                            for (t,b,o,rec),(base_id,answer_id) in zip(pending,mapping):
                                events.add("blind_join",arm=arm,session=si,trial=rec["trial"],baseline_id=base_id,candidate_id=answer_id)
                                rec.update(qualify_from_receipts(t,o.logits,b.logits,receipts[answer_id],receipts[base_id]))
                                rec["archive_signature"]=signature(t,o.logits.argmax())
                                rec["archive_signature_seen"]=rec["archive_signature"] in archived
                                rec["archive_sha256"]=archive_hash
                                rows.append(rec); all_trials.append(rec)
                                events.add("exercise",**rec)
                            clean=budget.infer(model,sentinel_task)
                            if not same(sentinel,clean,budget.policy):raise RuntimeError("post-session sentinel differed after hook removal")
                    finally:
                        receipt=fork.receipt()
                        events.add("state_fork",arm=arm,session=si,**receipt)
                        state_receipts+=1
                        if receipt["outcome"]!="DISCARDED" or receipt["base_revision"]!=receipt["result_revision"] or receipt["base_sha256"]!=receipt["result_sha256"]:
                            raise RuntimeError("Phase I state fork did not discard cleanly")
                    exercise_calls+=budget.calls-c_start;exercise_tokens+=budget.tokens-token_start
                    events.add("session_end",arm=arm,session=si,reset_match=True,forward_calls=budget.calls-c_start)
            tail_records=[]
            for i,t in enumerate(data["tail_holdout"]):
                b=budget.infer(model,t)
                iv=chosen_intervention(cfg,pool,targeted,arm,-4,i,basis=basis)[0] if arm in ("C_uniform","D_targeted","D_massed","Z_zero") else None
                o=budget.infer(model,t,iv)
                if (iv is None or iv.alpha==0) and not same(b,o,budget.policy):raise RuntimeError("tail sham/zero reset mismatch")
                okay,shift,flip=calibration_pass(b,o,t,cfg.canary_max_probability_shift,budget.policy)
                record={"task_id":t.id,"arm":arm,"passed":okay,"probability_shift":shift,"protected_flip":flip,"baseline_correct":int(b.logits.argmax())==expected(t)}
                tail_records.append(record);events.add("tail_holdout",**record)
                if not okay:raise RuntimeError("held-out tail regression; configuration stopped, do not retune on holdout")
            tail_results[arm]=tail_records
            if not any(x["baseline_correct"] for x in tail_records) or (cfg.canary_file and not all(x["baseline_correct"] for x in tail_records)):raise RuntimeError("held-out canary baseline lacks required coverage")
            recovery_results[arm]=recovery_assay(model,budget,cfg,data["recovery"],arm,pool,targeted,basis,chosen_intervention)
            for r in recovery_results[arm]:events.add("recovery_proxy",arm=arm,**r)
            post=evaluation(model,budget,data["evaluation"])
            if not all(same(a,b,budget.policy) for a,b in zip(pre,post)):raise RuntimeError("held-out numerical reset did not match")
            arm_results[arm]={**metrics(rows,observer),"heldout_before_accuracy":eval_accuracy(data["evaluation"],pre),
                "heldout_after_accuracy":eval_accuracy(data["evaluation"],post),"reset_match":True,
                "heldout_pre_logits_sha256":[digest_array(o.logits) for o in pre],"heldout_post_logits_sha256":[digest_array(o.logits) for o in post],
                "forward_calls":budget.calls-c0,"input_tokens":budget.tokens-t0,"exercise_forward_calls":exercise_calls,
                "exercise_input_tokens":exercise_tokens}
            arm_costs[arm]={"wall_seconds":time.monotonic()-arm_start,"forward_seconds":budget.forward_seconds-f0,"forward_calls":budget.calls-c0,"input_tokens":budget.tokens-t0}
            events.add("arm_end",arm=arm,reset_match=True,exercise_trials=len(rows))
        fingerprint_end=model.fingerprint();budget.check()
        if fingerprint_end!=fingerprint_start:raise RuntimeError("parameter/buffer fingerprint changed")
        contrasts={}
        for a,b in [("D_targeted","C_uniform"),("D_targeted","B_prompt"),("D_targeted","D_massed"),("Z_zero","B_prompt")]:
            if a in arm_results and b in arm_results:
                ra,rb=arm_results[a],arm_results[b]
                contrasts[f"{a} minus {b}"]={"accuracy_difference":ra["accuracy"]-rb["accuracy"],"verified_changed_difference":ra["verified_changed"]-rb["verified_changed"]}
        write_json(out/"tail_results.json",tail_results)
        write_json(out/"recovery.json",recovery_results)
        total_wall=time.monotonic()-budget.start
        peak_rss=None
        try:
            import resource
            peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
        except (ImportError,AttributeError): pass
        cuda_peak=None
        if cfg.adapter=="hf" and cfg.device=="cuda": cuda_peak=int(model.torch.cuda.max_memory_allocated())
        approximate_flops=2*(model.w1.size+model.w2.size)*budget.calls if cfg.adapter=="toy" else None
        costs={"total_wall_seconds":total_wall,"forward_seconds":budget.forward_seconds,
               "nonforward_seconds":max(0.,total_wall-budget.forward_seconds),"setup_seconds":setup_seconds,
               "profile_and_screen":profiling,"archive":archive_cost,"arms":arm_costs,
               "numerical_calibration":repeat_cost,"blind_adjudication":blind_cost,
               "process_peak_rss_bytes":peak_rss,"cuda_peak_allocated_bytes":cuda_peak,
               "toy_dense_matmul_flops_estimate":approximate_flops,
               "flops_scope":"toy matmul operations only; excludes other work; HF FLOPs unmeasured; wall time includes overhead through measurement",
               "parity_scope":"paired arms share profiling; shared overhead not free; external replay/learning requires end-to-end budget matching"}
        summary={"status":"COMPLETED","version":__version__,"seed":cfg.seed,"model":model_id,"schedule_blocks":points,
                 "arms":arm_results,"descriptive_contrasts":contrasts,"eligible_count":len(pool),"targeted_count":len(targeted),
                 "shared_utilization_threshold":threshold,"forward_calls":budget.calls,"input_tokens":budget.tokens,
                 "parameter_buffer_sha256_start":fingerprint_start,"parameter_buffer_sha256_end":fingerprint_end,
                 "parameters_unchanged":True,"integrity_thresholds":budget.policy.as_dict(),
                 "state_fork_discard_receipts":state_receipts,"blind_adjudicator_worker_sha256":manifest["adjudicator_worker_sha256"],"elapsed_seconds":time.monotonic()-budget.start,"finished_utc":utc(),
                 "basis":cfg.basis,"archive_sha256":archive_hash,"costs":costs,
                 "tail_scope":"curated local probes" if custom else "synthetic arithmetic tail only",
                 "recovery_proxy":{arm:{"success_rate":sum(r["success"] for r in rs)/len(rs),
                    "capped_mean_calls":sum(r["capped_calls"] for r in rs)/len(rs),"failures":sum(r["censored"] for r in rs)} for arm,rs in recovery_results.items()},
                 "statistical_scope":"descriptive single-run fixture or local checkpoint experiment; no efficacy claims"}
        fields=["arm","block","session","trial","task_id","selection","candidate","baseline_candidate","verified_answer","correct","baseline_correct","answered","changed","verified_new_relative_to_pair","conditional_option_confidence","brier_multiclass","delta_norm","delta_relative","activation_cosine","requested_alpha","truth_q","coherence_q","relevance_q","novelty_q","selected_coordinates","basis","subspace_residual","archive_signature","archive_signature_seen","archive_sha256"]
        csvrows=[{**r,**{f"{k}_q":v["q"] for k,v in r["qualification"].items()},"selected_coordinates":" ".join(map(str,r["selected_coordinates"]))} for r in all_trials]
        write_csv(out/"trials.csv",csvrows,fields)
        write_json(out/"summary.json",summary)
        (out/"report.md").write_text(report(summary),encoding="utf-8")
        events.add("complete",forward_calls=budget.calls,parameter_buffer_hash_match=True)
        events.close()
        write_json(out/"execution_costs.json",{"wall_to_report_seconds":time.monotonic()-budget.start,
            "scope":"includes setup, all forwards, profiling, observers, archive and report serialization; excludes this receipt and final checksum write"})
        seal(out)
        return summary
    except BaseException as exc:
        # Preserve incomplete records as failure evidence, never pretend success.
        if not events.f.closed:
            events.add("failed",error_type=type(exc).__name__,error=str(exc),forward_calls=budget.calls)
            events.close()
        # An incomplete output cannot retain a successful summary marker.
        (out/"summary.json").unlink(missing_ok=True)
        write_json(out/"failure.json",{"status":"FAILED","error_type":type(exc).__name__,"error":str(exc),
             "forward_calls":budget.calls,"input_tokens":budget.tokens,"elapsed_seconds":time.monotonic()-budget.start,"forward_seconds":budget.forward_seconds,"finished_utc":utc(),"interpretation":"partial data; no completed experiment claim"})
        seal(out)
        raise
