"""Preregistered, bounded, resumable Phase I job ledger; never persists model state.

All jobs are isolated, frozen runs. Resume means between sealed jobs, not within
model execution. Continuation requires explicitly declared history and checkpoint
identity; it does not establish the history or restoration causally.
"""
from dataclasses import asdict
import hashlib,json,time,re
from pathlib import Path
from . import __version__
from .config import Config
from .engine import run
from .io import file_sha,write_json,verify,utc

STAGES=("instrumentation","short","intermediate","long","extended","withdrawal","continuation","calibration")
def read_json(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def canonical(obj):return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def digest(obj):return hashlib.sha256(canonical(obj)).hexdigest()
def code_hashes():return {p.name:file_sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
def int_range(x,lo,hi):return type(x) is int and lo<=x<=hi

def initialize(plan_file,out):
    plan=read_json(plan_file)
    keys={"mode","objective","primary_metric","minimum_meaningful_effect","failure_policy","max_total_forward_calls","max_total_seconds","jobs"}
    if not isinstance(plan,dict) or set(plan)!=keys:raise ValueError("study plan keys must match example")
    if plan["mode"] not in ("independent","continuation") or plan["failure_policy"] not in ("stop","continue"):raise ValueError("invalid mode/failure policy")
    if not all(isinstance(plan[k],str) and plan[k].strip() for k in ("objective","primary_metric")):raise ValueError("declare objective and primary metric")
    effect=plan["minimum_meaningful_effect"]
    import math
    if type(effect) not in (int,float) or not math.isfinite(effect) or effect<=0:raise ValueError("positive finite prespecified effect required")
    if not int_range(plan["max_total_forward_calls"],1,10_000_000) or not int_range(plan["max_total_seconds"],1,31_536_000):raise ValueError("invalid total budget")
    jobs=plan["jobs"]
    if not isinstance(jobs,list) or not 1<=len(jobs)<=100:raise ValueError("1..100 explicit jobs required")
    seen=set();calls=seconds=0;normalized=[]
    for j in jobs:
        if not isinstance(j,dict) or set(j)!={"id","stage","config","history"}:raise ValueError("invalid job fields")
        if not isinstance(j["id"],str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}",j["id"]) or j["id"] in seen:raise ValueError("invalid/duplicate job id")
        seen.add(j["id"])
        if j["stage"] not in STAGES:raise ValueError("invalid stage")
        if not isinstance(j["config"],dict):raise ValueError("config needs object")
        raw=dict(j["config"])
        for k in ("model_dir","canary_file"):
            if raw.get(k):raw[k]=str(Path(raw[k]).resolve(strict=True))
        cfg=Config(**raw);cfg.validate()
        if cfg.adapter=="hf" and not cfg.expected_checkpoint_sha256:raise ValueError("locked HF jobs require expected checkpoint fingerprint from local identity pilot")
        history=j["history"]
        if plan["mode"]=="continuation":
            if not cfg.expected_checkpoint_sha256 or not isinstance(history,dict) or set(history)!={"source","exposure_unit","exposure","history_file"}:raise ValueError("continuation requires checkpoint fingerprint and documented history")
            if not all(isinstance(history[k],str) and history[k] for k in ("source","exposure_unit","history_file")) or not int_range(history["exposure"],0,10**18):raise ValueError("invalid history")
            hp=Path(history["history_file"]).resolve(strict=True)
            if not hp.is_file():raise ValueError("history must be local file")
            history={**history,"history_file":str(hp),"sha256":file_sha(hp),"provenance":"researcher asserted; hash establishes file identity only"}
        elif history is not None:raise ValueError("independent job history must be null")
        meta={"id":j["id"],"stage":j["stage"],"config":asdict(cfg),"history":history,
              "canary_sha256":file_sha(cfg.canary_file) if cfg.canary_file else None}
        normalized.append(meta);calls+=cfg.max_forward_calls;seconds+=cfg.max_seconds
    if calls>plan["max_total_forward_calls"] or seconds>plan["max_total_seconds"]:raise ValueError("job reservations exceed study budgets")
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    body={**plan,"jobs":normalized,"version":__version__,"created":utc(),"code_hashes":code_hashes(),
          "claim_scope":"Phase I frozen reset snapshots only; no persistent cohort, mid-run resume, training, or causal restoration claim"}
    write_json(out/"plan.json",body)
    (out/"plan.sha256").write_text(digest(body)+"\n",encoding="utf-8")
    (out/"jobs").mkdir()
    return status(out)

def locked(out):
    out=Path(out).resolve()
    plan=read_json(out/"plan.json")
    if digest(plan)!=(out/"plan.sha256").read_text().strip():raise RuntimeError("plan digest mismatch")
    if plan["version"]!=__version__ or plan["code_hashes"]!=code_hashes():raise RuntimeError("study code changed; new plan required")
    return out,plan

def status(out):
    out,plan=locked(out);rows=[];total_calls=0;total_seconds=0.;unplanned={p.name for p in (out/"jobs").iterdir()}-{j["id"] for j in plan["jobs"]}
    if unplanned:raise RuntimeError("unexpected study directories")
    for job in plan["jobs"]:
        p=out/"jobs"/job["id"]
        r={"id":job["id"],"stage":job["stage"],"seed":job["config"]["seed"],"basis":job["config"]["basis"],"alpha":job["config"]["alpha"],"history":job["history"]}
        if not p.exists():r["status"]="PENDING"
        elif p.is_symlink() or not p.is_dir() or not (p/"checksums.sha256").is_file():r["status"]="INCOMPLETE_STOP"
        elif not verify(p)[0]:r["status"]="INTEGRITY_STOP"
        else:
            start=p/"manifest.json"
            if start.is_file() and read_json(start)["configuration"]!=job["config"]:raise RuntimeError("run configuration differs from locked job")
            f=p/"failure.json";summ=p/"summary.json"
            if f.is_file():
                a=read_json(f);r.update(status="FAILED",error=a["error"],forward_calls=a["forward_calls"],elapsed_seconds=a["elapsed_seconds"])
            elif summ.is_file() and start.is_file():
                a=read_json(summ)
                if job["config"]["expected_checkpoint_sha256"] and a["parameter_buffer_sha256_start"]!=job["config"]["expected_checkpoint_sha256"]:raise RuntimeError("job checkpoint mismatch")
                r.update(status="COMPLETED",checkpoint=a["parameter_buffer_sha256_start"],forward_calls=a["forward_calls"],elapsed_seconds=read_json(p/"execution_costs.json")["wall_to_report_seconds"],
                         contrasts=a["descriptive_contrasts"],recovery_proxy=a["recovery_proxy"],reset_verified=a["parameters_unchanged"],archive_sha256=a["archive_sha256"])
            else:r["status"]="INTEGRITY_STOP"
            total_calls+=r.get("forward_calls",0);total_seconds+=r.get("elapsed_seconds",0)
        rows.append(r)
    return {"plan_sha256":digest(plan),"mode":plan["mode"],"claim_scope":plan["claim_scope"],"jobs":rows,"total_forward_calls":total_calls,"sum_job_elapsed_seconds":total_seconds}

def advance(out,max_jobs=1):
    if not int_range(max_jobs,1,100):raise ValueError("max_jobs must be 1..100")
    out,plan=locked(out)
    # Exclusive lock prevents simultaneous advancement; stale locks require manual review.
    lock=out/"advance.lock"
    with lock.open("x",encoding="utf-8") as f:f.write(utc()+"\n")
    try:
        for _ in range(max_jobs):
            st=status(out);states=[r["status"] for r in st["jobs"]]
            if any(s.endswith("_STOP") for s in states):raise RuntimeError("incomplete or corrupt job: preserve evidence, no automatic retry")
            if "FAILED" in states and plan["failure_policy"]=="stop":break
            pending=next((i for i,r in enumerate(st["jobs"]) if r["status"]=="PENDING"),None)
            if pending is None:break
            j=plan["jobs"][pending];cfg=Config(**j["config"])
            if st["total_forward_calls"]+cfg.max_forward_calls>plan["max_total_forward_calls"] or st["sum_job_elapsed_seconds"]+cfg.max_seconds>plan["max_total_seconds"]:raise RuntimeError("remaining budget insufficient")
            if j["history"] and file_sha(j["history"]["history_file"])!=j["history"]["sha256"]:raise RuntimeError("history changed")
            if cfg.canary_file and file_sha(cfg.canary_file)!=j["canary_sha256"]:raise RuntimeError("canary file changed")
            try:run(cfg,out/"jobs"/j["id"])
            except (Exception,KeyboardInterrupt):
                if not (out/"jobs"/j["id"]/"failure.json").is_file():raise
                if plan["failure_policy"]=="stop":break
                # KeyboardInterrupt must never trigger further experiments.
                import sys
                if isinstance(sys.exc_info()[1],KeyboardInterrupt):raise
        return status(out)
    finally:lock.unlink()

def compare_snapshots(a,b):
    a=Path(a);b=Path(b)
    for p in (a,b):
        if not verify(p)[0] or (p/"failure.json").exists():raise ValueError("comparison needs sealed completed runs")
    ma,mb=(read_json(p/"manifest.json") for p in (a,b));sa,sb=(read_json(p/"summary.json") for p in (a,b))
    if ma["version"]!=__version__ or mb["version"]!=__version__:raise ValueError("use same release")
    if ma["code_sha256"]!=mb["code_sha256"] or ma["splits"]!=mb["splits"]:raise ValueError("code or task populations differ")
    if any(ma[k]!=mb[k] for k in ("python","numpy","platform")):raise ValueError("runtime environment differs")
    for k in ("adapter","architecture","dtype","device","torch_version","layer"):
        if ma["model"].get(k)!=mb["model"].get(k):raise ValueError("model execution metadata differs")
    ca,cb=ma["configuration"],mb["configuration"]
    # Only checkpoint locator and explicitly expected fingerprint may differ.
    if {k:v for k,v in ca.items() if k not in ("model_dir","expected_checkpoint_sha256")}!={k:v for k,v in cb.items() if k not in ("model_dir","expected_checkpoint_sha256")}:raise ValueError("non-checkpoint configurations differ")
    if ma["curated_canary_sha256"]!=mb["curated_canary_sha256"]:raise ValueError("canary content differs")
    ta,tb=ma["model"].get("tokenizer_config_hash"),mb["model"].get("tokenizer_config_hash")
    if ta!=tb:raise ValueError("tokenizer/config identity differs")
    if sa.get("integrity_thresholds")!=sb.get("integrity_thresholds"):raise ValueError("locked numerical thresholds differ")
    if sa["arms"].keys()!=sb["arms"].keys():raise ValueError("arms differ")
    return {"scope":"descriptive frozen checkpoint contrast; different checkpoints do not identify a causal training mechanism",
        "checkpoint_a":sa["parameter_buffer_sha256_start"],"checkpoint_b":sb["parameter_buffer_sha256_start"],
        "same_checkpoint":sa["parameter_buffer_sha256_start"]==sb["parameter_buffer_sha256_start"],
        "reset_a":sa["parameters_unchanged"],"reset_b":sb["parameters_unchanged"],
        "arm_differences":{arm:{"heldout_accuracy_b_minus_a":sb["arms"][arm]["heldout_before_accuracy"]-sa["arms"][arm]["heldout_before_accuracy"],
                              "recovery_success_b_minus_a":sb["recovery_proxy"][arm]["success_rate"]-sa["recovery_proxy"][arm]["success_rate"]} for arm in sa["arms"]}}
