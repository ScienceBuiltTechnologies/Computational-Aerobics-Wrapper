"""Bounded arithmetic proxies. Neither a new-solution benchmark nor safety certification."""
from dataclasses import replace, asdict
import time
from .tasks import expected
from .mathops import probs
from .io import write_json,file_sha

def signature(task,choice):
    return f"{task.op}:{task.a%5}:{task.b%5 if task.b is not None else 'missing'}:{int(choice)}"

def reference_archive(model,budget,cfg,data,pool,targeted,basis,out,choose,profile_reference):
    records=list(profile_reference); seen={r["signature"] for r in records}
    for i,t in enumerate(data["archive"]):
        # One matched ordinary score plus one uniform score; no feedback to model.
        for arm in ("B_prompt","C_uniform"):
            iv=None if arm=="B_prompt" else choose(cfg,pool,targeted,arm,-2,i,basis=basis)[0]
            o=budget.infer(model,t,iv); choice=int(o.logits.argmax())
            key=signature(t,choice);seen.add(key)
            records.append({"task_id":t.id,"arm":arm,"signature":key,"correct":choice==expected(t)})
    write_json(out/"novelty_reference.json",{"scope":"exact modular arithmetic signatures only; novel-in-archive is not structural novelty",
        "profile_corpus":[asdict(t) for t in data["profile"]],"reference":records})
    return seen,file_sha(out/"novelty_reference.json")

def recovery_assay(model,budget,cfg,tasks,arm,pool,targeted,basis,choose):
    rows=[]
    for i,t in enumerate(tasks):
        c0=budget.calls;t0=budget.tokens;start=time.monotonic();first=None
        outcomes=[]
        # Always spend matched two-attempt opportunity; first valid is cost endpoint.
        for j,variant in enumerate(("alternate","standard")):
            probe=replace(t,variant=variant)
            iv=choose(cfg,pool,targeted,arm,-3,i*2+j,basis=basis)[0] if arm in ("C_uniform","D_targeted","D_massed","Z_zero") else None
            o=budget.infer(model,probe,iv);ok=int(o.logits.argmax())==expected(probe)
            outcomes.append(bool(ok))
            if ok and first is None:
                first={"calls":budget.calls-c0,"tokens":budget.tokens-t0 if o.token_count is not None else None,"seconds":time.monotonic()-start}
        rows.append({"task_id":t.id,"success":first is not None,"first_verified":first,
            "outcomes":outcomes,"budget_calls":2,"spent_calls":budget.calls-c0,
            "spent_tokens":budget.tokens-t0 if o.token_count is not None else None,
            "capped_calls":first["calls"] if first else 2,"censored":first is None,
            "initial_success":outcomes[0],"assay_scope":"arithmetic answer/paraphrase proxy; not distinct valid solution recovery"})
    return rows
