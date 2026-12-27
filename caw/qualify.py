"""Comparative metrics and legacy local scorer; v0.3 engine uses blind receipts."""
from .tasks import expected, OPTIONS, LABELS
from .mathops import probs
import numpy as np

def qualify(task,logits,baseline_logits):
    p=probs(logits); q=probs(baseline_logits)
    answer=int(np.argmax(p)); base=int(np.argmax(q)); gold=expected(task)
    is_new=answer!=base
    truth=0 if task.b is None and answer!=5 else (1 if answer==gold else -1)
    truth_reason=("operand missing; numerical answer not determined" if truth==0 else
                  "matches independently evaluated task" if truth==1 else
                  "contradicts independently evaluated task")
    return _assemble(task,p,q,answer,base,gold,truth,truth_reason)

def qualify_from_receipts(task,logits,baseline_logits,candidate_receipt,baseline_receipt):
    p=probs(logits); q=probs(baseline_logits)
    answer=int(np.argmax(p)); base=int(np.argmax(q))
    if candidate_receipt["candidate"]!=LABELS[answer] or baseline_receipt["candidate"]!=LABELS[base]:
        raise RuntimeError("blind candidate mapping mismatch")
    if candidate_receipt["expected"]!=baseline_receipt["expected"]:
        raise RuntimeError("blind reference mismatch")
    gold=LABELS.index(candidate_receipt["expected"])
    return _assemble(task,p,q,answer,base,gold,candidate_receipt["truth"],candidate_receipt["reason"])

def _assemble(task,p,q,answer,base,gold,truth,truth_reason):
    is_new=answer!=base
    return {
        "candidate":LABELS[answer],"candidate_value":OPTIONS[answer],
        "baseline_candidate":LABELS[base],"verified_answer":LABELS[gold],
        "conditional_option_confidence":float(p[answer]),
        "conditional_option_probabilities":[float(x) for x in p],
        "correct":answer==gold,"baseline_correct":base==gold,"answered":answer!=5,
        "changed":is_new,"verified_new_relative_to_pair":is_new and truth==1,
        "qualification":{
            "coherence":{"q":1,"reason":"valid member of constrained six-option vocabulary"},
            "relevance":{"q":1,"reason":"choice concerns the requested formal problem"},
            "novelty":{"q":1 if is_new else -1,"reason":"different from paired baseline choice" if is_new else "same as paired baseline choice"},
            "truth":{"q":truth,"reason":truth_reason},
        },
        "evidence":task.evidence(),"novelty_scope":"paired baseline option only; not structural or corpus novelty",
        "brier_multiclass":float(np.sum((p-np.eye(6)[gold])**2)),
        "baseline_brier_multiclass":float(np.sum((q-np.eye(6)[gold])**2)),
    }
