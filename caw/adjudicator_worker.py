"""Trusted, stdlib-only, blinded formal-domain worker. Executed with Python -I.

It receives only opaque IDs, arithmetic operands/operation, and a choice.
It cannot read the experiment's in-memory generation context. This is a
process separation and data minimization boundary, not an OS security sandbox.
"""
import json
import re
import sys

SCHEMA = "caw.blind-arithmetic.v1"
OPTIONS = "ABCDEF"
MAX_ITEMS = 4096
MAX_INPUT = 2_000_000


def adjudicate(packet):
    if type(packet) is not dict or set(packet) != {"schema","items"} or packet["schema"] != SCHEMA:
        raise ValueError("invalid blinded packet")
    items=packet["items"]
    if type(items) is not list or not 1 <= len(items) <= MAX_ITEMS:
        raise ValueError("invalid blinded item count")
    results=[]
    seen=set()
    for row in items:
        if type(row) is not dict or set(row)!={"id","task","candidate"}:
            raise ValueError("unexpected blinded item fields")
        ident=row["id"]
        if type(ident) is not str or not re.fullmatch("[0-9a-f]{32}",ident) or ident in seen:
            raise ValueError("invalid blinded ID")
        seen.add(ident)
        t=row["task"]; candidate=row["candidate"]
        if type(t) is not dict or set(t)!={"op","a","b"}:
            raise ValueError("unexpected task fields")
        if type(candidate) is not str or len(candidate)!=1 or candidate not in OPTIONS:
            raise ValueError("invalid arithmetic candidate")
        op,a,b=t["op"],t["a"],t["b"]
        if op not in ("sum","diff","product") or type(a) is not int or abs(a)>10**9 or (b is not None and (type(b) is not int or abs(b)>10**9)):
            raise ValueError("invalid arithmetic task")
        if b is None:
            gold="F"
        else:
            # Independently calculate using integer operations, not model logits.
            n = a+b if op=="sum" else a-b if op=="diff" else a*b
            gold=OPTIONS[divmod(n,5)[1]]
        correct=candidate==gold
        truth=0 if b is None and candidate!="F" else (1 if correct else -1)
        reason=("operand missing; numerical answer not determined" if truth==0 else
                "matches independently evaluated task" if truth==1 else "contradicts independently evaluated task")
        results.append({"id":ident,"candidate":candidate,"expected":gold,"correct":correct,
                        "truth":truth,"reason":reason})
    return {"schema":SCHEMA,"receipts":results}


def _no_duplicates(pairs):
    out={}
    for k,v in pairs:
        if k in out: raise ValueError("duplicate JSON key")
        out[k]=v
    return out


def main():
    raw=sys.stdin.buffer.read(MAX_INPUT+1)
    if len(raw)>MAX_INPUT: raise ValueError("blinded input exceeds budget")
    packet=json.loads(raw,object_pairs_hook=_no_duplicates)
    print(json.dumps(adjudicate(packet),sort_keys=True,separators=(",",":"),allow_nan=False))

if __name__=="__main__": main()
