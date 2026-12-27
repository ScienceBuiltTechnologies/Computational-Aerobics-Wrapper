"""Process-isolated arithmetic adjudication with blinded, shuffled candidate IDs."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time
from .adjudicator_worker import SCHEMA, MAX_ITEMS, MAX_INPUT
from .tasks import LABELS, Task

WORKER = Path(__file__).with_name("adjudicator_worker.py").resolve()

def canonical(packet):
    return json.dumps(packet,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def digest(packet): return hashlib.sha256(canonical(packet)).hexdigest()

def worker_sha256(): return hashlib.sha256(WORKER.read_bytes()).hexdigest()

def prepare(pairs):
    """pairs = [(Task, baseline option index, exercise option index), ...].
    The returned mapping stays in the controller, never in the worker packet.
    """
    if not 1 <= len(pairs) <= MAX_ITEMS//2:
        raise ValueError("invalid adjudication batch")
    items=[]; mapping=[]; seen=set()
    for task,base,candidate in pairs:
        if type(task) is not Task: raise ValueError("blind worker supports formal arithmetic only")
        ids=[]
        for choice in (base,candidate):
            if type(choice) is not int or not 0<=choice<len(LABELS):raise ValueError("invalid option index")
            ident=secrets.token_hex(16)
            while ident in seen: ident=secrets.token_hex(16)
            seen.add(ident); ids.append(ident)
            items.append({"id":ident,"task":{"op":task.op,"a":task.a,"b":task.b},"candidate":LABELS[choice]})
        mapping.append(tuple(ids))
    secrets.SystemRandom().shuffle(items)
    return {"schema":SCHEMA,"items":items},mapping


def execute(packet,*,timeout_seconds=20.,expected_worker_sha=None):
    raw=canonical(packet)
    if len(raw)>MAX_INPUT: raise ValueError("blinded input exceeds budget")
    if not 0<timeout_seconds<=60: raise ValueError("invalid worker timeout")
    sha=worker_sha256()
    if expected_worker_sha is not None and sha!=expected_worker_sha: raise RuntimeError("adjudicator worker changed")
    # Fresh interpreter, no package installation, no inherited Python path,
    # empty working directory, minimized environment, stdin/stdout only.
    env={k:os.environ[k] for k in ("SYSTEMROOT","WINDIR","TEMP","TMP","TMPDIR") if k in os.environ}
    start=time.monotonic()
    with tempfile.TemporaryDirectory(prefix="caw-adjudicate-") as cwd:
        result=subprocess.run([sys.executable,"-I","-B","-X","utf8",str(WORKER)],input=raw,
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd=cwd,env=env,timeout=timeout_seconds,check=False)
    if result.returncode!=0 or len(result.stdout)>2_000_000:
        raise RuntimeError("blind adjudicator failed or exceeded response budget")
    if worker_sha256()!=sha: raise RuntimeError("adjudicator worker changed during execution")
    response=json.loads(result.stdout)
    receipts=validate(packet,response)
    return response,receipts,time.monotonic()-start


def validate(packet,response):
    if type(response) is not dict or set(response)!={"schema","receipts"} or response["schema"]!=SCHEMA:
        raise RuntimeError("invalid blind response")
    expected={r["id"]:r["candidate"] for r in packet["items"]}
    rows=response["receipts"]
    if type(rows) is not list or len(rows)!=len(expected):raise RuntimeError("missing blind receipts")
    by_id={}
    for row in rows:
        if type(row) is not dict or set(row)!={"id","candidate","expected","correct","truth","reason"}:
            raise RuntimeError("invalid receipt fields")
        ident=row["id"]
        if ident not in expected or ident in by_id or row["candidate"]!=expected[ident]:
            raise RuntimeError("unmatched blind receipt")
        if row["expected"] not in LABELS or type(row["correct"]) is not bool or row["correct"]!=(row["candidate"]==row["expected"]):
            raise RuntimeError("inconsistent blind receipt")
        if type(row["truth"]) is not int or row["truth"] not in (-1,0,1) or (row["truth"]==1)!=row["correct"]:
            raise RuntimeError("inconsistent ternary receipt")
        if type(row["reason"]) is not str or not row["reason"]:raise RuntimeError("missing rubric reason")
        by_id[ident]=row
    return by_id
