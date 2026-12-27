"""Audit the fresh v0.3 grid against the exact historical v0.2 archive.
Run from release root: python verify_validation.py
No model execution or evidence changes.
"""
from pathlib import Path
from zipfile import ZipFile
import json
import csv
import io
from caw.io import verify, file_sha
from caw.study import status
from caw.adjudicator import digest, validate

ROOT=Path(__file__).resolve().parent
history=ROOT/"history"/"CAW-0.2-Licensed-v0.3.3-Research-Release.zip"
expected=(ROOT/"history"/"SHA256SUMS").read_text().split()[0]
if file_sha(history)!=expected: raise RuntimeError("historical archive checksum mismatch")

def require(condition,message):
    if not condition:raise RuntimeError(message)

def audit_run(p):
    require(verify(p)[0],"invalid run seal")
    ev=[json.loads(l) for l in (p/"events.jsonl").read_text().splitlines()]
    receipt=None;packet=None;seen=set();forks=batches=choices=incorrect=0
    for e in ev:
        kind=e["kind"]
        if kind=="blind_request":
            require(packet is None,"unclosed blind batch")
            packet=e["packet"]
            require(digest(packet)==e["sha256"],"packet digest mismatch")
            require(all(set(x)=={"id","task","candidate"} and set(x["task"])=={"op","a","b"} for x in packet["items"]),"unexpected blinded field")
        elif kind=="blind_receipt":
            require(packet is not None and receipt is None,"unexpected receipt")
            require(digest(e["response"])==e["sha256"],"receipt digest mismatch")
            receipt=validate(packet,e["response"]);batches+=1;choices+=len(receipt)
        elif kind=="blind_join":
            require(receipt is not None,"mapping before scoring")
            for ident in (e["baseline_id"],e["candidate_id"]):
                require(ident in receipt and ident not in seen,"invalid mapping")
                seen.add(ident)
        elif kind=="exercise":
            if e["changed"] and not e["correct"]:incorrect+=1
        elif kind=="state_fork":
            require(receipt is not None and seen==set(receipt),"incomplete mapping")
            require(e["outcome"]=="DISCARDED" and e["base_sha256"]==e["result_sha256"] and e["base_revision"]==e["result_revision"] and not e["committed_keys"],"state discard mismatch")
            forks+=1;packet=None;receipt=None;seen=set()
    s=json.loads((p/"summary.json").read_text())
    require(packet is None and forks==batches==s["state_fork_discard_receipts"]==s["costs"]["blind_adjudication"]["batches"],"state or batch count mismatch")
    require(choices==s["costs"]["blind_adjudication"]["candidates"],"candidate count mismatch")
    require(s["parameters_unchanged"] and all(a["reset_match"] for a in s["arms"].values()),"integrity violation")
    require(all(v==0 for v in s["integrity_thresholds"].values()),"toy tolerance")
    return forks,choices,incorrect,s["costs"]["blind_adjudication"]["wall_seconds"],s["costs"]["total_wall_seconds"]

def main():
    ledger=status(ROOT/"examples"/"grid-v03")
    require(len(ledger["jobs"])==40 and all(r["status"]=="COMPLETED" for r in ledger["jobs"]),"grid incomplete")
    rows=[]
    with ZipFile(history) as z:
        require(z.testzip() is None,"invalid historical zip")
        for j in ledger["jobs"]:
            p=ROOT/"examples"/"grid-v03"/"jobs"/j["id"]
            forks,choices,incorrect,blind_wall,total_wall=audit_run(p)
            prefix="CAW-0.2/examples/grid/jobs/"+j["id"]+"/"
            prior=z.read(prefix+"trials.csv")
            actual=(p/"trials.csv").read_bytes()
            old=json.loads(z.read(prefix+"summary.json"));new=json.loads((p/"summary.json").read_text())
            rows.append({"job":j["id"],"trial_csv_identical":prior==actual,"arm_metrics_identical":old["arms"]==new["arms"],"forward_calls":j["forward_calls"],
                "discarded_branches":forks,"blind_choices":choices,"incorrect_changed_candidates":incorrect,"blind_wall_seconds":blind_wall,"measurement_wall_seconds":total_wall})
    result={"scope":"synthetic regression only; reused v0.2 seed grid, not independent model evidence","historical_archive_sha256":expected,
            "runs":len(rows),"forward_calls":sum(r["forward_calls"] for r in rows),"trial_csv_identical_runs":sum(r["trial_csv_identical"] for r in rows),
            "arm_metrics_identical_runs":sum(r["arm_metrics_identical"] for r in rows),"discarded_branches":sum(r["discarded_branches"] for r in rows),
            "blind_choices":sum(r["blind_choices"] for r in rows),"incorrect_changed_candidates":sum(r["incorrect_changed_candidates"] for r in rows),
            "blind_wall_seconds":sum(r["blind_wall_seconds"] for r in rows),"measurement_wall_seconds":sum(r["measurement_wall_seconds"] for r in rows),"jobs":rows}
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=="__main__":main()
