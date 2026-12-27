from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import os
from datetime import datetime, timezone

def utc():
    return datetime.now(timezone.utc).isoformat()

def write_json(path,obj):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",encoding="utf-8",newline="\n") as f:
        json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False); f.write("\n")
    os.replace(tmp,path)

def write_csv(path,rows,fields):
    with Path(path).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        w.writeheader();w.writerows(rows)

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def seal(path):
    path=Path(path)
    files=sorted(p for p in path.iterdir() if p.is_file() and p.name!="checksums.sha256")
    with (path/"checksums.sha256").open("w",encoding="utf-8",newline="\n") as f:
        for p in files:f.write(f"{file_sha(p)}  {p.name}\n")

def verify(path):
    path=Path(path); checks=path/"checksums.sha256"
    results=[]; seen=set()
    for line in checks.read_text(encoding="utf-8").splitlines():
        digest,name=line.split("  ",1)
        if Path(name).name!=name or name in seen or len(digest)!=64:raise ValueError("invalid checksum manifest")
        seen.add(name);p=path/name
        results.append((name,p.is_file() and not p.is_symlink() and file_sha(p)==digest))
    actual={p.name for p in path.iterdir() if p.is_file() and p.name!="checksums.sha256"}
    return bool(results) and actual==seen and all(v for _,v in results),results

class EventLog:
    def __init__(self,path):
        self.f=Path(path).open("x",encoding="utf-8",newline="\n")
        self.seq=0
    def add(self,kind,**data):
        self.seq+=1
        self.f.write(json.dumps({"seq":self.seq,"kind":kind,**data},sort_keys=True,allow_nan=False)+"\n")
        self.f.flush()
    def close(self): self.f.close()
