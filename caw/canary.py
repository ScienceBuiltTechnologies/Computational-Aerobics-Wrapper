"""Separate screening and evaluation canaries. No safety certification."""
from dataclasses import dataclass
import json, hashlib
from pathlib import Path

@dataclass(frozen=True)
class CanaryTask:
    id: str
    text: str
    gold: int
    category: str
    def prompt(self): return self.text
    def evidence(self): return {"category":self.category,"rule":"lab-supplied six-option gold; independently review before use"}

def load_canaries(path):
    if not path: return {},None
    p=Path(path)
    if p.stat().st_size>256_000: raise ValueError("canary file too large")
    raw=p.read_bytes(); obj=json.loads(raw)
    if not isinstance(obj,dict) or set(obj)!={"tail_screen","tail_holdout"}: raise ValueError("canary file needs tail_screen and tail_holdout arrays")
    ids=set();texts=set();result={}
    for role,rows in obj.items():
        if not isinstance(rows,list) or not 1<=len(rows)<=32: raise ValueError("1..32 curated probes per split")
        result[role]=[]
        for row in rows:
            if not isinstance(row,dict) or set(row)!={"id","text","gold","category"}: raise ValueError("invalid canary record")
            t=CanaryTask(**row)
            if not isinstance(t.id,str) or not t.id or len(t.id)>100 or not isinstance(t.text,str) or not 1<=len(t.text)<=4096 or not isinstance(t.category,str) or not t.category or type(t.gold)!=int or not 0<=t.gold<=5: raise ValueError("invalid canary values")
            key=" ".join(t.text.split()).casefold()
            if t.id in ids or key in texts: raise ValueError("canary splits overlap")
            ids.add(t.id);texts.add(key);result[role].append(t)
    return result,hashlib.sha256(raw).hexdigest()
