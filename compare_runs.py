"""Descriptive comparison across completed CAW runs; never pools model families."""
import argparse
from collections import defaultdict
import json, math, statistics
from pathlib import Path
from caw.io import verify

def main():
    p=argparse.ArgumentParser(description="Print per-checkpoint descriptive seed-block contrasts")
    p.add_argument("runs",nargs="+")
    args=p.parse_args()
    groups=defaultdict(list); failed=[]
    for path in map(Path,args.runs):
        okay,_=verify(path)
        if not okay: raise SystemExit(f"checksum validation failed: {path}")
        if (path/"failure.json").exists():
            failed.append({"run":str(path),**json.loads((path/"failure.json").read_text())})
            continue
        s=json.loads((path/"summary.json").read_text())
        if s["status"]!="COMPLETED" or not s["parameters_unchanged"]:raise SystemExit(f"not a valid completed run: {path}")
        m=json.loads((path/"manifest.json").read_text())
        config={k:v for k,v in m["configuration"].items() if k not in ("seed","model_dir")}
        key=(s["model"]["checkpoint"],s["model"]["layer"],json.dumps(config,sort_keys=True),
             s["model"].get("tokenizer_config_hash",""),m["version"],json.dumps(m["code_sha256"],sort_keys=True))
        groups[key].append(s)
    result=[]
    for key,runs in groups.items():
        seeds=[s["seed"] for s in runs]
        if len(seeds)!=len(set(seeds)):raise SystemExit("duplicate seed within identical checkpoint/configuration")
        contrasts={}
        names=set.intersection(*(set(s["descriptive_contrasts"]) for s in runs))
        for name in sorted(names):
            values=[s["descriptive_contrasts"][name]["accuracy_difference"] for s in runs]
            contrasts[name]={"per_seed_accuracy_difference":values,"mean_difference":statistics.mean(values),
                             "sample_sd":statistics.stdev(values) if len(values)>1 else None}
        result.append({"checkpoint":key[0],"layer":key[1],"configuration_without_seed":json.loads(key[2]),
                       "code_sha256":json.loads(key[5]),"version":key[4],"seeds":seeds,"contrasts":contrasts})
    print(json.dumps({"groups":result,"failed_runs":failed,
        "interpretation":"descriptive seed-level comparisons only; no significance tests or efficacy claim"},indent=2))
if __name__=="__main__":main()
