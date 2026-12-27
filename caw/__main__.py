from dataclasses import replace
import argparse
import json
import sys
from pathlib import Path
from . import __version__
from .config import Config
from .engine import run
from .io import verify
from .study import initialize,advance,status,compare_snapshots

def main(argv=None):
    p=argparse.ArgumentParser(description="CAW Phase I research instrument. No background services or training.")
    p.add_argument("--version",action="version",version=__version__)
    sub=p.add_subparsers(dest="command",required=True)
    r=sub.add_parser("run",help="run a bounded local experiment in a new directory")
    r.add_argument("--config",help="JSON config; omit for default toy pilot")
    r.add_argument("--out",required=True,help="new output directory (never overwritten)")
    r.add_argument("--seed",type=int,help="override only the experimental seed")
    v=sub.add_parser("verify",help="check completed/failed report files against checksum manifest")
    v.add_argument("--out",required=True)
    i=sub.add_parser("inspect",help="print report.md from completed run")
    i.add_argument("--out",required=True)
    q=sub.add_parser("study-init",help="lock explicit Phase I study plan in new directory")
    q.add_argument("--plan",required=True);q.add_argument("--out",required=True)
    q=sub.add_parser("study-step",help="execute next locked job(s); resume only between jobs")
    q.add_argument("--out",required=True);q.add_argument("--max-jobs",type=int,default=1)
    q=sub.add_parser("study-status",help="verify and summarize locked study")
    q.add_argument("--out",required=True)
    q=sub.add_parser("compare-snapshots",help="descriptive matched frozen checkpoint comparison")
    q.add_argument("--a",required=True);q.add_argument("--b",required=True)
    args=p.parse_args(argv)
    try:
        if args.command=="run":
            cfg=Config.load(args.config)
            if args.seed is not None:cfg=replace(cfg,seed=args.seed)
            result=run(cfg,args.out)
            print(f"COMPLETED: {Path(args.out).resolve()}")
            print(f"Forward calls: {result['forward_calls']}; parameter integrity: {result['parameters_unchanged']}")
            print("See report.md and summary.json. Reset match is expected; no durable benefit claimed.")
        elif args.command=="verify":
            ok,results=verify(args.out)
            for name,value in results:print(("OK  " if value else "FAIL")+" "+name)
            print("Checksum validation passed" if ok else "Checksum validation failed")
            return 0 if ok else 1
        elif args.command in ("study-init","study-step","study-status","compare-snapshots"):
            result=(initialize(args.plan,args.out) if args.command=="study-init" else
                    advance(args.out,args.max_jobs) if args.command=="study-step" else
                    status(args.out) if args.command=="study-status" else compare_snapshots(args.a,args.b))
            print(json.dumps(result,indent=2,allow_nan=False))
            if args.command=="study-step" and any(j["status"]=="FAILED" or j["status"].endswith("_STOP") for j in result["jobs"]):return 1
        else:
            path=Path(args.out)
            if (path/"failure.json").exists():raise ValueError("run failed; inspect failure.json")
            print((path/"report.md").read_text(encoding="utf-8"))
        return 0
    except (Exception,KeyboardInterrupt) as exc:
        print(f"CAW stopped: {type(exc).__name__}: {exc}",file=sys.stderr)
        return 1

if __name__=="__main__":sys.exit(main())
