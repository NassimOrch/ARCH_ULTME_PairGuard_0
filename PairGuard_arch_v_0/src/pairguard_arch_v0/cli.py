from __future__ import annotations
import argparse,json,sys
from pathlib import Path
from .ledger import init_workspace,verify_ledger,append_record
from .core import ObservationEvent,ObservationStatus
from .engine import PairGuardEngine

def main(argv=None):
    p=argparse.ArgumentParser(prog="pairguard-arch")
    sp=p.add_subparsers(dest="cmd",required=True)
    a=sp.add_parser("init"); a.add_argument("workspace")
    b=sp.add_parser("verify"); b.add_argument("workspace")
    c=sp.add_parser("observe"); c.add_argument("workspace"); c.add_argument("event_json")
    d=sp.add_parser("assess"); d.add_argument("workspace")
    args=p.parse_args(argv)
    if args.cmd=="init":
        init_workspace(args.workspace); print(json.dumps({"initialized":str(Path(args.workspace).resolve())})); return 0
    if args.cmd=="verify":
        print(json.dumps(verify_ledger(args.workspace),indent=2)); return 0
    if args.cmd=="observe":
        payload=json.loads(Path(args.event_json).read_text("utf-8"))
        rec=append_record(args.workspace,"observation",payload)
        print(json.dumps({"sequence":rec["sequence"],"record_hash":rec["record_hash"]},indent=2)); return 0
    if args.cmd=="assess":
        from .ledger import _load,_read
        root=Path(args.workspace).resolve(); ws=_load(root); rows=_read(root,ws)
        events=[]
        for row in rows:
            if row.get("event_type")=="observation":
                d=row["payload"].copy(); d["status"]=ObservationStatus(d["status"])
                events.append(ObservationEvent(**d))
        print(json.dumps(PairGuardEngine().assess(events),indent=2)); return 0
    return 2
if __name__=="__main__": raise SystemExit(main())
