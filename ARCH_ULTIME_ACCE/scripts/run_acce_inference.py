#!/usr/bin/env python3
"""Local inference with the experimental ARCH_ULTIME ACCE-C-EMB checkpoint."""
from __future__ import annotations
import argparse,json,sys,uuid
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from arch_ultime.model import ARCHModel
from arch_ultime.orchestration import ARCHN
from arch_ultime.governance import NUCLEUS6
from arch_ultime.tokenizer import ByteTokenizer

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--prompt",required=True)
    p.add_argument("--checkpoint",default="ARCH_ULTIME_ACCE_C_EMB_120steps_seq96.pt")
    p.add_argument("--max-new-tokens",type=int,default=120)
    p.add_argument("--temperature",type=float,default=.8)
    p.add_argument("--top-p",type=float,default=.9)
    p.add_argument("--request-id",default=None)
    p.add_argument("--principal",default="local")
    p.add_argument("--audit-log",default=str(ROOT/"reports"/"acce_inference_audit.jsonl"))
    a=p.parse_args()
    torch.set_num_threads(1)
    cfg=json.loads((ROOT/"configs/arch_acce.json").read_text(encoding="utf-8"))
    model=ARCHModel(**cfg["model"])
    cp=ROOT/"artifacts/checkpoints"/a.checkpoint
    state=torch.load(cp,map_location="cpu",weights_only=False)
    model.load_state_dict(state["model"],strict=True);model.eval()
    policy=json.loads((ROOT/"configs/security_policy.json").read_text())["principals"]
    runner=ARCHN(model,ByteTokenizer(),nucleus=NUCLEUS6(a.audit_log,policy=policy),principal=a.principal)
    res=runner.respond(a.prompt,max_new_tokens=a.max_new_tokens,temperature=a.temperature,
        top_p=a.top_p,request_id=a.request_id or str(uuid.uuid4()))
    print(res["response"])
    print(json.dumps({k:res[k] for k in ("request_id","route","cache_hit","audit_hash")},indent=2))
if __name__=="__main__":main()
