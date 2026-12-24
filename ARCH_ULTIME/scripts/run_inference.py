#!/usr/bin/env python3
"""Local ARCH_ULTIME inference using the selected research checkpoint."""
from __future__ import annotations
import argparse, json, sys, uuid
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
    p.add_argument("--checkpoint",default="ARCH_ULTIME_complete_final_inference.pt")
    p.add_argument("--max-new-tokens",type=int,default=120)
    p.add_argument("--temperature",type=float,default=0.8)
    p.add_argument("--top-p",type=float,default=0.9)
    p.add_argument("--seed",type=int,default=20261222)
    p.add_argument("--request-id",default=None)
    p.add_argument("--principal",default="local")
    p.add_argument("--audit-log",default=str(ROOT/"reports"/"local_inference_audit.jsonl"))
    a=p.parse_args()
    if not 1<=a.max_new_tokens<=4096: p.error("--max-new-tokens must be in [1,4096]")
    if not 0<a.top_p<=1: p.error("--top-p must be in (0,1]")
    ckpt_path=ROOT/"artifacts"/"checkpoints"/a.checkpoint
    if not ckpt_path.is_file(): raise FileNotFoundError(ckpt_path)
    torch.set_num_threads(1)
    cfg=json.loads((ROOT/"configs"/"arch.json").read_text(encoding="utf-8"))
    model=ARCHModel(**cfg["model"])
    state=torch.load(ckpt_path,map_location="cpu",weights_only=False)
    model.load_state_dict(state["model"],strict=True)
    model.eval()
    policy=json.loads((ROOT/"configs"/"security_policy.json").read_text(encoding="utf-8"))["principals"]
    nucleus=NUCLEUS6(a.audit_log,policy=policy)
    runner=ARCHN(model,ByteTokenizer(),nucleus=nucleus,principal=a.principal)
    result=runner.respond(a.prompt,max_new_tokens=a.max_new_tokens,temperature=a.temperature,
        top_p=a.top_p,request_id=a.request_id or str(uuid.uuid4()),seed=a.seed)
    print(result["response"])
    print(json.dumps({k:result[k] for k in ("request_id","route","cache_hit","audit_hash")},indent=2))
if __name__=="__main__": main()
