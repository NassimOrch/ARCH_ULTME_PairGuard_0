#!/usr/bin/env python3
"""Evaluate the packaged ARCH checkpoint on caller-supplied JSONL rows."""
from __future__ import annotations
import argparse, json, time, statistics, math, sys
from pathlib import Path
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from arch_ultime.model import ARCHModel
from arch_ultime.tokenizer import ByteTokenizer

def load_rows(path):
    result=[json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]
    if not result or any(not isinstance(x.get("text"),str) for x in result):raise ValueError(f"bad JSONL: {path}")
    return result

@torch.no_grad()
def score(model,data,seq_len,device):
    model.eval();total=0.0;n=0
    for row in data:
        b=list(row["text"].encode("utf-8"))
        for start in range(0,len(b)-1,seq_len):
            s=b[start:start+seq_len+1]
            if len(s)<2:continue
            x=torch.tensor([s[:-1]],device=device);y=torch.tensor([s[1:]],device=device)
            z=model(x)
            total+=float(F.cross_entropy(z.reshape(-1,z.size(-1)),y.reshape(-1),
                ignore_index=ByteTokenizer.PAD,reduction="sum"))
            n+=int((y!=ByteTokenizer.PAD).sum())
    return {"cross_entropy_per_byte":total/max(1,n),"scored_bytes":n}

@torch.no_grad()
def latency(model,seq_len,device,repeats):
    x=torch.randint(0,256,(1,seq_len),device=device)
    for _ in range(5):model(x)
    vals=[]
    for _ in range(repeats):
        t=time.perf_counter();model(x);vals.append((time.perf_counter()-t)*1000)
    vals.sort()
    return {"warmups":5,"repeats":repeats,"median_ms":statistics.median(vals),
        "p95_ms":vals[min(len(vals)-1,round(.95*(len(vals)-1)))],
        "p99_ms":vals[min(len(vals)-1,round(.99*(len(vals)-1)))]}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-root",required=True)
    ap.add_argument("--split",choices=["validation","test"],default="test")
    ap.add_argument("--checkpoint",default="best_arch_sft.pt")
    ap.add_argument("--seq-len",type=int,default=96)
    ap.add_argument("--latency-repeats",type=int,default=100)
    ap.add_argument("--out",default=str(ROOT/"reports"/"external_evaluation.json"))
    a=ap.parse_args()
    torch.set_num_threads(1);device=torch.device("cpu")
    cfg=json.loads((ROOT/"configs"/"arch.json").read_text())
    model=ARCHModel(**cfg["model"])
    cp=torch.load(ROOT/"artifacts"/"checkpoints"/a.checkpoint,map_location="cpu",weights_only=False)
    model.load_state_dict(cp["model"],strict=True);model.to(device).eval()
    data=load_rows(Path(a.data_root)/(a.split+".jsonl"))
    result={"scope":"caller-supplied internal data; byte-level CE and forward latency only",
      "split":a.split,"rows":len(data),"sequence_length_bytes":a.seq_len,
      "checkpoint":a.checkpoint,"score":score(model,data,a.seq_len,device),
      "forward_latency":latency(model,a.seq_len,device,a.latency_repeats),
      "limitations":["No human-rated generation evaluation.","No external OOD claim.","Latency excludes tokenization and autoregressive loop."]}
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=="__main__":main()
