#!/usr/bin/env python3
"""Train ARCH_ULTIME from an externally prepared JSONL corpus.

Expected files: train.jsonl and validation.jsonl; each line is {"text": "..."}.
The dataset is intentionally not redistributed with this project.
"""
from __future__ import annotations
import argparse, json, math, random, os, time, hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT/"src"))
from arch_ultime.model import ARCHModel
from arch_ultime.tokenizer import ByteTokenizer

def rows(path):
    out=[json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    if not out or any(not isinstance(r.get("text"),str) for r in out):
        raise ValueError(f"invalid dataset: {path}")
    return out

def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()

def make_batch(data,batch_size,seq_len,rng,device):
    xs=[];ys=[]
    for _ in range(batch_size):
        raw=list(data[rng.randrange(len(data))]["text"].encode("utf-8"))
        need=seq_len+1
        if len(raw)>=need:
            start=rng.randrange(len(raw)-need+1); part=raw[start:start+need]
        else: part=raw+[ByteTokenizer.PAD]*(need-len(raw))
        xs.append(part[:-1]);ys.append(part[1:])
    return torch.tensor(xs,dtype=torch.long,device=device),torch.tensor(ys,dtype=torch.long,device=device)

@torch.no_grad()
def evaluate(model,data,seq_len,device):
    model.eval();total=0.0;count=0
    for row in data:
        raw=list(row["text"].encode("utf-8"))
        for start in range(0,max(0,len(raw)-1),seq_len):
            part=raw[start:start+seq_len+1]
            if len(part)<2:continue
            x=torch.tensor([part[:-1]],dtype=torch.long,device=device)
            y=torch.tensor([part[1:]],dtype=torch.long,device=device)
            z=model(x)
            loss=F.cross_entropy(z.reshape(-1,z.size(-1)),y.reshape(-1),
                ignore_index=ByteTokenizer.PAD,reduction="sum")
            total+=float(loss);count+=int((y!=ByteTokenizer.PAD).sum())
    model.train()
    if count==0:raise ValueError("validation contains no scored bytes")
    return total/count

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-root",required=True)
    ap.add_argument("--config",default=str(ROOT/"configs"/"arch.json"))
    ap.add_argument("--steps",type=int,default=1700)
    ap.add_argument("--batch-size",type=int,default=4)
    ap.add_argument("--seq-len",type=int,default=96)
    ap.add_argument("--lr",type=float,default=3.5e-4)
    ap.add_argument("--seed",type=int,default=20261222)
    ap.add_argument("--out",default=str(ROOT/"artifacts"/"checkpoints"/"external_training.pt"))
    a=ap.parse_args()
    if a.steps<1 or a.batch_size<1 or a.seq_len<2:raise ValueError("invalid training settings")
    d=Path(a.data_root);train=rows(d/"train.jsonl");val=rows(d/"validation.jsonl")
    cfg=json.loads(Path(a.config).read_text(encoding="utf-8"))
    cfgm=cfg["model"]
    if a.seq_len>int(cfgm["max_seq_len"]):raise ValueError("seq-len exceeds model max_seq_len")
    torch.set_num_threads(1);random.seed(a.seed);torch.manual_seed(a.seed)
    device=torch.device("cuda" if torch.cuda.is_available() and cfg.get("use_cuda",False) else "cpu")
    model=ARCHModel(**cfgm).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=float(cfg.get("weight_decay",0.01)))
    rng=random.Random(a.seed);best=float("inf");history=[];t0=time.time()
    for step in range(1,a.steps+1):
        x,y=make_batch(train,a.batch_size,a.seq_len,rng,device)
        opt.zero_grad(set_to_none=True);logits=model(x)
        loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),
            ignore_index=ByteTokenizer.PAD)
        if not torch.isfinite(loss):raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),float(cfg.get("grad_clip",1.0)))
        if not torch.isfinite(grad):raise FloatingPointError(f"non-finite grad at step {step}")
        opt.step()
        if step%100==0 or step==a.steps:
            v=evaluate(model,val,a.seq_len,device);history.append({"step":step,"train_ce":float(loss),"validation_ce":v})
            state={"model":model.state_dict(),"optimizer":opt.state_dict(),"step":step,
                   "config":cfg,"seed":a.seed,"train_sha256":digest(d/"train.jsonl"),
                   "validation_sha256":digest(d/"validation.jsonl"),"history":history}
            best=min(best,v);state["best_validation_ce"]=best
            out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
            tmp=out.with_suffix(out.suffix+".tmp");torch.save(state,tmp)
            with tmp.open("rb+") as f:os.fsync(f.fileno())
            os.replace(tmp,out)
            print(json.dumps({"step":step,"train_ce":float(loss),"validation_ce":v,"elapsed_s":time.time()-t0}),flush=True)
    print(json.dumps({"checkpoint":str(Path(a.out).resolve()),"steps":a.steps,
        "train_rows":len(train),"validation_rows":len(val),"best_validation_ce":best,
        "train_sha256":digest(d/"train.jsonl"),"validation_sha256":digest(d/"validation.jsonl")},indent=2))
if __name__=="__main__":main()
