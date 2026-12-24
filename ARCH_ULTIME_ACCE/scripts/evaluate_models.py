#!/usr/bin/env python3
"""Matched evaluation of ARCH baseline, ACCE-C adaptation, and Transformer baseline.

Data remains external to the release. All models use the same byte streams,
sequence length, evaluation rows, CPU thread count, and forward-latency protocol.
This script measures token-level CE and forward latency only; it does not certify
generation quality, OOD performance, or production security.
"""
from __future__ import annotations
import argparse, hashlib, json, math, platform, statistics, time, sys
from pathlib import Path
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from arch_ultime.model import ARCHModel
from arch_ultime.baseline import TransformerBaseline
from arch_ultime.tokenizer import ByteTokenizer

def read_rows(path):
    rows=[json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or any(not isinstance(r.get("text"),str) for r in rows):
        raise ValueError(f"invalid JSONL corpus: {path}")
    return rows

@torch.no_grad()
def score(model,rows,seq_len,device):
    model.eval(); total=0.0; count=0; batches=0
    for row in rows:
        data=list(row["text"].encode("utf-8"))
        for start in range(0,len(data)-1,seq_len):
            part=data[start:start+seq_len+1]
            if len(part)<2: continue
            x=torch.tensor([part[:-1]],dtype=torch.long,device=device)
            y=torch.tensor([part[1:]],dtype=torch.long,device=device)
            logits=model(x)
            loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),
                ignore_index=ByteTokenizer.PAD,reduction="sum")
            total+=float(loss); count+=int((y!=ByteTokenizer.PAD).sum()); batches+=1
    return {"cross_entropy_per_byte":total/max(1,count),"tokens":count,"batches":batches}

@torch.no_grad()
def latency(model,seq_len,device,repeats=200):
    model.eval(); x=torch.randint(0,256,(1,seq_len),device=device)
    for _ in range(5): model(x)
    values=[]
    for _ in range(repeats):
        start=time.perf_counter(); model(x); values.append((time.perf_counter()-start)*1000)
    values.sort()
    pct=lambda p: values[min(len(values)-1,round((len(values)-1)*p))]
    median=statistics.median(values)
    return {"warmup_runs":5,"measured_runs":repeats,"median_ms":median,
            "p95_ms":pct(.95),"p99_ms":pct(.99),
            "forward_tokens_per_second":seq_len/(median/1000)}

def load_arch(config_name,checkpoint_name,device):
    cfg=json.loads((ROOT/"configs"/config_name).read_text())
    model=ARCHModel(**cfg["model"])
    ckpt=torch.load(ROOT/"artifacts"/"checkpoints"/checkpoint_name,map_location="cpu",weights_only=False)
    model.load_state_dict(ckpt["model"],strict=True)
    model.to(device).eval()
    return model,cfg,ckpt

def load_transformer(checkpoint_name,device):
    cfg=json.loads((ROOT/"configs"/"transformer_baseline.json").read_text())
    model=TransformerBaseline(**cfg["model"])
    ckpt=torch.load(ROOT/"artifacts"/"checkpoints"/checkpoint_name,map_location="cpu",weights_only=False)
    model.load_state_dict(ckpt["model"],strict=True)
    model.to(device).eval()
    return model,cfg,ckpt

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-root",required=True)
    ap.add_argument("--arch-checkpoint",default="ARCH_ULTIME_baseline_sft_v1_replay.pt")
    ap.add_argument("--transformer-checkpoint",default="Transformer_baseline_sft_v1_replay.pt")
    ap.add_argument("--acce-checkpoint",default="ARCH_ULTIME_ACCE_C_EMB_120steps_seq96.pt")
    ap.add_argument("--seq-len",type=int,default=96)
    ap.add_argument("--latency-repeats",type=int,default=200)
    ap.add_argument("--out",default=str(ROOT/"reports"/"matched_evaluation.json"))
    args=ap.parse_args()
    torch.set_num_threads(1); device=torch.device("cpu")
    data=Path(args.data_root)
    validation=read_rows(data/"validation.jsonl")
    test=read_rows(data/"test.jsonl")
    models={}
    specs=[
      ("ARCH_ULTIME_baseline","arch_baseline.json",args.arch_checkpoint,"arch"),
      ("ARCH_ULTIME_ACCE_C_EMB","arch_acce.json",args.acce_checkpoint,"arch"),
      ("Transformer_baseline","",args.transformer_checkpoint,"transformer")
    ]
    for name,cfgfile,ckptfile,kind in specs:
        if kind=="transformer":
            model,cfg,st=load_transformer(ckptfile,device)
        else:
            model,cfg,st=load_arch(cfgfile,ckptfile,device)
        models[name]={
          "parameter_count":sum(p.numel() for p in model.parameters()),
          "validation":score(model,validation,args.seq_len,device),
          "test":score(model,test,args.seq_len,device),
          "forward_latency":latency(model,args.seq_len,device,args.latency_repeats),
          "checkpoint":ckptfile,
          "checkpoint_sha256":sha(ROOT/"artifacts"/"checkpoints"/ckptfile),
          "training_steps":st.get("step") if isinstance(st,dict) else None,
          "training_batch_size":st.get("batch_size") if isinstance(st,dict) else None,
          "training_sequence_length":st.get("seq_len") if isinstance(st,dict) else None,
        }
        if name=="ARCH_ULTIME_ACCE_C_EMB":
            train_report=ROOT/"artifacts"/"checkpoints"/"acce_training_report.json"
            if train_report.is_file():
                meta=json.loads(train_report.read_text(encoding="utf-8"))
                models[name]["training_steps"]=meta.get("steps")
                models[name]["training_batch_size"]=meta.get("batch_size")
                models[name]["training_sequence_length"]=meta.get("seq_len")
    b=models["ARCH_ULTIME_baseline"]["forward_latency"]["median_ms"]
    t=models["ARCH_ULTIME_ACCE_C_EMB"]["forward_latency"]["median_ms"]
    models["ARCH_ULTIME_ACCE_C_EMB"]["latency_change_vs_arch_baseline_percent"]=(t/b-1)*100
    result={
      "status":"RESEARCH_ONLY_MATCHED_EVALUATION",
      "protocol":{
        "device":"CPU","torch_threads":1,"sequence_length_bytes":args.seq_len,
        "batch_size":1,"latency_warmups":5,"latency_measured_runs":args.latency_repeats,
        "validation_rows":len(validation),"test_rows":len(test),
        "loss":"UTF-8 byte-level next-byte cross entropy, PAD excluded",
        "latency_scope":"forward only; excludes tokenization, generation loop, I/O and batching",
      },
      "data":{
        "validation_sha256":sha(data/"validation.jsonl"),
        "test_sha256":sha(data/"test.jsonl"),
        "external_ood":False,
      },
      "runtime":{"python":platform.python_version(),"pytorch":torch.__version__},
      "models":models,
      "limitations":[
        "One training seed and a small source-derived corpus; not an independent external benchmark.",
        "The ACCE-C implementation is a four-view adaptation to ARCH_ULTIME, not a byte-identical port of the five-view ARCH 1.0 ACCE implementation.",
        f"ACCE adaptation training metadata: steps={models['ARCH_ULTIME_ACCE_C_EMB'].get('training_steps')}, "
        f"batch_size={models['ARCH_ULTIME_ACCE_C_EMB'].get('training_batch_size')}, "
        f"sequence_length={models['ARCH_ULTIME_ACCE_C_EMB'].get('training_sequence_length')}.",
        "No human-rated generation-quality evaluation or external OOD evaluation was performed.",
        "Forward latency is not end-to-end generation latency.",
      ],
    }
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=="__main__": main()
