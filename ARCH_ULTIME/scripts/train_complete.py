#!/usr/bin/env python3
"""Warm-start and fine-tune the completed ARCH_ULTIME graph.

The supplied ARCH weights are loaded by matching parameter names. Newly implemented
mechanisms are initialized explicitly and trained jointly. This does not claim
external generalization; all corpus inputs are local, source-derived JSONL splits.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, os, random, time
from pathlib import Path
import torch
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))
from arch_ultime.model import ARCHModel
from arch_ultime.tokenizer import ByteTokenizer


def read_rows(path):
    rows=[json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or any(not isinstance(row.get("text"),str) for row in rows):
        raise ValueError(f"Invalid JSONL corpus: {path}")
    return rows


def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()


def make_batch(rows, batch_size, seq_len, rng, device):
    xs=[]; ys=[]
    need=seq_len+1
    for _ in range(batch_size):
        raw=list(rows[rng.randrange(len(rows))]["text"].encode("utf-8"))
        if len(raw)>=need:
            start=rng.randrange(len(raw)-need+1)
            part=raw[start:start+need]
        else:
            part=raw+[ByteTokenizer.PAD]*(need-len(raw))
        xs.append(part[:-1]); ys.append(part[1:])
    return (torch.tensor(xs,dtype=torch.long,device=device),
            torch.tensor(ys,dtype=torch.long,device=device))


@torch.no_grad()
def evaluate(model, rows, seq_len, device, row_limit=None):
    model.eval()
    subset=rows[:row_limit] if row_limit else rows
    total=0.0; count=0; batches=0
    for row in subset:
        raw=list(row["text"].encode("utf-8"))
        for start in range(0,max(0,len(raw)-1),seq_len):
            part=raw[start:start+seq_len+1]
            if len(part)<2: continue
            x=torch.tensor([part[:-1]],dtype=torch.long,device=device)
            y=torch.tensor([part[1:]],dtype=torch.long,device=device)
            logits=model(x)
            loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),
                ignore_index=ByteTokenizer.PAD,reduction="sum")
            total+=float(loss); count+=int((y!=ByteTokenizer.PAD).sum()); batches+=1
    model.train()
    if not count: raise ValueError("Validation split has no scored bytes")
    return {"cross_entropy_per_byte":total/count,"tokens":count,"batches":batches,
            "rows":len(subset)}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-root",default=str(ROOT/"data"/"derived_corpus"))
    ap.add_argument("--config",default=str(ROOT/"configs"/"arch.json"))
    ap.add_argument("--warm-start",default=str(ROOT/"artifacts"/"checkpoints"/"best_arch_sft_v1_replay.pt"))
    ap.add_argument("--resume-from",default=None,help="Resume optimizer and model state from a completed checkpoint")
    ap.add_argument("--origin-warm-start",default=None,help="Original pre-completion checkpoint whose weights seeded the architecture; used to preserve exact provenance across resumes")
    ap.add_argument("--steps",type=int,default=600)
    ap.add_argument("--batch-size",type=int,default=4)
    ap.add_argument("--seq-len",type=int,default=96)
    ap.add_argument("--new-lr",type=float,default=2.5e-4)
    ap.add_argument("--old-lr",type=float,default=2.5e-5)
    ap.add_argument("--seed",type=int,default=20261224)
    ap.add_argument("--eval-every",type=int,default=100)
    ap.add_argument("--out",default=str(ROOT/"artifacts"/"checkpoints"/"ARCH_ULTIME_complete_v1.pt"))
    args=ap.parse_args()
    if args.steps<1 or args.batch_size<1 or args.seq_len<2: raise ValueError("Invalid training settings")
    data=Path(args.data_root)
    train_rows=read_rows(data/"train.jsonl")
    val_rows=read_rows(data/"validation.jsonl")
    cfg=json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.seq_len>int(cfg["model"]["max_seq_len"]): raise ValueError("seq-len exceeds max_seq_len")
    torch.set_num_threads(1)
    random.seed(args.seed); torch.manual_seed(args.seed)
    device=torch.device("cuda" if torch.cuda.is_available() and cfg.get("use_cuda",False) else "cpu")
    model=ARCHModel(**cfg["model"]).to(device)
    resumed=None
    if args.resume_from:
        resumed=torch.load(args.resume_from,map_location="cpu",weights_only=False)
        model.load_state_dict(resumed["model"],strict=True)
        new_set=set(resumed.get("new_parameter_names",[]))
        origin_path=Path(args.origin_warm_start).resolve() if args.origin_warm_start else Path(resumed.get("warm_start",args.warm_start)).resolve()
        origin_sha=digest(origin_path)
        expected_origin_sha=(resumed.get("warm_start_sha256") if args.origin_warm_start is None else None)
        if expected_origin_sha and origin_sha != expected_origin_sha:
            raise ValueError("Recorded warm-start path does not match its SHA-256; pass --origin-warm-start to identify the verified original checkpoint.")
        prior_origin_sha_mismatch = bool(
            args.origin_warm_start is not None
            and resumed.get("warm_start_sha256")
            and origin_sha != resumed["warm_start_sha256"]
        )
    else:
        origin_path=Path(args.warm_start).resolve()
        origin_sha=digest(origin_path)
        old=torch.load(args.warm_start,map_location="cpu",weights_only=False)
        missing,unexpected=model.load_state_dict(old["model"],strict=False)
        if unexpected: raise RuntimeError(f"Unexpected warm-start keys: {unexpected[:10]}")
        new_set=set(missing)
        prior_origin_sha_mismatch=False
    new_params=[]; old_params=[]
    for name,param in model.named_parameters():
        (new_params if name in new_set else old_params).append(param)
    optimizer=torch.optim.AdamW([
        {"params":old_params,"lr":args.old_lr},
        {"params":new_params,"lr":args.new_lr},
    ],weight_decay=float(cfg.get("weight_decay",0.01)))
    if resumed is not None and "optimizer" in resumed:
        optimizer.load_state_dict(resumed["optimizer"])
    start_step=int(resumed.get("step",0)) if resumed is not None else 0
    rng=random.Random(args.seed + start_step)
    initial_val=evaluate(model,val_rows,args.seq_len,device,row_limit=16)
    best=float(resumed.get("best_validation_subset_ce",initial_val["cross_entropy_per_byte"])) if resumed is not None else initial_val["cross_entropy_per_byte"]
    best_model_state=copy.deepcopy(resumed.get("best_model_state",model.state_dict())) if resumed is not None else copy.deepcopy(model.state_dict())
    best_step=int(resumed.get("best_step",start_step)) if resumed is not None else start_step
    history=list(resumed.get("history",[])) if resumed is not None else []
    started=time.time()
    for offset in range(1,args.steps+1):
        step=start_step+offset
        model.train()
        x,y=make_batch(train_rows,args.batch_size,args.seq_len,rng,device)
        optimizer.zero_grad(set_to_none=True)
        logits=model(x)
        loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),
                             ignore_index=ByteTokenizer.PAD)
        if not torch.isfinite(loss): raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),float(cfg.get("grad_clip",1.0)))
        if not torch.isfinite(grad): raise FloatingPointError(f"non-finite grad at step {step}")
        optimizer.step()
        if step % args.eval_every == 0 or step == start_step + args.steps:
            val=evaluate(model,val_rows,args.seq_len,device,row_limit=16)
            history.append({"step":step,"train_ce":float(loss.detach().cpu()),"validation_subset_ce":val["cross_entropy_per_byte"]})
            if val["cross_entropy_per_byte"] < best:
                best=val["cross_entropy_per_byte"]
                best_step=step
                best_model_state=copy.deepcopy(model.state_dict())
            state={
                "model":model.state_dict(),
                "best_model_state":best_model_state,
                "optimizer":optimizer.state_dict(),
                "step":step,"best_step":best_step,"config":cfg,"seed":args.seed,
                "warm_start":str(origin_path),
                "warm_start_sha256":origin_sha,
                "resume_parent_checkpoint":str(Path(args.resume_from).resolve()) if args.resume_from else None,
                "resume_parent_sha256":digest(Path(args.resume_from)) if args.resume_from else None,
                "prior_origin_sha_mismatch_overridden":prior_origin_sha_mismatch,
                "train_sha256":digest(data/"train.jsonl"),
                "validation_sha256":digest(data/"validation.jsonl"),
                "new_parameter_names":sorted(new_set),
                "history":history,"best_validation_subset_ce":best,
                "implementation_version":"ARCH_ULTIME_1.0.0-complete-research",
            }
            out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
            tmp=out.with_suffix(out.suffix+".tmp")
            torch.save(state,tmp)
            with tmp.open("rb+") as f: os.fsync(f.fileno())
            os.replace(tmp,out)
            print(json.dumps({"step":step,"train_ce":float(loss.detach().cpu()),
                "validation_subset_ce":val["cross_entropy_per_byte"],
                "best_validation_subset_ce":best,"elapsed_s":time.time()-started},ensure_ascii=False),flush=True)
    report={
        "status":"COMPLETED_WARM_START_FINETUNE",
        "steps":args.steps,"completed_total_steps":start_step+args.steps,"batch_size":args.batch_size,"sequence_length":args.seq_len,
        "device":str(device),"seed":args.seed,
        "train_rows":len(train_rows),"validation_rows":len(val_rows),
        "warm_start":str(origin_path),
        "warm_start_sha256":origin_sha,
        "resume_parent_checkpoint":str(Path(args.resume_from).resolve()) if args.resume_from else None,
        "resume_parent_sha256":digest(Path(args.resume_from)) if args.resume_from else None,
        "prior_origin_sha_mismatch_overridden":prior_origin_sha_mismatch,
        "new_parameter_count":sum(p.numel() for n,p in model.named_parameters() if n in new_set),
        "old_parameter_count":sum(p.numel() for n,p in model.named_parameters() if n not in new_set),
        "initial_validation_subset":initial_val,"best_validation_subset_ce":best,"best_step":best_step,
        "checkpoint":str(Path(args.out).resolve()),"history":history,
        "limitations":["Single seed and source-derived internal corpus; not an external benchmark.",
                       "This is warm-start fine-tuning after architecture completion, not from-scratch pretraining."]
    }
    report_path=ROOT/"reports"/"complete_training_report.json"
    report_path.parent.mkdir(parents=True,exist_ok=True)
    report_path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
