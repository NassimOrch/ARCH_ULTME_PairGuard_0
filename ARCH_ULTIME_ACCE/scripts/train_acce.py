#!/usr/bin/env python3
"""Train the four-view ACCE-C adaptation on an externally supplied corpus.

The source-data text is intentionally not bundled with this release.
"""
from __future__ import annotations
import argparse,csv,json,math,os,random,sys,time,hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from arch_ultime.model import ARCHModel
from arch_ultime.tokenizer import ByteTokenizer

def load_rows(path):
    rows=[json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    if not rows or any(not isinstance(r.get("text"),str) for r in rows): raise ValueError("invalid JSONL text corpus")
    return rows

def batch(rows,batch_size,seq_len,rng,device):
    xs=[];ys=[]
    for _ in range(batch_size):
        data=list(rows[rng.randrange(len(rows))]["text"].encode("utf-8"))
        need=seq_len+1
        if len(data)>=need:
            start=rng.randrange(0,len(data)-need+1); part=data[start:start+need]
        else: part=data+[ByteTokenizer.PAD]*(need-len(data))
        xs.append(part[:-1]);ys.append(part[1:])
    return torch.tensor(xs,dtype=torch.long,device=device),torch.tensor(ys,dtype=torch.long,device=device)

@torch.no_grad()
def evaluate(model,rows,seq_len,device,max_rows=64):
    model.eval(); total=0.0; count=0
    selected=rows[:max_rows]
    for row in selected:
        data=list(row["text"].encode("utf-8"))
        for start in range(0,max(1,min(len(data)-1,seq_len*4)),seq_len):
            part=data[start:start+seq_len+1]
            if len(part)<2: continue
            x=torch.tensor([part[:-1]],dtype=torch.long,device=device)
            y=torch.tensor([part[1:]],dtype=torch.long,device=device)
            logits=model(x)
            loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),
                                 ignore_index=ByteTokenizer.PAD,reduction="sum")
            total+=float(loss);count+=int((y!=ByteTokenizer.PAD).sum())
    model.train()
    return total/max(1,count)

def sha256_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-root",required=True,help="Directory containing train.jsonl and validation.jsonl")
    ap.add_argument("--init-checkpoint",required=True,help="ARCH_ULTIME SFT checkpoint (.pt)")
    ap.add_argument("--steps",type=int,default=300)
    ap.add_argument("--batch-size",type=int,default=4)
    ap.add_argument("--seq-len",type=int,default=96)
    ap.add_argument("--lr",type=float,default=3e-4)
    ap.add_argument("--seed",type=int,default=20261224)
    ap.add_argument("--out",default=str(ROOT/"artifacts/checkpoints/acce_c_emb.pt"))
    args=ap.parse_args()
    if args.steps<1 or args.batch_size<1 or args.seq_len<2: raise ValueError("invalid training budget")
    torch.set_num_threads(1);random.seed(args.seed);torch.manual_seed(args.seed)
    data_root=Path(args.data_root)
    train_rows=load_rows(data_root/"train.jsonl");val_rows=load_rows(data_root/"validation.jsonl")
    cfg=json.loads((ROOT/"configs/arch_acce.json").read_text())
    model=ARCHModel(**cfg["model"])
    init=torch.load(args.init_checkpoint,map_location="cpu",weights_only=False)
    sd=init["model"] if isinstance(init,dict) and "model" in init else init
    target=model.state_dict(); transferred={}
    # Transfer every shape-compatible tensor, including common Q/K/V, cord encoder,
    # distance strength and CRC parameters. Correction branches remain newly initialized.
    for key,value in sd.items():
        if key in target and target[key].shape==value.shape:
            transferred[key]=value
    missing,unexpected=model.load_state_dict(transferred,strict=False)
    non_attn_missing=[k for k in missing if ".attn." not in k]
    if non_attn_missing or unexpected: raise RuntimeError(f"unsafe transfer: non-attention missing={non_attn_missing}, unexpected={unexpected}")
    for name,param in model.named_parameters():
        param.requires_grad=(".attn." in name)
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    device=torch.device("cuda" if torch.cuda.is_available() and cfg.get("use_cuda",False) else "cpu")
    model.to(device)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr,weight_decay=.01)
    out=Path(args.out).resolve();out.parent.mkdir(parents=True,exist_ok=True)
    history=[]
    rng=random.Random(args.seed)
    t0=time.time()
    for step in range(1,args.steps+1):
        x,y=batch(train_rows,args.batch_size,args.seq_len,rng,device)
        opt.zero_grad(set_to_none=True)
        logits=model(x)
        loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),ignore_index=ByteTokenizer.PAD)
        if not torch.isfinite(loss): raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0)
        if not torch.isfinite(grad): raise FloatingPointError(f"non-finite gradient at step {step}")
        opt.step()
        if step%30==0 or step==args.steps:
            val=evaluate(model,val_rows,args.seq_len,device)
            metrics={"step":step,"train_ce":float(loss.detach()),"validation_ce_per_byte":val,
                     "validation_ppl_per_byte":math.exp(min(val,20)),"elapsed_seconds":time.time()-t0}
            history.append(metrics)
            state={"model":model.state_dict(),"attention_mode":"acce_c","base_view":"emb",
                   "step":step,"seed":args.seed,"config":cfg,"trainable_parameters":trainable,
                   "transferred_keys":len(transferred),"missing_new_attention_keys":missing,
                   "init_checkpoint_sha256":sha256_file(Path(args.init_checkpoint)),
                   "metrics":history,"optimizer":opt.state_dict()}
            tmp=out.with_suffix(out.suffix+".tmp");torch.save(state,tmp)
            with tmp.open("rb+") as f:os.fsync(f.fileno())
            os.replace(tmp,out)
            print(json.dumps(metrics),flush=True)
    report={"status":"TRAINED_EXPERIMENTAL_ADAPTATION","steps":args.steps,"batch_size":args.batch_size,
            "seq_len":args.seq_len,"trainable_parameters":trainable,"transferred_tensors":len(transferred),
            "data_rows":{"train":len(train_rows),"validation":len(val_rows)},
            "data_sha256":{"train":sha256_file(data_root/"train.jsonl"),"validation":sha256_file(data_root/"validation.jsonl")},
            "checkpoint":str(out),"checkpoint_sha256":sha256_file(out),"history":history,
            "caveat":"Four-view adaptation of ACCE-C; no META view. Not the original five-view ACCE implementation. No independent OOD/quality validation."}
    (out.parent/"acce_training_report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
