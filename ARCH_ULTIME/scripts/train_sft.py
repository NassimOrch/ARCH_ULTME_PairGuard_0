#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json,math,os,random,sys,time
from pathlib import Path
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from arch_ultime.model import ARCHModel
from arch_ultime.baseline import TransformerBaseline
from arch_ultime.tokenizer import ByteTokenizer


def rows(split): return [json.loads(x) for x in (ROOT/'data'/f'sft_{split}.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]

def make_segments(items,seq_len,target_width=48,add_bos=False):
 out=[]; target_width=max(1,min(int(target_width),seq_len-1)); prefix_width=seq_len-target_width
 for item in items:
  prompt=list((f"Question: {item['question']}\nRéponse: ").encode('utf-8'))
  if add_bos: prompt.insert(0,ByteTokenizer.BOS)
  answer=list(item['answer'].encode('utf-8'))
  for start in range(0,len(answer),target_width):
   target=answer[start:start+target_width]
   history=prompt+answer[:start]
   prefix=history[-prefix_width:]
   prefix_len=len(prefix)
   full=list(prefix+target)
   if len(full)<seq_len+1: full=full+[ByteTokenizer.PAD]*(seq_len+1-len(full))
   x=full[:seq_len];y=full[1:seq_len+1]
   # Ignore all prefix targets; optimize only answer bytes after the prefix.
   mask_start=max(0,len(prefix)-1)
   y=list(y)
   for j in range(min(mask_start,len(y))): y[j]=ByteTokenizer.PAD
   out.append((x,y))
 return out

def batch(segments,batch_size,rng,device):
 xs,ys=[],[]
 for _ in range(batch_size):
  x,y=segments[rng.randrange(len(segments))];xs.append(x);ys.append(y)
 return torch.tensor(xs,dtype=torch.long,device=device),torch.tensor(ys,dtype=torch.long,device=device)

@torch.no_grad()
def eval_loss(model,segments,device):
 model.eval();total=0.;count=0
 for i in range(0,len(segments),8):
  part=segments[i:i+8];x=torch.tensor([z[0] for z in part],dtype=torch.long,device=device);y=torch.tensor([z[1] for z in part],dtype=torch.long,device=device)
  logits=model(x);loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),ignore_index=ByteTokenizer.PAD,reduction='sum')
  total+=float(loss);count+=int((y!=ByteTokenizer.PAD).sum())
 model.train();return total/max(1,count)

def atomic_save(obj,path):
 tmp=path.with_suffix(path.suffix+'.tmp');torch.save(obj,tmp)
 with tmp.open('rb+') as f:os.fsync(f.fileno())
 os.replace(tmp,path)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',choices=['arch','baseline'],required=True);ap.add_argument('--target-step',type=int,required=True);ap.add_argument('--resume',action='store_true');ap.add_argument('--seed',type=int,default=20261222);ap.add_argument('--run-suffix',default='',help='suffix ajouté aux checkpoints/rapports SFT, ex. v2');ap.add_argument('--target-width',type=int,default=48);ap.add_argument('--add-bos',action='store_true');args=ap.parse_args()
 cfg=json.loads((ROOT/'configs'/f'{args.model}.json').read_text());steps=int(cfg.get('sft_steps',300));seq=cfg['model']['max_seq_len']
 torch.set_num_threads(1);random.seed(args.seed);torch.manual_seed(args.seed);device=torch.device('cpu')
 model=ARCHModel(**cfg['model']) if args.model=='arch' else TransformerBaseline(**cfg['model'])
 ckpt_dir=ROOT/'artifacts/checkpoints';ckpt_dir.mkdir(parents=True,exist_ok=True)
 base=ckpt_dir/f'best_{args.model}.pt';base_state=torch.load(base,map_location='cpu',weights_only=False)
 model.load_state_dict(base_state['model'],strict=True)
 train_seg=make_segments(rows('train'),seq,args.target_width,args.add_bos);val_seg=make_segments(rows('validation'),seq,args.target_width,args.add_bos)
 opt=torch.optim.AdamW(model.parameters(),lr=float(cfg.get('sft_learning_rate',0.00012)),weight_decay=0.005)
 prefix=f'{args.model}_sft'+(f'_{args.run_suffix}' if args.run_suffix else '');latest=ckpt_dir/f'latest_{prefix}.pt';best=ckpt_dir/f'best_{prefix}.pt'
 step=0;best_val=float('inf')
 if args.resume:
  st=torch.load(latest,map_location='cpu',weights_only=False);model.load_state_dict(st['model'],strict=True);opt.load_state_dict(st['optimizer']);step=st['step'];best_val=st['best_val'];random.setstate(st['python_rng']);torch.set_rng_state(st['torch_rng'])
 elif latest.exists(): raise FileExistsError(f'{latest} existe; utiliser --resume ou archiver explicitement')
 log=ROOT/'reports'/f'training_history_{prefix}.csv';mode='a' if args.resume and log.exists() else 'w'
 with log.open(mode,encoding='utf-8') as f:
  if mode=='w': f.write('step,train_loss,validation_answer_ce,seconds\n')
  model.train();started=time.time()
  for current in range(step+1,args.target_step+1):
   x,y=batch(train_seg,cfg.get('sft_batch_size',8),random,device);opt.zero_grad(set_to_none=True)
   logits=model(x);loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),ignore_index=ByteTokenizer.PAD)
   if not torch.isfinite(loss):raise FloatingPointError('SFT loss non finie')
   loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
   if not torch.isfinite(gn):raise FloatingPointError('SFT gradient non fini')
   opt.step()
   if current%25==0 or current==args.target_step:
    val=eval_loss(model,val_seg,device)
    if not math.isfinite(val):raise FloatingPointError('SFT validation non finie')
    f.write(f'{current},{float(loss.detach())},{val},{time.time()-started}\n');f.flush()
    st={'model':model.state_dict(),'optimizer':opt.state_dict(),'step':current,'best_val':min(best_val,val),
        'python_rng':random.getstate(),'torch_rng':torch.get_rng_state(),'seed':args.seed,'config':cfg,
        'base_checkpoint_sha256':hashlib.sha256(base.read_bytes()).hexdigest(),'model_kind':args.model}
    atomic_save(st,latest);phase=min(3,(current-1)//max(1,steps//3)+1);atomic_save(st,ckpt_dir/f'sft_phase_{phase}_{prefix}.pt')
    if val<best_val:best_val=val;st['best_val']=val;atomic_save(st,best)
    print(f'{args.model} SFT step={current}/{args.target_step} train={float(loss.detach()):.4f} val_answer_ce={val:.4f}',flush=True)
 summary={'model':args.model,'completed_steps':args.target_step,'target_steps':steps,'complete':args.target_step>=steps,
          'best_validation_answer_ce':best_val,'best_validation_answer_perplexity':math.exp(min(best_val,20)),
          'train_qa_items':len(rows('train')),'validation_qa_items':len(rows('validation')),'segmentation':{'target_width_bytes':args.target_width,'add_bos':args.add_bos,'context_length_bytes':seq,'train_segments':len(train_seg),'validation_segments':len(val_seg)},'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
          'base_checkpoint_sha256':hashlib.sha256(base.read_bytes()).hexdigest()}
 (ROOT/'reports'/f'training_summary_{prefix}.json').write_text(json.dumps(summary,indent=2)+'\n')
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
