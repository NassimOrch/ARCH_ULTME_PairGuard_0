#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
import torch,torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from arch_ultime.model import ARCHModel
from arch_ultime.baseline import TransformerBaseline
from arch_ultime.tokenizer import ByteTokenizer
from train_sft import rows,make_segments

def score(model,segments):
 model.eval();total=0.;count=0
 with torch.no_grad():
  for i in range(0,len(segments),8):
   part=segments[i:i+8];x=torch.tensor([z[0] for z in part],dtype=torch.long);y=torch.tensor([z[1] for z in part],dtype=torch.long)
   logits=model(x);loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),ignore_index=ByteTokenizer.PAD,reduction='sum')
   total+=float(loss);count+=int((y!=ByteTokenizer.PAD).sum())
 ce=total/max(1,count);return {'answer_cross_entropy':ce,'answer_perplexity':math.exp(min(ce,30)),'answer_bytes':count}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--suffix',default='',help='suffix de checkpoint SFT, ex. v2');args=ap.parse_args()
 torch.set_num_threads(1);cfgs={k:json.loads((ROOT/'configs'/f'{k}.json').read_text()) for k in ('arch','baseline')}
 result={'train_qa_ids':[r['id'] for r in rows('train')],'validation_qa_ids':[r['id'] for r in rows('validation')],
         'test_qa_ids':[r['id'] for r in rows('test')],'models':{},
         'warning':'Small, source-derived QA set; results indicate memorization/adaptation on a tiny internal task, not broad assistant ability.'}
 for kind in ('arch','baseline'):
  C=ARCHModel if kind=='arch' else TransformerBaseline;cfg=cfgs[kind];seq=cfg['model']['max_seq_len']
  val=make_segments(rows('validation'),seq,8 if args.suffix else 48,bool(args.suffix));test=make_segments(rows('test'),seq,8 if args.suffix else 48,bool(args.suffix))
  model=C(**cfg['model']);base=torch.load(ROOT/'artifacts/checkpoints'/f'best_{kind}.pt',map_location='cpu',weights_only=False);model.load_state_dict(base['model'],strict=True)
  before={'validation':score(model,val),'test':score(model,test)}
  ckpt_suffix=f'_sft_{args.suffix}' if args.suffix else '_sft'
  sft=torch.load(ROOT/'artifacts/checkpoints'/f'best_{kind}{ckpt_suffix}.pt',map_location='cpu',weights_only=False);model.load_state_dict(sft['model'],strict=True)
  after={'validation':score(model,val),'test':score(model,test)}
  result['models'][kind]={'before_sft':before,'after_sft':after,'sft_best_validation_ce':sft['best_val']}
 out_name='sft_comparison'+(f'_{args.suffix}' if args.suffix else '')+'.json'
 (ROOT/'reports'/out_name).write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
 print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
