#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys, uuid
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from arch_ultime.model import ARCHModel
from arch_ultime.orchestration import ARCHN
from arch_ultime.governance import NUCLEUS6
from arch_ultime.tokenizer import ByteTokenizer

def main():
 ap=argparse.ArgumentParser(description='Interroger le modèle ARCH_ULTIME reconstruit')
 ap.add_argument('--prompt',required=True);ap.add_argument('--max-new-tokens',type=int,default=160)
 ap.add_argument('--temperature',type=float,default=.8);ap.add_argument('--top-p',type=float,default=.9)
 ap.add_argument('--seed',type=int,default=20261222);ap.add_argument('--request-id',default=None)
 ap.add_argument('--principal',default='local');ap.add_argument('--audit-log',default=str(ROOT/'reports/prompts/chat_audit.jsonl'));ap.add_argument('--base-only',action='store_true',help='interroger les poids avant ajustement supervisé');ap.add_argument('--sft-suffix',default='',help='suffixe SFT, ex. v2')
 args=ap.parse_args()
 if args.max_new_tokens<1 or args.max_new_tokens>4096: ap.error('max-new-tokens doit être dans [1,4096]')
 torch.set_num_threads(1); cfg=json.loads((ROOT/'configs/arch.json').read_text())
 model=ARCHModel(**cfg['model'])
 checkpoint=ROOT/'artifacts/checkpoints'/('best_arch.pt' if args.base_only else (f'best_arch_sft_{args.sft_suffix}.pt' if args.sft_suffix else 'best_arch_sft.pt'))
 ckpt=torch.load(checkpoint,map_location='cpu',weights_only=False)
 model.load_state_dict(ckpt['model'],strict=True);model.eval()
 policy=json.loads((ROOT/'configs/security_policy.json').read_text(encoding='utf-8'))['principals']
 audit=NUCLEUS6(args.audit_log,policy=policy)
 runner=ARCHN(model,ByteTokenizer(),nucleus=audit,principal=args.principal)
 result=runner.respond(args.prompt,max_new_tokens=args.max_new_tokens,temperature=args.temperature,
                       top_p=args.top_p,request_id=args.request_id or str(uuid.uuid4()),seed=args.seed)
 print(result['response'])
 print('\n[ARCH_ULTIME checkpoint='+checkpoint.name+' route='+str(result['route'])+' cache_hit='+str(result['cache_hit'])+' audit_hash='+result['audit_hash']+']')
if __name__=='__main__':main()
