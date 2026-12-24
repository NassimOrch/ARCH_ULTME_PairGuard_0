#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, hashlib, json, sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from arch_ultime.model import ARCHModel
from arch_ultime.baseline import TransformerBaseline
from arch_ultime.tokenizer import ByteTokenizer
from arch_ultime.orchestration import ARCHN
from arch_ultime.governance import NUCLEUS6

PROMPTS=[
 {"id":"P01","prompt":"Explique la représentation unifiée typée CHAR, ST, EMB et HME dans ARCH_ULTIME."},
 {"id":"P02","prompt":"Définis l'état d'une Super-Corde et le rôle de chacune de ses variables."},
 {"id":"P03","prompt":"Quelle différence faut-il faire entre une dissimilarité CordeDLia et une métrique mathématique ?"},
 {"id":"P04","prompt":"Décris Attention-Revers, le top-k causal et les conditions du repli vers l'attention exacte."},
 {"id":"P05","prompt":"Comment le champ CRC doit-il traiter le cas où la somme des poids est nulle ?"},
 {"id":"P06","prompt":"Explique le cache ADN_emb et MPS-ADN, son erreur de reconstruction et ses métadonnées."},
 {"id":"P07","prompt":"Donne la formule LoRA et précise le rôle du rang r et du facteur alpha."},
 {"id":"P08","prompt":"Distingue les responsabilités de ARCH_N, ARCH_S et HLCTC."},
 {"id":"P09","prompt":"Quels contrôles de sécurité et d'intégrité NUCLEUS-6 doit-il appliquer ?"},
 {"id":"P10","prompt":"Énumère les étapes du pipeline d'inférence de référence ARCH_ULTIME."},
 {"id":"P11","prompt":"Pourquoi faut-il comparer ARCH à un Transformer avec un budget et un nombre de paramètres proches ?"},
 {"id":"P12","prompt":"Quelles affirmations sur ARCH demeurent des hypothèses tant qu'elles ne sont pas validées expérimentalement ?"},
]

def load(kind, device, sft=False, args_sft_suffix=""):
 cfg=json.loads((ROOT/'configs'/f'{kind}.json').read_text())
 model=ARCHModel(**cfg['model']) if kind=='arch' else TransformerBaseline(**cfg['model'])
 suffix=(f'_sft_{args_sft_suffix}' if args_sft_suffix else ('_sft' if sft else ''))
 checkpoint=ROOT/'artifacts/checkpoints'/f'best_{kind}{suffix}.pt'
 st=torch.load(checkpoint,map_location=device,weights_only=False)
 model.load_state_dict(st['model'],strict=True); model.to(device).eval(); return model,cfg,checkpoint

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--tag',default='final_1700'); ap.add_argument('--max-new-tokens',type=int,default=120); ap.add_argument('--sft',action='store_true',help='utiliser les checkpoints supervisés v1'); ap.add_argument('--sft-suffix',default='',help='suffixe SFT, ex. v2'); args=ap.parse_args()
 torch.set_num_threads(1); device='cpu'; tok=ByteTokenizer(); out=ROOT/'reports/prompts'; out.mkdir(parents=True,exist_ok=True)
 (out/'prompts.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in PROMPTS),encoding='utf-8')
 results={}
 for kind in ('arch','baseline'):
  model,cfg,checkpoint=load(kind,device,args.sft,args.sft_suffix); rows=[]
  if kind=='arch':
   policy=json.loads((ROOT/'configs/security_policy.json').read_text(encoding='utf-8'))['principals']
   audit=NUCLEUS6(out/f'nucleus6_inference_audit_{args.tag}.jsonl',policy=policy)
   runner=ARCHN(model,tok,nucleus=audit,principal='evaluation')
  for i,p in enumerate(PROMPTS):
   if kind=='arch':
    result=runner.respond(p['prompt'],max_new_tokens=args.max_new_tokens,temperature=0.8,top_p=0.9,
                          request_id=f'{kind}-{args.tag}-{p["id"]}',seed=20261222+i,device=device)
    response=result['response']; audit_hash=result['audit_hash']
   else:
    ids=tok.encode(p['prompt'],add_bos=True)
    new=model.generate(ids,max_new_tokens=args.max_new_tokens,temperature=0.8,top_p=0.9,seed=20261222+i,device=device)
    response=tok.decode(new); audit_hash=None
   rows.append({'id':p['id'],'prompt':p['prompt'],'response':response,'model':kind,
                'temperature':0.8,'top_p':0.9,'max_new_tokens':args.max_new_tokens,'seed':20261222+i,
                'checkpoint':str(checkpoint.name),'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                'audit_hash':audit_hash})
  path=out/f'responses_{kind}_{args.tag}.jsonl'
  path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
  with (out/f'responses_{kind}_{args.tag}.csv').open('w',newline='',encoding='utf-8-sig') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)
  results[kind]={'count':len(rows),'jsonl':str(path)}
 summary={'run_tag':args.tag,'prompt_count':len(PROMPTS),'models':results,'purpose':'manual inspection; character-level small model generations are not curated or post-edited','supervised_finetuning':bool(args.sft or args.sft_suffix),'sft_suffix':args.sft_suffix or ('v1' if args.sft else None)}
 (out/f'generation_summary_{args.tag}.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
