#!/usr/bin/env python3
"""Build source-grounded question/answer adaptation data from the ARCH_ULTIME FR proposal."""
from __future__ import annotations
import hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SPEC=ROOT.parent/'sources/extracted/ARCH_modele_ultime_FR.md'
QUESTIONS={
'P01':('Explique la représentation unifiée typée CHAR, ST, EMB et HME dans ARCH_ULTIME.',2),
'P02':("Définis l'état d'une Super-Corde et le rôle de chacune de ses variables.",3),
'P03':('Quelle différence faut-il faire entre une dissimilarité CordeDLia et une métrique mathématique ?',3),
'P04':('Décris Attention-Revers, le top-k causal et les conditions du repli vers l’attention exacte.',4),
'P05':('Comment le champ CRC doit-il traiter le cas où la somme des poids est nulle ?',5),
'P06':('Explique le cache ADN_emb et MPS-ADN, son erreur de reconstruction et ses métadonnées.',6),
'P07':('Donne la formule LoRA et précise le rôle du rang r et du facteur alpha.',7),
'P08':('Distingue les responsabilités de ARCH_N, ARCH_S et HLCTC.',8),
'P09':('Quels contrôles de sécurité et d’intégrité NUCLEUS-6 doit-il appliquer ?',8),
'P10':('Énumère les étapes du pipeline d’inférence de référence ARCH_ULTIME.',9),
'P11':('Pourquoi faut-il comparer ARCH à un Transformer avec un budget et un nombre de paramètres proches ?',10),
'P12':('Quelles affirmations sur ARCH demeurent des hypothèses tant qu’elles ne sont pas validées expérimentalement ?',11),
}

def main():
 text=SPEC.read_text(encoding='utf-8'); matches=list(re.finditer(r'(?m)^##\s+(\d+)\.\s+(.+?)\s*$',text))
 sections={}
 for i,m in enumerate(matches):
  n=int(m.group(1));end=matches[i+1].start() if i+1<len(matches) else len(text)
  sections[n]=(m.group(2).strip(),text[m.end():end].strip())
 digest=hashlib.sha256(SPEC.read_bytes()).hexdigest(); rows=[]
 for pid,(question,n) in QUESTIONS.items():
  if n not in sections: raise RuntimeError(f'section source absente: {n}')
  title,answer=sections[n]
  if len(answer)<80: raise RuntimeError(f'réponse source trop courte: section {n}')
  split='train' if int(pid[1:])<=8 else ('validation' if int(pid[1:])<=10 else 'test')
  rows.append({'id':pid,'question':question,'answer':answer,'source_file':'sources/extracted/ARCH_modele_ultime_FR.md',
               'source_sha256':digest,'source_section_number':n,'source_section_title':title,'split':split,
               'answer_sha256':hashlib.sha256(answer.encode('utf-8')).hexdigest()})
 for name in ('train','validation','test'):
  part=[r for r in rows if r['split']==name]
  (ROOT/'data'/f'sft_{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in part),encoding='utf-8')
 manifest={'version':'arch-ultime-sft-fr-v1','source':str(SPEC.relative_to(ROOT.parent)),
           'source_sha256':digest,'split_policy':'P01-P08 train; P09-P10 validation; P11-P12 test',
           'rows':{s:sum(r['split']==s for r in rows) for s in ('train','validation','test')},
           'answers_are_verbatim_section_bodies':True,
           'warning':'Only 12 source-derived QA items; held-out QA tests are internal and small.'}
 (ROOT/'data'/'sft_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 print(json.dumps(manifest,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
