#!/usr/bin/env python3
"""Retrieve exact source passages; this is not neural generation."""
from __future__ import annotations
import argparse, hashlib, json, sys, uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from arch_ultime.retrieval import GroundedRetriever
from arch_ultime.governance import NUCLEUS6

def main():
    ap=argparse.ArgumentParser(description='Interrogation documentaire ARCH_ULTIME (extraits exacts, non générés)')
    ap.add_argument('--prompt',required=True)
    ap.add_argument('--top-k',type=int,default=3)
    ap.add_argument('--json',action='store_true')
    ap.add_argument('--principal',default='local')
    ap.add_argument('--request-id',default=None)
    ap.add_argument('--audit-log',default=str(ROOT/'reports/prompts/grounded_chat_audit.jsonl'))
    args=ap.parse_args()
    if args.top_k<1 or args.top_k>10: ap.error('top-k doit être dans [1,10]')
    retriever=GroundedRetriever.from_jsonl_dir(ROOT/'data')
    results=retriever.search(args.prompt,args.top_k)
    policy=json.loads((ROOT/'configs/security_policy.json').read_text(encoding='utf-8'))['principals']
    audit=NUCLEUS6(args.audit_log,policy=policy)
    request_id=args.request_id or str(uuid.uuid4())
    audit.authorize(request_id,args.principal)
    audit_hash=audit.record('grounded_retrieval',request_id,{'principal':args.principal,'query_sha256':hashlib.sha256(args.prompt.encode('utf-8')).hexdigest(),'result_hashes':[r.get('text_sha256') for r in results],'top_k':args.top_k})
    payload={'query':args.prompt,'mode':'source-grounded-retrieval','is_neural_generation':False,
             'results':results,'request_id':request_id,'audit_hash':audit_hash,'warning':'Les passages sont des extraits verbatim des documents sources; le score BM25 n\'est pas une probabilité.'}
    if args.json:
        print(json.dumps(payload,ensure_ascii=False,indent=2))
    elif not results:
        print('Aucun extrait correspondant trouvé dans le corpus indexé.')
    else:
        print('MODE : RECHERCHE DOCUMENTAIRE — extraits exacts, pas de génération neuronale.\n')
        for i,r in enumerate(results,1):
            print(f'[{i}] score={r["score"]:.4f} | {r.get("source_id")} | {r.get("section")}')
            print(f'Fichier : {r.get("source_path")} | segment SHA-256 : {r.get("text_sha256")}')
            print(r['text'])
            print()
if __name__=='__main__': main()
