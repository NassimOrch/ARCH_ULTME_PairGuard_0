#!/usr/bin/env python3
from __future__ import annotations
import hashlib, json, math, platform, statistics, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from arch_ultime.model import ARCHModel
from arch_ultime.baseline import TransformerBaseline
from arch_ultime.tokenizer import ByteTokenizer


def read_rows(name):
    return [json.loads(x) for x in (ROOT/'data'/f'{name}.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]

@torch.no_grad()
def score(model, rows, seq_len, device):
    model.eval(); total=0.0; count=0; batches=0
    for row in rows:
        data=list(row['text'].encode('utf-8'))
        for start in range(0, len(data)-1, seq_len):
            part=data[start:start+seq_len+1]
            if len(part)<2: continue
            x=torch.tensor([part[:-1]],dtype=torch.long,device=device)
            y=torch.tensor([part[1:]],dtype=torch.long,device=device)
            logits=model(x)
            loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),reduction='sum')
            total+=float(loss); count+=y.numel(); batches+=1
    ce=total/max(1,count)
    return {'cross_entropy':ce,'perplexity':math.exp(min(ce,30)),'tokens':count,'batches':batches}

@torch.no_grad()
def latency(model, seq_len, device, repeats=40):
    model.eval(); x=torch.randint(0,256,(1,seq_len),device=device)
    for _ in range(5): model(x)
    vals=[]
    for _ in range(repeats):
        t=time.perf_counter(); model(x); vals.append((time.perf_counter()-t)*1000)
    vals.sort()
    def pct(p): return vals[min(len(vals)-1,round((len(vals)-1)*p))]
    return {'repeats':repeats,'median_ms':statistics.median(vals),'p95_ms':pct(.95),'p99_ms':pct(.99),'tokens_per_second':seq_len/(statistics.median(vals)/1000)}

def load(kind, device):
    cfg=json.loads((ROOT/'configs'/f'{kind}.json').read_text())
    model=ARCHModel(**cfg['model']) if kind=='arch' else TransformerBaseline(**cfg['model'])
    ckpt=ROOT/'artifacts/checkpoints'/f'best_{kind}.pt'
    st=torch.load(ckpt,map_location=device,weights_only=False)
    model.load_state_dict(st['model'],strict=True); model.to(device).eval()
    return model,cfg,st

def main():
    device=torch.device('cpu'); torch.set_num_threads(1)
    val=read_rows('validation'); test=read_rows('test')
    manifest_path=ROOT/'data'/'corpus_manifest.json'
    corpus_manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    configs={kind:json.loads((ROOT/'configs'/f'{kind}.json').read_text(encoding='utf-8')) for kind in ('arch','baseline')}
    result={
        'protocol':'same byte-tokenizer, same corpus splits, same 1700 optimizer updates, same corpus and context; batch size 8 for steps 1-650, 4 for 651-1700 in both models; best checkpoint selected on validation only',
        'test_is_internal':True,
        'runtime':{'python':platform.python_version(),'pytorch':torch.__version__,'device':'cpu','torch_threads':1,'seed':20261222},
        'corpus':{'manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                  'version':corpus_manifest['corpus_version'],'rows':corpus_manifest['rows'],
                  'unique_chunks':corpus_manifest['unique_chunks'],'source_ids':corpus_manifest['source_ids'],
                  'split_policy':corpus_manifest['split_policy'],'external_ood_set':False},
        'training':{'optimizer':'AdamW','updates_per_model':1700,
                    'batch_size_schedule':configs['arch']['batch_size_schedule'],
                    'validation_checkpoint_selection':'at most 16 validation documents and up to 4 context windows per document at each periodic checkpoint; best checkpoint selected by this deterministic subset'},
        'latency_protocol':{'batch_size':1,'sequence_length_bytes':96,'warmup_runs':5,'measured_runs':40,'device':'CPU','threads':1},
        'model_definitions':{'arch':configs['arch']['model'],'transformer_baseline':configs['baseline']['model'],
                             'transformer_baseline_note':'single-head causal self-attention block, one layer'},
        'models':{}
    }
    for kind in ('arch','baseline'):
        model,cfg,st=load(kind,device); n=sum(p.numel() for p in model.parameters())
        v=score(model,val,cfg['model']['max_seq_len'],device)
        t=score(model,test,cfg['model']['max_seq_len'],device)
        lat=latency(model,cfg['model']['max_seq_len'],device)
        result['models'][kind]={'parameter_count':n,'best_validation_ce_from_training':st['best_val'],
                                'validation_recomputed':v,'test':t,'forward_latency':lat,
                                'selected_checkpoint':str(ROOT/'artifacts/checkpoints'/f'best_{kind}.pt')}
    a=result['models']['arch']['parameter_count']; b=result['models']['baseline']['parameter_count']
    result['parameter_count_gap_percent']=abs(a-b)/((a+b)/2)*100
    result['comparison_scope_warning']='Small source-derived internal corpus; results are not evidence of broad language ability or external generalization.'
    out=ROOT/'reports'/'final_comparison.json'; out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__': main()
