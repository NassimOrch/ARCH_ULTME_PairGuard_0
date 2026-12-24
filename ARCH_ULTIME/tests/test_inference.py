from __future__ import annotations
import torch
from arch_ultime.model import ARCHModel
from arch_ultime.orchestration import ARCHN
from arch_ultime.governance import NUCLEUS6
from arch_ultime.memory import MPSADNCache, MPSADNCodec


def test_end_to_end_prompt_response_and_exact_cache(tmp_path):
    torch.manual_seed(11)
    model=ARCHModel(d_model=16,n_layers=1,max_seq_len=32,window=8,top_k=4,lora_rank=2)
    log=NUCLEUS6(tmp_path/'audit.jsonl', policy={'test': True})
    memory=MPSADNCache(codec=MPSADNCodec(max_rank=8,tolerance=0.0))
    app=ARCHN(model,memory=memory,nucleus=log,principal='test')
    first=app.respond('ARCH test',max_new_tokens=6,temperature=0.0,request_id='req-1',seed=3)
    second=app.respond('ARCH test',max_new_tokens=6,temperature=0.0,request_id='req-2',seed=3)
    assert first['response']==second['response']
    assert first['cache_hit'] is False and second['cache_hit'] is True
    assert len(first['audit_hash'])==64 and len(second['audit_hash'])==64
    assert (tmp_path/'audit.jsonl').exists()
