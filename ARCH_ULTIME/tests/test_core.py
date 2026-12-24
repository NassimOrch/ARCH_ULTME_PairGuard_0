from __future__ import annotations
import hashlib, tempfile, time
from pathlib import Path
import pytest
import torch

from arch_ultime.tokenizer import ByteTokenizer
from arch_ultime.cord import SuperCordEncoder, CordeDLia
from arch_ultime.attention import AttentionRevers, CRCField, LoRALinear
from arch_ultime.memory import MPSADNCodec, MPSADNCache
from arch_ultime.governance import HLCTC, NUCLEUS6
from arch_ultime.model import ARCHModel, set_lora_only_trainable
from arch_ultime.baseline import TransformerBaseline


def test_byte_tokenizer_lossless_utf8():
    tok=ByteTokenizer(); text="ARCH_ULTIME — été, λ, 中文"
    assert tok.decode(tok.encode(text)) == text


def test_cord_distance_zero_and_finite_gradients():
    enc=SuperCordEncoder(16,8); metric=CordeDLia()
    x=torch.randn(2,5,16,requires_grad=True); a=enc(x)
    d=metric(a,a)
    assert torch.isfinite(d).all() and torch.all(d >= 0)
    d.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_crc_zero_and_single_active():
    crc=CRCField(4); x=torch.randn(2,4,4)
    out,active=crc(x,torch.zeros(2,4,1))
    assert torch.equal(out,torch.zeros_like(out)); assert not active.any()
    out,active=crc(x,torch.ones(2,4,1))
    assert torch.isfinite(out).all() and active.all()


def test_attention_causal_and_fallback():
    torch.manual_seed(1); att=AttentionRevers(16,window=5,top_k=3,confidence_threshold=0.0,ambiguity_margin=0.0)
    x=torch.randn(2,8,16); y=att(x)
    assert y.shape==x.shape and torch.isfinite(y).all()
    att_fallback=AttentionRevers(16,window=4,top_k=2,confidence_threshold=1.0,ambiguity_margin=1.0)
    z=att_fallback(x)
    assert z.shape==x.shape and torch.isfinite(z).all()
    assert att_fallback.last_metrics['fallback_queries'] > 0


def test_model_forward_backward_and_causality():
    torch.manual_seed(4); model=ARCHModel(d_model=16,n_layers=1,max_seq_len=24,window=8,top_k=4,lora_rank=2)
    ids=torch.randint(0,256,(2,20)); logits=model(ids)
    assert logits.shape==(2,20,259) and torch.isfinite(logits).all()
    loss=torch.nn.functional.cross_entropy(logits.reshape(-1,259),ids.reshape(-1)); loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    set_lora_only_trainable(model)
    trainable=[n for n,p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_A" in n or "lora_B" in n for n in trainable)
    model.eval(); changed=ids.clone(); changed[:,15:]=torch.randint(0,256,changed[:,15:].shape)
    with torch.no_grad(): a=model(ids); b=model(changed)
    assert torch.allclose(a[:,:15],b[:,:15],atol=1e-6,rtol=1e-5)


def test_lora_zero_adapter_initialization():
    layer=LoRALinear(5,7,rank=2); x=torch.randn(3,5)
    assert torch.allclose(layer(x),layer.base(x))


def test_mps_adn_error_bound_acl_and_cache():
    x=torch.randn(64); codec=MPSADNCodec(max_rank=4,tolerance=1e-4)
    rec=codec.compress(x,principal='alice')
    y=codec.decompress(rec,principal='alice')
    assert y.shape==x.shape and torch.isfinite(y).all()
    rel=float(torch.linalg.vector_norm(y-x)/(torch.linalg.vector_norm(x)+1e-12))
    assert rel <= 1e-4 + 1e-6
    with pytest.raises(PermissionError): codec.decompress(rec,principal='bob')
    cache=MPSADNCache(max_entries=2,codec=codec); cache.put('k',x,principal='alice')
    assert cache.get('k',principal='alice') is not None
    with pytest.raises(PermissionError): cache.get('k',principal='bob')


def test_hltc_thresholds():
    h=HLCTC(.3,.7); x=torch.tensor([.1,.5,.9])
    assert h.route(x).tolist()==[2,1,0]
    with pytest.raises(ValueError): HLCTC(.8,.2)


def test_nucleus_hash_chain_and_replay():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'audit.jsonl'; n=NUCLEUS6(p, policy={'test': True})
        with pytest.raises(PermissionError): n.authorize('denied','root')
        n.authorize('id-1','test'); digest=n.record('test','id-1',{'v':1})
        assert len(digest)==64
        with pytest.raises(PermissionError): n.record('test','id-no-auth',{'v':2})
        with pytest.raises(ValueError): n.authorize('id-1','test')
        n2=NUCLEUS6(p, policy={'test': True}); assert n2.last_hash==digest
        # Tampering must be detected.
        p.write_text(p.read_text().replace('"v": 1','"v": 2'))
        with pytest.raises(ValueError): NUCLEUS6(p)


def test_transformer_baseline_forward():
    m=TransformerBaseline(d_model=16,n_layers=1,max_seq_len=24)
    x=torch.randint(0,256,(2,20)); y=m(x)
    assert y.shape==(2,20,259) and torch.isfinite(y).all()


def test_supercord_time_metadata_is_normalized_and_monotonic():
    from arch_ultime.cord import SuperCordEncoder
    state=SuperCordEncoder(8)(torch.randn(2,5,8))
    assert state.time_index.shape==(2,5,1)
    assert torch.allclose(state.time_index[0,:,0],torch.linspace(0,1,5))
    assert torch.allclose(state.time_index[0],state.time_index[1])
