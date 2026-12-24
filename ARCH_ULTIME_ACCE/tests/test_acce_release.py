import json
from pathlib import Path
import torch
from arch_ultime.model import ARCHModel

ROOT=Path(__file__).resolve().parents[1]

def test_acce_c_emb_forward_and_backward():
    cfg=json.loads((ROOT/"configs/arch_acce.json").read_text())
    model=ARCHModel(**cfg["model"])
    ids=torch.randint(0,256,(2,24))
    out=model(ids)
    assert out.shape==(2,24,259)
    assert torch.isfinite(out).all()
    loss=out.square().mean()
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters() if p.requires_grad)

def test_selected_acce_checkpoint_loads_strictly():
    cfg=json.loads((ROOT/"configs/arch_acce.json").read_text())
    model=ARCHModel(**cfg["model"])
    p=ROOT/"artifacts/checkpoints/ARCH_ULTIME_ACCE_C_EMB_120steps_seq96.pt"
    state=torch.load(p,map_location="cpu",weights_only=False)
    model.load_state_dict(state["model"],strict=True)
    assert state["attention_mode"]=="acce_c"
    assert state["step"]==120
