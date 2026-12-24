#!/usr/bin/env python3
"""Calibrate routing, TSN, and key gates using the validation split only."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from arch_ultime.model import ARCHModel


def digest(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def load_validation(path: Path):
    rows=[json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    if not rows or any(not isinstance(r.get("text"),str) for r in rows):
        raise ValueError(f"invalid validation corpus: {path}")
    return rows


def run_validation(model, rows, collect_fallback=False, batch_size=8):
    """Batch all validation windows while excluding right-padding from statistics."""
    n=len(model.core.blocks)
    result={
        "fallback_base":[[] for _ in range(n)],
        "margins":[[] for _ in range(n)],
        "confidence":[[] for _ in range(n)],
        "risk":[[] for _ in range(n)],
        "gates":[[] for _ in range(n)],
        "component_counts":[{} for _ in range(n)],
        "valid_tokens":0,
        "windows":0,
        "batch_size":int(batch_size),
    }
    windows=[]
    for row in rows:
        data=list(row["text"].encode("utf-8"))
        for start in range(0,max(0,len(data)-1),96):
            part=data[start:start+96]
            if len(part)>0:
                windows.append(part)
    result["windows"]=len(windows)
    result["valid_tokens"]=sum(len(x) for x in windows)
    model.eval()
    with torch.inference_mode():
        for offset in range(0,len(windows),batch_size):
            parts=windows[offset:offset+batch_size]
            x=torch.full((len(parts),96),256,dtype=torch.long)
            lengths=[len(part) for part in parts]
            for bi,part in enumerate(parts):
                x[bi,:len(part)]=torch.tensor(part,dtype=torch.long)
            _=model(x)
            for i,block in enumerate(model.core.blocks):
                a=block.attn
                names=("diagnostic_confidence","diagnostic_risk","diagnostic_margin",
                       "diagnostic_gate_probability","diagnostic_fallback_base")
                arrays={name:getattr(a,name).reshape(len(parts),96).cpu() for name in names}
                for bi,length in enumerate(lengths):
                    result["confidence"][i].extend(arrays["diagnostic_confidence"][bi,:length].tolist())
                    result["risk"][i].extend(arrays["diagnostic_risk"][bi,:length].tolist())
                    result["margins"][i].extend(arrays["diagnostic_margin"][bi,:length].tolist())
                    result["gates"][i].extend(arrays["diagnostic_gate_probability"][bi,:length].tolist())
                    if collect_fallback:
                        result["fallback_base"][i].extend(
                            arrays["diagnostic_fallback_base"][bi,:length].to(torch.bool).tolist())
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--checkpoint",default="ARCH_ULTIME_complete_v1.pt")
    ap.add_argument("--target-key-keep",type=float,default=0.70)
    ap.add_argument("--target-fallback",type=float,default=0.05)
    ap.add_argument("--max-fallback",type=float,default=0.10)
    ap.add_argument("--tsn-risk-quantile",type=float,default=0.98)
    a=ap.parse_args()
    if not 0.50<=a.target_key_keep<1.0:
        ap.error("target key keep must be in [0.50,1)")
    if not 0<a.target_fallback<=a.max_fallback<=0.5:
        ap.error("fallback budgets must satisfy 0 < target <= max <= 0.5")
    if not 0.90<=a.tsn_risk_quantile<1.0:
        ap.error("TSN risk quantile must be in [0.90,1)")

    torch.set_num_threads(1)
    checkpoint=ROOT/"artifacts"/"checkpoints"/a.checkpoint
    obj=torch.load(checkpoint,map_location="cpu",weights_only=False)
    cfg=obj.get("config") or json.loads((ROOT/"configs"/"arch.json").read_text())
    state=obj.get("best_model_state",obj.get("model"))
    if state is None:
        raise ValueError("checkpoint has no model state")
    model=ARCHModel(**cfg["model"])
    model.load_state_dict(state,strict=True)
    model.eval()
    rows=load_validation(ROOT/"data"/"derived_corpus"/"validation.jsonl")

    # Pass 1: observe model risk and gate probabilities under current weights.
    first=run_validation(model,rows)
    conf=torch.tensor([z for layer in first["confidence"] for z in layer],dtype=torch.float32)
    finite_margin=torch.tensor([
        z for layer in first["margins"] for z in layer
        if z != float("inf") and z == z
    ],dtype=torch.float32)
    if not conf.numel() or not finite_margin.numel():
        raise RuntimeError("no valid validation confidence/margin observations")
    route_low=float(torch.quantile(conf,0.10))
    route_high=float(torch.quantile(conf,0.90))
    if route_high < route_low:
        route_low,route_high=route_high,route_low

    key_thresholds=[]
    key_stats=[]
    for i,values in enumerate(first["gates"]):
        p=torch.tensor(values,dtype=torch.float32)
        if not p.numel():
            raise RuntimeError(f"no gate probabilities for layer {i}")
        threshold=float(torch.quantile(p,1.0-a.target_key_keep))
        key_thresholds.append(threshold)
        key_stats.append({
            "layer":i,"samples":int(p.numel()),"threshold":threshold,
            "raw_probability_keep_fraction":float((p>=threshold).float().mean()),
            "probability_quantiles":{
                str(q):float(torch.quantile(p,q))
                for q in (.01,.05,.1,.25,.5,.75,.9,.95,.99)}})

    risk_thresholds=[]
    risk_stats=[]
    for i,values in enumerate(first["risk"]):
        r=torch.tensor(values,dtype=torch.float32)
        threshold=float(torch.quantile(r,a.tsn_risk_quantile))
        # Do not lower an already stricter configured threshold.
        prior=float(model.core.blocks[i].attn.confidence_threshold)
        threshold=max(prior,threshold)
        risk_thresholds.append(threshold)
        risk_stats.append({
            "layer":i,"samples":int(r.numel()),"threshold":threshold,
            "risk_quantiles":{
                str(q):float(torch.quantile(r,q))
                for q in (.5,.9,.95,.98,.99,.995)}})

    # Pass 2: enforce the calibrated key/TSN thresholds; collect base alarms
    # with ambiguity disabled. The ambiguity sweep is then exact and offline.
    for i,block in enumerate(model.core.blocks):
        block.attn.key_gate.threshold=key_thresholds[i]
        block.attn.confidence_threshold=risk_thresholds[i]
        block.attn.router.low=route_low
        block.attn.router.high=route_high
        block.attn.ambiguity_margin=0.0
    second=run_validation(model,rows,collect_fallback=True)
    margins_flat=torch.tensor([
        z for layer in second["margins"] for z in layer
        if z != float("inf") and z == z
    ],dtype=torch.float32)
    candidates=[0.0]+[
        float(torch.quantile(margins_flat,q))
        for q in (.001,.005,.01,.02,.03,.05,.075,.10,.15,.20)
    ]
    sweep=[]
    for threshold in sorted(set(candidates)):
        count=total=0
        for i in range(len(model.core.blocks)):
            base=torch.tensor(second["fallback_base"][i],dtype=torch.bool)
            margin=torch.tensor(second["margins"][i],dtype=torch.float32)
            n=min(base.numel(),margin.numel())
            count+=int((base[:n] | (margin[:n] < threshold)).sum())
            total+=n
        sweep.append({"ambiguity_margin":threshold,"fallback_fraction":count/max(1,total)})
    feasible=[x for x in sweep if x["fallback_fraction"]<=a.max_fallback]
    if feasible:
        selected=min(feasible,key=lambda x:(
            abs(x["fallback_fraction"]-a.target_fallback),-x["ambiguity_margin"]))
    else:
        selected=min(sweep,key=lambda x:x["fallback_fraction"])
    selected_margin=selected["ambiguity_margin"]

    cfg["model"]["route_low_threshold"]=route_low
    cfg["model"]["route_high_threshold"]=route_high
    cfg["model"]["ambiguity_margin"]=selected_margin
    cfg["model"]["key_gate_thresholds"]=key_thresholds
    cfg["model"]["confidence_thresholds"]=risk_thresholds
    (ROOT/"configs"/"arch.json").write_text(
        json.dumps(cfg,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    output={
      "status":"CALIBRATED_ON_VALIDATION_ONLY",
      "calibration_split":"validation",
      "checkpoint":checkpoint.name,
      "checkpoint_sha256":digest(checkpoint),
      "validation_rows":len(rows),
      "validation_windows":second["windows"],
      "validation_valid_tokens":second["valid_tokens"],
      "calibration_batch_size":second["batch_size"],
      "right_padding_excluded_from_statistics":True,
      "target_key_keep_fraction":a.target_key_keep,
      "key_gate_layers":key_stats,
      "tsn_risk_layers":risk_stats,
      "selected_thresholds":{
        "route_low_threshold":route_low,
        "route_high_threshold":route_high,
        "ambiguity_margin":selected_margin,
        "key_gate_thresholds":key_thresholds,
        "confidence_thresholds":risk_thresholds},
      "base_alarm_counts_by_layer":"not separately aggregated in batched mode; fallback calibration uses per-token diagnostic arrays",
      "fallback_measurement":{
        "fraction":selected["fallback_fraction"],
        "target":a.target_fallback,"maximum":a.max_fallback,
        "candidate_sweep":sweep},
      "selection_policy":"two full validation passes; no test data used",
      "warning":"Thresholds are empirical runtime controls, not probability calibration."
    }
    (ROOT/"reports"/"router_calibration_final.json").write_text(
        json.dumps(output,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(output,indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
