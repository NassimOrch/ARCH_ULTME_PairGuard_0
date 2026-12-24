#!/usr/bin/env python3
"""Split-wise full-corpus evaluation to keep long CPU evaluations restartable."""
from __future__ import annotations
import argparse, hashlib, json, platform, sys, time
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from arch_ultime.model import ARCHModel
from arch_ultime.baseline import TransformerBaseline
import evaluate_complete as common

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",choices=["arch","transformer"],required=True)
    ap.add_argument("--split",choices=["validation","test","both"],default="both")
    ap.add_argument("--checkpoint",default="ARCH_ULTIME_complete_final_training.pt")
    ap.add_argument("--transformer-checkpoint",default="best_baseline.pt")
    ap.add_argument("--seq-len",type=int,default=96)
    ap.add_argument("--batch-size",type=int,default=8)
    ap.add_argument("--latency-repeats",type=int,default=3)
    ap.add_argument("--generation-repeats",type=int,default=1)
    ap.add_argument("--measure-runtime",action="store_true")
    ap.add_argument("--out",required=True)
    a=ap.parse_args()
    torch.set_num_threads(1); device=torch.device("cpu")
    data=ROOT/"data"/"derived_corpus"
    selected=["validation","test"] if a.split=="both" else [a.split]
    if a.model=="arch":
        cfg=json.loads((ROOT/"configs"/"arch.json").read_text())
        ckpt_path=ROOT/"artifacts"/"checkpoints"/a.checkpoint
        obj=torch.load(ckpt_path,map_location="cpu",weights_only=False)
        model=ARCHModel(**cfg["model"])
        state=obj.get("best_model_state",obj.get("model"))
        if state is None: raise ValueError("ARCH checkpoint has no model state")
        model.load_state_dict(state,strict=True)
        model.eval()
    else:
        cfg=json.loads((ROOT/"configs"/"baseline.json").read_text())
        ckpt_path=ROOT/"artifacts"/"checkpoints"/a.transformer_checkpoint
        obj=torch.load(ckpt_path,map_location="cpu",weights_only=False)
        model=TransformerBaseline(**cfg["model"])
        model.load_state_dict(obj["model"],strict=True)
        model.eval()
    results={}
    for split in selected:
        rows=common.load_rows(data/f"{split}.jsonl")
        results[split]=common.score(model,rows,a.seq_len,device,a.batch_size)
        results[split]["data_sha256"]=common.digest(data/f"{split}.jsonl")
    runtime={}
    if a.measure_runtime:
        if a.model!="arch":
            runtime={"note":"latency/generation comparison is measured in the ARCH runtime profile only"}
        else:
            runtime={
              "forward_latency":common.forward_latency(model,a.seq_len,device,a.latency_repeats),
              "generation_latency":common.generation_latency(model,a.seq_len,device,a.generation_repeats),
            }
    out={
      "status":"FULL_SPLIT_EVALUATION",
      "model":a.model,
      "checkpoint":ckpt_path.name,
      "checkpoint_sha256":common.digest(ckpt_path),
      "protocol":{"device":"CPU","threads":1,"sequence_length_bytes":a.seq_len,
                  "batch_size":a.batch_size,"loss":"UTF-8 next-byte cross entropy; PAD excluded",
                  "runtime_metrics_include_padded_queries":True,
                  "latency_scope":"forward-only; generation includes incremental cache"},
      "data":{"corpus_type":"source-derived internal corpus; no independent external OOD set"},
      "runtime_environment":{"python":platform.python_version(),"pytorch":torch.__version__},
      "results":results,
      "runtime":runtime,
      "training":({
        "global_updates":obj.get("step"),
        "best_step":obj.get("best_step"),
        "best_validation_subset_ce":obj.get("best_validation_subset_ce"),
        "origin_warm_start":obj.get("warm_start"),
        "origin_warm_start_sha256":obj.get("warm_start_sha256"),
      } if a.model=="arch" else None),
      "limitations":[
        "Single seed; source-derived internal corpus, not an independent external benchmark.",
        "Cross-entropy is next-byte prediction, not human-rated generation quality.",
        "CPU timings are machine-specific and not universal performance claims.",
        "The VPU is a software resource planner; it does not activate physical acceleration hardware.",
        "HNSW is an in-process bounded auxiliary retrieval graph, not a distributed vector database.",
      ]
    }
    target=Path(a.out); target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(out,indent=2,ensure_ascii=False))
if __name__=="__main__": main()
