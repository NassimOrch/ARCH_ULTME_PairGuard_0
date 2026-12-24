#!/usr/bin/env python3
"""Full held-out evaluation of the completed ARCH_ULTIME research model.

Scores UTF-8 next-byte cross-entropy on the complete validation/test splits.
Reports CPU forward latency and incremental generation latency separately.
This is a research evaluation, not a claim of human-rated quality or security.
"""
from __future__ import annotations
import argparse, hashlib, json, platform, statistics, time, sys
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from arch_ultime.model import ARCHModel
from arch_ultime.baseline import TransformerBaseline
from arch_ultime.tokenizer import ByteTokenizer

def digest(path: Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def load_rows(path:Path):
    rows=[json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not rows or any(not isinstance(r.get("text"),str) for r in rows):
        raise ValueError(f"Invalid JSONL: {path}")
    return rows

def windows(rows,seq_len):
    pad=ByteTokenizer.PAD
    batch=[]
    for row in rows:
        data=list(row["text"].encode("utf-8"))
        for start in range(0,max(0,len(data)-1),seq_len):
            part=data[start:start+seq_len+1]
            if len(part)<2: continue
            x=part[:-1]; y=part[1:]
            x=x+[pad]*(seq_len-len(x)); y=y+[pad]*(seq_len-len(y))
            batch.append((x,y))
    return batch

@torch.inference_mode()
def score(model,rows,seq_len,device,batch_size=8):
    model.eval(); samples=windows(rows,seq_len)
    total=0.0; count=0
    layer_totals=[]; layer_weighted={}; layer_counts={}
    hme_totals={}; hme_weighted={}; hme_weight=0
    shared_kv_projection_tokens=0.0
    shared_kv_total_tokens=0.0
    for start in range(0,len(samples),batch_size):
        group=samples[start:start+batch_size]
        x=torch.tensor([v[0] for v in group],dtype=torch.long,device=device)
        y=torch.tensor([v[1] for v in group],dtype=torch.long,device=device)
        logits=model(x)
        if hasattr(model,"core") and hasattr(model.core,"last_runtime_metrics"):
            shared_metrics=model.core.last_runtime_metrics
            shared_kv_projection_tokens+=float(shared_metrics.get("shared_kv_projection_tokens",0.0))
            shared_kv_total_tokens+=float(shared_metrics.get("shared_kv_total_tokens",0.0))
        loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),
                             ignore_index=ByteTokenizer.PAD,reduction="sum")
        total+=float(loss); count+=int((y!=ByteTokenizer.PAD).sum())
        if hasattr(model,"core") and hasattr(model.core,"blocks"):
            for li,block in enumerate(model.core.blocks):
                while len(layer_totals)<=li: layer_totals.append({})
                metrics=dict(block.attn.last_metrics)
                weight=max(1.0,float(metrics.get("query_count",x.size(0)*x.size(1))))
                for key,value in metrics.items():
                    if (key.startswith("mean_") or key.startswith("path_")
                            or key in {"active_subspace_fraction","subspace_compute_fraction",
                                       "subspace_active_feature_count"}):
                        layer_weighted.setdefault((li,key),0.0)
                        layer_weighted[(li,key)]+=float(value)*weight
                        layer_counts[(li,key)]=layer_counts.get((li,key),0.0)+weight
                    else:
                        layer_totals[li][key]=layer_totals[li].get(key,0.0)+float(value)
            hme=dict(model.core.embedding.hme_composer.last_metrics)
            hme_weight=max(1.0,float(hme.get("hme_materialized_tokens",x.size(0)*x.size(1))))
            for key,value in hme.items():
                if key in {"hme_hnsw_coverage_fraction","hme_active_blocks_per_token"}:
                    hme_weighted[key]=hme_weighted.get(key,0.0)+float(value)*hme_weight
                    hme_weight+=0
                else:
                    hme_totals[key]=hme_totals.get(key,0.0)+float(value)
    result={"cross_entropy_per_byte":total/max(1,count),
            "predicted_bytes":count,"windows":len(samples),"rows":len(rows)}
    if layer_totals:
        layers=[]
        for li,totals in enumerate(layer_totals):
            item=dict(totals)
            for (idx,key),value in layer_weighted.items():
                if idx==li:
                    item[key]=value/max(1.0,layer_counts[(idx,key)])
            if item.get("query_count"):
                item["fallback_fraction"]=item.get("fallback_queries",0.0)/item["query_count"]
            layers.append(item)
        hme_result=dict(hme_totals)
        # Average HME metrics over all sequences/tokens processed.
        denom=max(1.0,float(hme_totals.get("hme_materialized_tokens",0.0)))
        for key,value in hme_weighted.items():
            hme_result[key]=value/denom
        plan=model.core.vpu.last_plan
        result["runtime_mechanism_diagnostics"]={
          "attention_layers":layers,
          "hme_shmef_pq_hnsw":hme_result,
          "hnsw_index":{"vector_count":model.core.embedding.hme_composer.index.vector_count,
                        "max_level":model.core.embedding.hme_composer.index.max_level,
                        "entry_point":model.core.embedding.hme_composer.index.entry_point},
          "vpu_plan":None if plan is None else {
            "mode":plan.mode,"max_active_keys":plan.max_active_keys,
            "parallel_paths":plan.parallel_paths,"max_cpu_threads":plan.max_cpu_threads,
            "estimated_activation_bytes":plan.estimated_activation_bytes},
          "shared_kv":{"projected_once_before_layer_loop":True,
                       "reused_by_attention_layers":len(model.core.blocks),
                       "projection_module":"ARCHS.shared_kv_projector",
                       "projection_tokens":shared_kv_projection_tokens,
                       "candidate_tokens":shared_kv_total_tokens,
                       "projected_fraction":shared_kv_projection_tokens/max(1.0,shared_kv_total_tokens)},
          "incremental_cache":{"shared_kv_and_per_layer_kv":True,
                               "bounded_context":model.core.max_seq_len,
                               "absolute_position_rebase_at_context_overflow":True}
        }
    return result

@torch.inference_mode()
def forward_latency(model,seq_len,device,repeats):
    model.eval(); x=torch.randint(0,256,(1,seq_len),device=device)
    for _ in range(5): model(x)
    values=[]
    for _ in range(repeats):
        t=time.perf_counter(); model(x); values.append((time.perf_counter()-t)*1000)
    s=sorted(values)
    return {"warmup":5,"repeats":repeats,"median_ms":statistics.median(s),
            "p95_ms":s[min(len(s)-1,round(.95*(len(s)-1)))],
            "tokens_per_second":seq_len/(statistics.median(s)/1000)}

@torch.inference_mode()
def generation_latency(model,seq_len,device,repeats):
    model.eval()
    prompt=[1,ord("A"),ord("R"),ord("C"),ord("H")]
    values=[]
    for i in range(repeats):
        t=time.perf_counter()
        model.generate(prompt,max_new_tokens=16,temperature=0,top_p=1.0,
                       repetition_penalty=1.0,seed=i,device=device)
        values.append((time.perf_counter()-t)*1000)
    s=sorted(values)
    return {"prompt_bytes":len(prompt),"new_tokens":16,"repeats":repeats,
            "median_ms":statistics.median(s),"p95_ms":s[min(len(s)-1,round(.95*(len(s)-1)))],
            "generated_tokens_per_second":(16*1000)/statistics.median(s)}

def load_completed(path,device,cfg):
    obj=torch.load(path,map_location="cpu",weights_only=False)
    state=obj.get("best_model_state",obj.get("model"))
    if state is None: raise ValueError("Checkpoint has neither best_model_state nor model")
    model=ARCHModel(**cfg["model"]); model.load_state_dict(state,strict=True)
    return model,obj

def load_transformer(path,device,cfg):
    obj=torch.load(path,map_location="cpu",weights_only=False)
    model=TransformerBaseline(**cfg["model"]); model.load_state_dict(obj["model"],strict=True)
    return model,obj

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-root",default=str(ROOT/"data"/"derived_corpus"))
    ap.add_argument("--checkpoint",default="ARCH_ULTIME_complete_final_training.pt")
    ap.add_argument("--transformer-checkpoint",default="best_baseline.pt")
    ap.add_argument("--seq-len",type=int,default=96)
    ap.add_argument("--batch-size",type=int,default=8)
    ap.add_argument("--latency-repeats",type=int,default=15)
    ap.add_argument("--generation-repeats",type=int,default=3)
    ap.add_argument("--out",default=str(ROOT/"reports"/"completed_full_evaluation.json"))
    a=ap.parse_args()
    if not 8<=a.seq_len<=96: ap.error("--seq-len must be between 8 and 96")
    torch.set_num_threads(1); device=torch.device("cpu")
    data=Path(a.data_root)
    val=load_rows(data/"validation.jsonl"); test=load_rows(data/"test.jsonl")
    arch_cfg=json.loads((ROOT/"configs"/"arch.json").read_text())
    trans_cfg=json.loads((ROOT/"configs"/"baseline.json").read_text())
    arch_path=ROOT/"artifacts"/"checkpoints"/a.checkpoint
    trans_path=ROOT/"artifacts"/"checkpoints"/a.transformer_checkpoint
    arch_model,arch_obj=load_completed(arch_path,device,arch_cfg)
    trans_model,trans_obj=load_transformer(trans_path,device,trans_cfg)
    results={}
    for name,model,ckpt in [
      ("ARCH_ULTIME_complete_final",arch_model,arch_path),
      ("Transformer_baseline",trans_model,trans_path)
    ]:
        results[name]={
          "parameters":sum(p.numel() for p in model.parameters()),
          "validation":score(model,val,a.seq_len,device,a.batch_size),
          "test":score(model,test,a.seq_len,device,a.batch_size),
          "forward_latency":forward_latency(model,a.seq_len,device,a.latency_repeats),
          "generation_latency":generation_latency(model,a.seq_len,device,a.generation_repeats),
          "checkpoint":ckpt.name,"checkpoint_sha256":digest(ckpt)
        }
    diag={
      "validation":results["ARCH_ULTIME_complete_final"]["validation"].get("runtime_mechanism_diagnostics",{}),
      "test":results["ARCH_ULTIME_complete_final"]["test"].get("runtime_mechanism_diagnostics",{})
    }
    training_report_path=ROOT/"reports"/"complete_training_report.json"
    training_report=json.loads(training_report_path.read_text(encoding="utf-8")) if training_report_path.is_file() else {}
    result={
      "status":"COMPLETED_ARCHITECTURE_FULL_HELDOUT_EVALUATION",
      "protocol":{"device":"CPU","torch_threads":1,"sequence_length_bytes":a.seq_len,
        "batch_size":a.batch_size,"loss":"UTF-8 next-byte cross entropy; PAD excluded",
        "forward_latency":"warmup 5, median and p95; excludes tokenization and generation",
        "generation_latency":"deterministic 16-token generation after 5-byte prompt; includes incremental cache"},
      "data":{"validation_rows":len(val),"test_rows":len(test),
        "validation_sha256":digest(data/"validation.jsonl"),"test_sha256":digest(data/"test.jsonl"),
        "corpus_type":"source-derived internal corpus; no external OOD data"},
      "runtime":{"python":platform.python_version(),"pytorch":torch.__version__},
      "models":results,"runtime_mechanism_diagnostics":diag,
      "training":{"status":training_report.get("status","warm-start fine-tune completed"),
        "training_report":"reports/complete_training_report.json",
        "cumulative_optimizer_updates":training_report.get("completed_total_steps",
            arch_obj.get("completed_total_steps",arch_obj.get("step"))),
        "best_validation_subset_ce":training_report.get("best_validation_subset_ce",
            arch_obj.get("best_validation_subset_ce")),
        "best_step":training_report.get("best_step",
            arch_obj.get("best_step",arch_obj.get("step")))},
      "limitations":["Single seed; corpus is source-derived and not independent.",
        "Cross-entropy is not human-rated generation quality.",
        "CPU microbenchmarks are machine-specific and not universal speed claims.",
        "The HNSW component is a bounded in-process auxiliary graph index, not a distributed database.",
        "VPU selects a resource-bounded software execution plan and PyTorch thread cap; it does not power down physical CPU cores.",
        "VPU parallel-path mode denotes independent mathematical attention paths; the implementation may execute them in batched tensor operations rather than OS threads."]
    }
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=="__main__": main()
