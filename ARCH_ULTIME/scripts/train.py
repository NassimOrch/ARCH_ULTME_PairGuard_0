#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json, math, os, random, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from arch_ultime.model import ARCHModel
from arch_ultime.baseline import TransformerBaseline
from arch_ultime.tokenizer import ByteTokenizer


def read_rows(name):
    import json
    path = ROOT / "data" / f"{name}.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def batch(rows, batch_size, seq_len, rng, device):
    xs, ys = [], []
    for _ in range(batch_size):
        row = rows[rng.randrange(len(rows))]
        data = list(row["text"].encode("utf-8"))
        need = seq_len + 1
        if len(data) >= need:
            start = rng.randrange(0, len(data) - need + 1)
            part = data[start:start + need]
        else:
            part = data + [ByteTokenizer.PAD] * (need - len(data))
        xs.append(part[:-1]); ys.append(part[1:])
    return torch.tensor(xs, dtype=torch.long, device=device), torch.tensor(ys, dtype=torch.long, device=device)


@torch.no_grad()
def evaluate(model, rows, seq_len, device, limit_batches=64):
    model.eval(); loss_sum = 0.0; count = 0
    if len(rows) > limit_batches:
        indices = sorted(set(round(i * (len(rows) - 1) / max(1, limit_batches - 1)) for i in range(limit_batches)))
        eval_rows = [rows[i] for i in indices]
    else:
        eval_rows = rows
    for row in eval_rows:
        data = list(row["text"].encode("utf-8"))
        if len(data) < 2: continue
        for start in range(0, min(len(data) - 1, seq_len * 4), seq_len):
            part = data[start:start + seq_len + 1]
            if len(part) < 2: continue
            x = torch.tensor([part[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([part[1:]], dtype=torch.long, device=device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=ByteTokenizer.PAD, reduction="sum")
            valid = int((y != ByteTokenizer.PAD).sum())
            loss_sum += float(loss); count += valid
    model.train()
    if not count: return float("inf")
    return loss_sum / count


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    with tmp.open("rb+") as f: os.fsync(f.fileno())
    os.replace(tmp, path)


def batch_size_for_step(config, step: int) -> int:
    """Return the registered batch size for a global optimizer step."""
    schedule = config.get("batch_size_schedule")
    if not schedule:
        return int(config["batch_size"])
    for phase in schedule:
        if step <= int(phase["end_step"]):
            return int(phase["batch_size"])
    return int(schedule[-1]["batch_size"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["arch", "baseline"], default="arch")
    ap.add_argument("--target-step", type=int, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()
    config = json.loads((ROOT / "configs" / f"{args.model}.json").read_text())
    torch.set_num_threads(int(config.get("torch_threads", 1)))
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and config.get("use_cuda", False) else "cpu")
    train_rows, val_rows = read_rows("train"), read_rows("validation")
    if args.model == "arch": model = ARCHModel(**config["model"])
    else: model = TransformerBaseline(**config["model"])
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    ckpt_dir = ROOT / "artifacts" / "checkpoints"; ckpt_dir.mkdir(parents=True, exist_ok=True)
    prefix = "arch" if args.model == "arch" else "baseline"
    latest = ckpt_dir / f"latest_{prefix}.pt"
    best_path = ckpt_dir / f"best_{prefix}.pt"
    history_path = ROOT / "reports" / f"training_history_{prefix}.csv"
    step, best_val = 0, float("inf")
    if args.resume:
        if not latest.exists(): raise FileNotFoundError(f"resume demandé mais checkpoint absent: {latest}")
        state = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(state["model"], strict=True); opt.load_state_dict(state["optimizer"])
        step, best_val = state["step"], state["best_val"]
        random.setstate(state["python_rng"]); torch.set_rng_state(state["torch_rng"])
    if args.target_step < step: raise ValueError("target-step inférieur à l'étape déjà entraînée")
    history_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume and history_path.exists() else "w"
    with history_path.open(mode, newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if mode == "w": writer.writerow(["step", "train_loss", "validation_ce", "perplexity", "seconds", "fallback_fraction"])
        started = time.time()
        model.train()
        for current in range(step + 1, args.target_step + 1):
            current_batch_size = batch_size_for_step(config, current)
            x, y = batch(train_rows, current_batch_size, config["model"]["max_seq_len"], random, device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=ByteTokenizer.PAD)
            if not torch.isfinite(loss): raise FloatingPointError(f"loss non finie à l'étape {current}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            if not torch.isfinite(grad_norm): raise FloatingPointError(f"gradient non fini à l'étape {current}")
            opt.step()
            # Atomic rolling checkpoint every configured interval, including optimizer and RNG state.
            if current % config.get("checkpoint_every", 10) == 0:
                rolling_state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": current,
                                 "best_val": best_val, "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
                                 "seed": args.seed, "config": config, "model_kind": args.model}
                atomic_save(rolling_state, latest)
                if current % config.get("snapshot_every", 30) == 0:
                    atomic_save(rolling_state, ckpt_dir / f"rolling_{current:04d}_{prefix}.pt")
            if current % config["eval_every"] == 0 or current == args.target_step:
                val = evaluate(model, val_rows, config["model"]["max_seq_len"], device, limit_batches=config.get("train_eval_rows", 16))
                if not math.isfinite(val): raise FloatingPointError(f"validation non finie à {current}")
                fallback = 0.0
                if args.model == "arch":
                    metrics = [m.attn.last_metrics.get("fallback_fraction", 0.0) for m in model.core.blocks]
                    fallback = sum(metrics) / max(1, len(metrics))
                writer.writerow([current, float(loss.detach()), val, math.exp(min(val, 20)), time.time() - started, fallback]); f.flush()
                state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": current,
                         "best_val": min(best_val, val), "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
                         "seed": args.seed, "config": config, "model_kind": args.model}
                atomic_save(state, latest)
                phase = min(3, (current - 1) // max(1, config["total_steps"] // 3) + 1)
                atomic_save(state, ckpt_dir / f"phase_{phase}_{prefix}.pt")
                if val < best_val:
                    best_val = val; state["best_val"] = best_val
                    atomic_save(state, best_path)
                print(f"{args.model} step={current}/{args.target_step} batch={current_batch_size} train_ce={float(loss.detach()):.4f} val_ce={val:.4f} val_ppl={math.exp(min(val,20)):.3f} fallback={fallback:.4f}", flush=True)
    final = torch.load(latest, map_location="cpu", weights_only=False)
    summary = {"model": args.model, "completed_steps": final["step"], "target_steps": config["total_steps"],
               "complete": final["step"] >= config["total_steps"], "best_validation_ce": final["best_val"],
               "best_validation_perplexity": math.exp(min(final["best_val"],20)), "seed": args.seed,
               "device": str(device), "parameter_count": sum(p.numel() for p in model.parameters()),
               "checkpoint": str(best_path)}
    (ROOT / "reports" / f"training_summary_{prefix}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__": main()
