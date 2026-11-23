"""Time one training step and one logging pass for a list of (p, width, frac, replicas) settings.

Used to plan step 5: the work per step grows roughly like frac * p^2 (training pairs) * width * p, so
large p needs a faster GPU than the T4s of steps 1-4. Prints seconds per step, seconds per logging
pass (evaluate() on all p^2 pairs), peak GPU memory, and the hours 100,000 steps would take with a
log every 100 steps.

  python bench.py --device cuda --configs 97,512,0.3,64 197,512,0.15,16 401,512,0.1,16
"""
import argparse
import time

import torch

from grokpred.data import batched_split
from grokpred.losses import training_loss
from grokpred.model import BatchedMLP
from grokpred.optim import BatchedAdamW
from grokpred.train import evaluate, make_deterministic, pick_device


def bench(p, width, frac, n_rep, device, n_steps=30):
    D = batched_split(p, frac, list(range(n_rep)), device)
    model = BatchedMLP(p, width, list(range(n_rep))).to(device)
    opt = BatchedAdamW(model.parameters(), lr=[1e-3] * n_rep, weight_decay=[1.0] * n_rep, eps=[1e-8] * n_rep)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)

    def step():
        opt.zero_grad()
        training_loss("margin", model(D["a_tr"], D["b_tr"]), D["y_tr"]).sum().backward()
        opt.step()

    for _ in range(3):                      # warm-up: first calls include one-time setup
        step()
    sync(); t0 = time.time()
    for _ in range(n_steps):
        step()
    sync(); t_step = (time.time() - t0) / n_steps
    evaluate(model, D); sync(); t0 = time.time()
    evaluate(model, D); sync(); t_eval = time.time() - t0
    mem = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else float("nan")
    return t_step, t_eval, mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--configs", nargs="+", required=True, help="p,width,frac,replicas ...")
    a = ap.parse_args()
    device = pick_device(a.device)
    make_deterministic(device)
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(f"torch {torch.__version__} on {device} ({name})")
    print("| p | width | frac | replicas | s/step | s/log | peak GB | hours per 100k steps |")
    print("|---|---|---|---|---|---|---|---|")
    for c in a.configs:
        p, width, frac, n_rep = c.split(",")
        p, width, frac, n_rep = int(p), int(width), float(frac), int(n_rep)
        if device.type == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        try:
            t_step, t_eval, mem = bench(p, width, frac, n_rep, device)
            hours = (100_000 * t_step + 1000 * t_eval) / 3600
            print(f"| {p} | {width} | {frac} | {n_rep} | {t_step:.4f} | {t_eval:.3f} | {mem:.1f} | {hours:.2f} |", flush=True)
        except torch.OutOfMemoryError:
            print(f"| {p} | {width} | {frac} | {n_rep} | out of memory | | | |", flush=True)


if __name__ == "__main__":
    main()
