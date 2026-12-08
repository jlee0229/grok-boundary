"""Step 5 follow-up 4: the cut experiment ("ungrokking", shrink.py) with less computing per network.

shrink.py trains a base network and all of its cut copies side by side from step 0, and after the cut it
still passes every pair of the large training set through every copy (the pairs taken away just get
weight 0 in the loss). At p = 401 that made two networks cost 9 GPU-hours. Two changes here, neither of
which changes what a copy is trained on:

  1. Before the cut only the base networks are trained, one replica per (mask, init). At the cut step the
     full state of each one (weights and Adam's two moment estimates) is copied once per target fraction.
  2. After the cut the batch only holds the training pairs that some copy still uses: the first
     max(target) * p * p pairs of each mask. Masks are nested (grokpred/data.py), so these are exactly
     the pairs the copies keep, and a copy with a smaller target still gets weight 0 on the rest.

Three commands:

  new    train base networks on --from_frac to step --at, then cut each to every fraction in --to and
         keep training (this is shrink.py's experiment for new masks):
             python shrink_fork.py new --p 401 --width 0 --from_frac 0.1865 --masks 2 3 4 5 --at 50000 \
                                       --to 0.062 0.054 --steps 300000 --out runs/shrink401 --tag _m2-5
         With --wd the whole experiment (before and after the cut) runs at another weight decay; the value
         goes into the file name (..._wd0.3), as in scaling.py.
  more   continue cut copies of an unfinished shrink.py batch from its checkpoint, keeping only the
         copies at the fractions in --to:
             python shrink_fork.py more --source runs/shrink/p401_w2117_from0.1865 \
                                        --to 0.062 0.054 0.047 0.040 --steps 1000000 --out runs/shrink401 --tag _m0-1
  (both write <out>/p<p>_w<width>_from<from_frac><tag>.{json,npz,final.pt}, the files analyze_shrink.py reads)

How it is done: each command writes a checkpoint for the new batch (build_checkpoint below) and then calls
the ordinary training loop with resume=True, which starts from that checkpoint. So the training code is
the one every other experiment uses, and a job that is preempted or runs out of time continues from its
last checkpoint when the same command is run again.

Differences from a shrink.py batch that matter when reading the output:
  - there is no base run in the batch after the cut, and no "fork_check" (a copy starts as an exact copy
    of its base network's state, by construction);
  - the training-set columns of the log (train_acc, margins, ...) cover the pairs the batch still holds,
    i.e. the kept pairs of the largest target; for a copy with a smaller target they include pairs it no
    longer trains on. Test accuracy is unchanged: always the pairs outside the original large training set.
  - before the cut, the log rows of a copy are its base network's.
"""
import argparse
import json
import os

import numpy as np
import torch

from grokpred.data import batched_split
from grokpred.train import train_batch
from scaling import EPS, LR, WD, scaled_width

TRAIN_KEYS, TEST_KEYS = ("a_tr", "b_tr", "y_tr"), ("a_te", "b_te", "y_te")


def same(f, g):
    """Two train fractions given on the command line and stored in a file are the same number."""
    return abs(f - g) < 1e-9


def build_checkpoint(ck, picks, cfg, out_path):
    """Write <out_path>.ckpt.pt for a new batch whose replica j starts from replica picks[j][0] of the
    checkpoint `ck` and is described by the dict picks[j][1].

    ck: a checkpoint as grokpred/train.py writes it (weights [R, ...], Adam's moments, the log so far and,
    if the batch had forks, its training/test pairs and loss weights "D").
    Everything with a replica dimension is re-indexed by the picked replicas (a replica picked several
    times is copied), and the training pairs are cut down to the first cfg["train_keep"] of each mask."""
    idx = torch.tensor([k for k, _ in picks])
    replicas = [rep for _, rep in picks]
    keep = cfg["train_keep"]
    if ck.get("D") is not None:                  # the source had forks: its pairs and loss weights are saved
        D = {k: v[idx] for k, v in ck["D"].items()}
    else:                                        # no forks so far: every pair of the mask is trained on
        D = batched_split(cfg["p"], cfg["frac"], [rep["mask_seed"] for rep in replicas])
        D["w_tr"] = torch.ones(D["y_tr"].shape, dtype=ck["W_in"].dtype)
    for k in TRAIN_KEYS + ("w_tr",):
        D[k] = D[k][:, :keep].clone()
    # A copy must not lose a pair it still trains on: its own kept pairs all lie inside the first `keep`.
    assert all(rep["shrink_keep"] <= keep for rep in replicas)
    state = {"step": ck["step"], "cfg": cfg, "replicas": replicas,
             "W_in": ck["W_in"][idx].clone(), "W_out": ck["W_out"][idx].clone(),
             "opt": {"t": ck["opt"]["t"], "m": [m[idx].clone() for m in ck["opt"]["m"]],
                     "v": [v[idx].clone() for v in ck["opt"]["v"]]},
             "steps_logged": list(ck["steps_logged"]),
             "logs": {k: np.asarray(v)[:, idx.numpy()] for k, v in ck["logs"].items()},
             "snaps": {"step": [], "W_in": [], "W_out": []}, "since": None, "seconds": 0.0,
             "nonfinite": ck["nonfinite"], "resumed_at": [], "fork_check": [], "D": D}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save(state, out_path + ".ckpt.tmp")
    os.replace(out_path + ".ckpt.tmp", out_path + ".ckpt.pt")


def cut_picks(base_replicas, p, targets, at):
    """For `new`: every base network, once per target fraction (largest first)."""
    return [(k, dict(base, shrink_at=at, shrink_to=f, shrink_keep=int(f * p * p)))
            for k, base in enumerate(base_replicas) for f in targets]


def more_picks(source_replicas, targets):
    """For `more`: the cut copies of a shrink.py batch whose target is one of `targets`. The "base" key (the
    position of the uncut twin in the old batch) is dropped: that twin is not in the new batch."""
    return [(k, {key: v for key, v in rep.items() if key != "base"})
            for k, rep in enumerate(source_replicas)
            if rep.get("shrink_to") is not None and any(same(rep["shrink_to"], f) for f in targets)]


def continue_batch(out, device, log_every, keep_checkpoint=False):
    """Run the batch whose checkpoint is at <out>.ckpt.pt, with the cfg and replicas stored in it."""
    ck = torch.load(out + ".ckpt.pt", weights_only=False)
    cfg, replicas = ck["cfg"], ck["replicas"]
    del ck
    print(f"{len(replicas)} copies, {cfg['train_keep']} training pairs held, to step {cfg['steps']}", flush=True)
    return train_batch(cfg, replicas, out, device=device, log_every=log_every, resume=True,
                       keep_checkpoint=keep_checkpoint)


def is_complete(path):
    return os.path.exists(path + ".json") and json.load(open(path + ".json")).get("complete")


def run_new(p, width, from_frac, masks, inits, targets, at, steps, out_dir, tag, device="auto", log_every=500,
            dtype="float32", wd=WD):
    targets = sorted(targets, reverse=True)
    assert all(f < from_frac for f in targets), "every target fraction must be below --from_frac"
    out = f"{out_dir}/p{p}_w{width}_from{from_frac:.4f}" + ("" if wd == WD else f"_wd{wd:g}") + tag
    if is_complete(out):
        print(f"already complete: {out}")
        return out
    base_out = out + "_base"
    shared = dict(p=p, width=width, frac=from_frac, betas=[0.9, 0.98], init_scale=1.0, loss="margin", dtype=dtype)
    if not os.path.exists(out + ".ckpt.pt"):
        # Stage 1: the base networks alone, to the cut step. keep_checkpoint leaves their full state on disk.
        base_reps = [dict(init_seed=i, mask_seed=m, lr=LR, wd=wd, eps=EPS) for m in masks for i in inits]
        if not (is_complete(base_out) and os.path.exists(base_out + ".ckpt.pt")):
            train_batch(dict(shared, steps=at, experiment="shrink_base"), base_reps, base_out, device=device,
                        log_every=log_every, resume=True, keep_checkpoint=True)
        ck = torch.load(base_out + ".ckpt.pt", weights_only=False)
        assert ck["step"] == at and ck["replicas"] == base_reps
        picks = cut_picks(base_reps, p, targets, at)
        cfg = dict(shared, steps=steps, experiment="shrink", n_masks=len(masks), n_inits=len(inits), shrink_at=at,
                   shrink_to=targets, train_keep=max(rep["shrink_keep"] for _, rep in picks),
                   source=os.path.basename(base_out))
        build_checkpoint(ck, picks, cfg, out)
        del ck
    continue_batch(out, device, log_every)
    return out


def run_more(source, targets, steps, out_dir, tag, device="auto", log_every=500, keep_checkpoint=False):
    out = f"{out_dir}/{os.path.basename(source)}{tag}"
    assert os.path.abspath(out) != os.path.abspath(source), "give --tag or another --out: this would overwrite the source"
    if is_complete(out):
        print(f"already complete: {out}")
        return out
    if not os.path.exists(out + ".ckpt.pt"):
        ck = torch.load(source + ".ckpt.pt", weights_only=False)
        picks = more_picks(ck["replicas"], targets)
        assert picks, "the source batch has no copies at these fractions"
        assert all(rep["shrink_at"] < ck["step"] for _, rep in picks), "the source checkpoint is from before the cut"
        cfg = dict(ck["cfg"], steps=steps, shrink_to=sorted({rep["shrink_to"] for _, rep in picks}, reverse=True),
                   train_keep=max(rep["shrink_keep"] for _, rep in picks), source=os.path.basename(source),
                   source_step=ck["step"])
        build_checkpoint(ck, picks, cfg, out)
        del ck
    continue_batch(out, device, log_every, keep_checkpoint)
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    new = sub.add_parser("new", help="train base networks, cut them, keep training")
    new.add_argument("--p", type=int, required=True)
    new.add_argument("--width", type=int, default=512, help="hidden units; 0 = proportional to p (512 at p = 97)")
    new.add_argument("--from_frac", type=float, required=True, help="train fraction before the cut")
    new.add_argument("--masks", type=int, nargs="+", required=True, help="mask seeds")
    new.add_argument("--inits", type=int, nargs="+", default=[0], help="init seeds; one base network per (mask, init)")
    new.add_argument("--wd", type=float, default=WD, help="weight decay, before and after the cut")
    new.add_argument("--at", type=int, default=50_000, help="step of the cut (after every base network has grokked)")
    more = sub.add_parser("more", help="continue cut copies of an unfinished shrink.py batch")
    more.add_argument("--source", required=True, help="the batch without its extension (reads .ckpt.pt)")
    for s in (new, more):
        s.add_argument("--to", type=float, nargs="+", required=True, help="train fractions after the cut")
        s.add_argument("--steps", type=int, required=True, help="last step, counted from step 0 of the base run")
        s.add_argument("--out", default="runs/shrink_fork")
        s.add_argument("--tag", default="", help="added to the output name")
        s.add_argument("--log_every", type=int, default=500)
        s.add_argument("--device", default="auto")
    a = ap.parse_args()
    if a.command == "new":
        out = run_new(a.p, a.width or scaled_width(a.p), a.from_frac, a.masks, a.inits, a.to, a.at, a.steps,
                      a.out, a.tag, a.device, a.log_every, wd=a.wd)
    else:
        out = run_more(a.source, a.to, a.steps, a.out, a.tag, a.device, a.log_every)
    print(f"done: {out}")


if __name__ == "__main__":
    main()
