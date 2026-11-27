"""Step 5 follow-up: can a stuck network be unstuck?

Just below the boundary a network trained from scratch stops at a partial test accuracy and stays there
(analyze_long.py). A network that grokked on more data and was then cut down to the same training pairs
keeps generalizing, and it has a lower training loss and smaller weights (analyze_shrink_weights.py). So
the stuck network is not at the best point of its own objective. What keeps it there?

This driver takes the stuck networks saved at the end of a long run and trains each one further, on the
same training pairs, once per "condition". A condition changes one thing about the optimizer:

  control      nothing (same settings as the long run)
  lr           larger learning rate
  wd           smaller or larger weight decay
  eps          Adam's eps. Each Adam step is lr * m / (sqrt(v) + eps): while a weight's gradient is well
               above eps the step size does not depend on how big the gradient is; below eps the step
               shrinks with it. The stuck networks have gradients around that size, so eps may matter.
  batch        minibatches (a random 1/4 or 1/16 of the training pairs per step) instead of full batch
  noise        one random kick to every weight at the start (3%, 10%, 30% of a typical weight)
  bound only, strength only
               weight decay and eps changed together, so that only one of the two things weight decay
               does to AdamW's fixed points changes (see CONDITIONS below and analyze_stationary.py)

Reading the outcome: a condition that lifts test accuracy to 0.95 shows the boundary for "finding" the
solution depends on that optimizer setting. A kick the network recovers from, back to the accuracy it had,
shows the stuck state attracts nearby networks rather than being a knife edge.

Starting point. Only the weights of the stuck networks were saved, not Adam's two moment estimates, so
those start from zero here. They average over the last ~10 and ~50 steps, so this is a small disturbance
at the start, and the control shows how much it does. Step 0 of the log is the saved network itself:
its test accuracy must equal the last log of the long run (analyze_unstick.py checks this).

Second stage. A condition that lifts test accuracy has changed the objective (another weight decay, say), so
the next question is whether the network keeps what it gained once the setting goes back. For that the
source can be a finished batch of this driver: --from_condition picks the networks that ran under those
conditions there, and they are continued from where that batch left them.

  python unstick.py --source ../runs/long/p97_w512_f0.1993 --nets 0 1 4 5 8 9 12 13
  python unstick.py --source runs/long/p97_w512_f0.1993 --nets 0 1 --steps 0 --device cpu     # check the loading only
  python unstick.py --source ../runs/unstick/p97_w512_f0.1993_unstick --from_condition "wd 0.3" "wd 3" \
                    --conditions control --tag _back                                          # second stage
"""
import argparse
import json
import os

from grokpred.train import train_batch
from scaling import EPS, LR, WD

# name -> what differs from the long run. batch_frac and noise_sigma are turned into replica keys below.
CONDITIONS = {
    "control": {},
    "lr x3": dict(lr=3e-3),
    "lr x10": dict(lr=1e-2),
    "wd 0.3": dict(wd=0.3),
    "wd 3": dict(wd=3.0),
    "eps 1e-10": dict(eps=1e-10),
    "eps 1e-6": dict(eps=1e-6),
    "batch 1/4": dict(batch_frac=1 / 4),
    "batch 1/16": dict(batch_frac=1 / 16),
    "noise 3%": dict(noise_sigma=0.03),
    "noise 10%": dict(noise_sigma=0.10),
    "noise 30%": dict(noise_sigma=0.30),
    # Second batch, after the first showed that weight decay is the setting that matters: more values of it.
    "wd 0.1": dict(wd=0.1),
    "wd 0.2": dict(wd=0.2),
    "wd 0.5": dict(wd=0.5),
    "wd 0.7": dict(wd=0.7),
    "wd 2": dict(wd=2.0),
    # Third batch. Lower weight decay does two things to the penalty AdamW's fixed points belong to (see
    # analyze_stationary.py): it weakens it everywhere (its size near zero is eps * wd), and it moves the
    # bound on a single weight, 1 / wd, outward. These two change one of them at a time:
    "bound only": dict(wd=0.3, eps=1e-8 / 0.3),      # bound at 3.3 as for wd 0.3; eps * wd as in the long run
    "strength only": dict(eps=0.3e-8),               # bound at 1 as in the long run; eps * wd as for wd 0.3
}
FIRST_BATCH = list(CONDITIONS)[:12]          # what runs when --conditions is not given


def start_points(source_replicas, nets, from_condition):
    """Which networks of the source file to continue: [(position in the file, network number, first-stage
    condition or None), ...]. In a long run position and network number are the same. In a batch of this
    driver, position = replica and network number = the long-run network it descends from."""
    if from_condition is None:
        return [(k, source_replicas[k].get("net", k), None) for k in nets]
    return [(k, r["net"], r["condition"]) for k, r in enumerate(source_replicas)
            if r.get("condition") in from_condition and (nets is None or r["net"] in nets)]


def replicas_for(source, source_replicas, points, n_train, conditions):
    """One replica per (network, condition), network by network. Every network keeps the mask seed it had
    in the source, so it trains on exactly the pairs it was stuck on. "control" is the long runs' setting
    (scaling.py: lr 1e-3, weight decay 1, eps 1e-8, full batch)."""
    reps = []
    for k, net, came_from in points:
        for name in conditions:
            change = dict(CONDITIONS[name])
            rep = dict(init_seed=source_replicas[k]["init_seed"], mask_seed=source_replicas[k]["mask_seed"],
                       lr=LR, wd=WD, eps=EPS, start_from=[source + ".final.pt", k], net=net, condition=name)
            if came_from is not None:
                rep["came_from"] = came_from         # second stage: the condition this network ran under before
            if "batch_frac" in change:
                rep["batch"] = max(1, round(change.pop("batch_frac") * n_train))
            if "noise_sigma" in change:
                rep.update(noise_at=0, noise_seed=1000 + net, noise_sigma=change.pop("noise_sigma"))
            rep.update(change)                       # what is left is lr / wd / eps
            reps.append(rep)
    return reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True,
                    help="a finished long run (or batch of this driver) without its extension, "
                         "e.g. ../runs/long/p97_w512_f0.1993 (reads .json and .final.pt)")
    ap.add_argument("--nets", type=int, nargs="+", default=None, help="which of the long run's networks to continue")
    ap.add_argument("--from_condition", nargs="+", default=None,
                    help="second stage: continue the networks that ran under these conditions in the source batch")
    ap.add_argument("--conditions", nargs="+", default=FIRST_BATCH, choices=list(CONDITIONS))
    ap.add_argument("--steps", type=int, default=500_000)
    ap.add_argument("--snaps", type=int, nargs="*", default=[], help="steps at which to save every network's weights")
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/unstick")
    ap.add_argument("--tag", default="", help="added to the output name, to keep a second batch apart from the first")
    a = ap.parse_args()

    src = json.load(open(a.source + ".json"))
    assert src["complete"], "the source run has not finished"
    c = src["cfg"]
    n_train = int(c["frac"] * c["p"] * c["p"])
    # Same model, loss and training pairs as the long run; only the step budget and the conditions are new.
    cfg = dict(p=c["p"], width=c["width"], frac=c["frac"], steps=a.steps, betas=c["betas"],
               init_scale=c.get("init_scale", 1.0), loss=c["loss"], dtype=c["dtype"],
               experiment="unstick", source_steps=c["steps"], conditions=a.conditions, nets=a.nets, batch_seed=0)
    name = os.path.basename(a.source)
    if a.from_condition is None:
        assert a.nets, "--nets is needed when the source is a long run"
    else:                                            # second stage: say where it came from, under a name of its own
        assert a.tag, "give a second-stage batch a --tag, or it would take the name of the first stage"
        cfg.update(source=name, from_condition=a.from_condition)
    out = f"{a.out}/{name.split('_unstick')[0]}_unstick{a.tag}"
    if os.path.exists(out + ".json") and json.load(open(out + ".json")).get("complete"):
        print(f"already complete: {out}")            # a follow-on job submitted in case the first ran out of time
        return
    points = start_points(src["replicas"], a.nets, a.from_condition)
    reps = replicas_for(a.source, src["replicas"], points, n_train, a.conditions)
    print(f"{len(points)} networks x {len(a.conditions)} conditions = {len(reps)} replicas, {n_train} training pairs", flush=True)
    meta = train_batch(cfg, reps, out, device=a.device, log_every=a.log_every, snapshot_steps=a.snaps, resume=True)
    print(f"done: {out}  ({meta['seconds']} s on {meta['device']} {meta['device_name']})")


if __name__ == "__main__":
    main()
