"""Train a batch of replicas full-batch and log what step 1 (the numerics audit) needs.

A "replica" is one (init seed, mask seed, lr, weight decay, eps[, ulp flip]) combination. All replicas
in one call share p, width, frac, the loss kind and the parameter dtype, and are trained together.

Logged every `log_every` steps, one value per replica:
  train/test accuracy and loss (loss always reported as float64 cross-entropy where the device has
  float64, so the loss kinds are comparable); train margins (min, 10th percentile, median, max);
  deg_frac = share of train examples with margin > 13 (float32 ce gradient off by > ~3%);
  collapse_frac / collapse64_frac = share whose float32 / float64 softmax_y is exactly 1.0;
  L2 and L-infinity norms of each weight matrix.
Logs are written to disk every `save_every` steps as well as at the end, so a crash keeps what ran.

Optional per-replica perturbations ("forks"), keys in a replica's dict:
  ulp_at, ulp_seed     after `ulp_at` optimizer steps, move one W_in entry up by one float step
  noise_at, noise_seed, noise_sigma
                       after `noise_at` steps, add Gaussian noise of relative size noise_sigma to every weight
  swap_at, swap_seed[, swap_n]
                       after `swap_at` steps, swap swap_n (default 1) training pairs with test pairs
  drop_at, drop_pairs  after `drop_at` steps, leave the training pairs drop_pairs = [[a, b], ...] out of
                       the training loss (weight 0). The test set is unchanged, so every copy is scored
                       on the same test pairs. Train-set logs (accuracy, margins) still include them.
  shrink_at, shrink_keep
                       after `shrink_at` steps, keep only the first shrink_keep training pairs in the loss
                       (weight 0 for the rest). Masks are nested (see data.py), so with
                       shrink_keep = int(f * p * p) the run continues on exactly the training set its mask
                       would have at the smaller fraction f. The test set is unchanged.
  base                 index of the unperturbed twin in the same batch (same mask, init, settings).
                       Just before the perturbation, the largest difference between the two is
                       recorded in meta["fork_check"]. It was exactly 0 in every batch at width 512. It is
                       not guaranteed: at p = 197 and width 1,040 on an L40S, replicas with the same seeds
                       matched exactly only when their batch positions were a multiple of 4 apart, and the
                       others had drifted apart by step 50,000. Check the recorded value before calling a
                       copy "identical until the perturbation".

Optional start from saved weights, key in a replica's dict:
  start_from = [path, k]
                       begin from network k of a saved <...>.final.pt instead of a fresh init. Only the
                       weights are in that file, so Adam's two moment estimates start from zero. They are
                       running averages over about the last 10 and 50 steps, so after a few hundred steps
                       they are what they would have been anyway; the first few steps are a small kick.

Optional minibatches, key in a replica's dict:
  batch                number of training pairs in each step's loss. Every step draws a fresh random subset
                       of that size (see minibatch_weights). Replicas without the key stay full-batch. The
                       forward pass still covers every training pair and the ones left out get weight 0:
                       wasteful, but it keeps replicas with different batch sizes in one batch.
                       cfg["batch_seed"] (default 0) seeds the draws. Not combined with drop_at / shrink_at.

Optional weight snapshots (`snapshot_steps`): the weights of every replica at those steps (before that
step's update, i.e. after that many updates), saved as float16 to <out_path>.snaps.pt; with
`snapshot_replicas`, only those replicas (in that order).

Optional early stop (`stop_rule`): a batch ends before the step budget once every replica has kept test
accuracy >= threshold for `patience` steps. Only whole batches stop, so no replica's run is cut short
before it has grokked and held it.

Optional checkpoints (`resume=True`): every `save_every` steps the weights, the optimizer's moments, the
logs so far and the early-stop counters go to <out_path>.ckpt.pt. A later call with the same arguments
starts from that file instead of from step 0, and continues exactly as the uninterrupted run would have
(tests/test_train.py checks the logs are identical). This is for runs longer than a cluster job may last.
The file is deleted when the batch completes. With forks, the checkpoint also holds the training set as the
forks have left it (swapped pairs, loss weights). With `keep_checkpoint=True` one more is written at the
last step and kept.
"""
import json
import os
import platform
import time

import numpy as np
import torch

from .data import batched_split, swap_pair
from .losses import DEGRADED_MARGIN, collapse_fraction, margins, per_example_ce, training_loss
from .model import BatchedMLP
from .optim import BatchedAdamW, BatchedSGD


def pick_device(name: str = "auto"):
    """auto = CUDA if present, else CPU. MPS is only used when asked for explicitly: it has no
    float64 and its scatter-add backward is not deterministic.
    A cluster job that was given a GPU never falls back to the CPU: that is an error. (It happened once:
    CUDA failed to start on one node, and a p = 401 batch quietly began training on the CPU.)"""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if os.environ.get("SLURM_JOB_GPUS") or os.environ.get("SLURM_GPUS_ON_NODE"):
        raise RuntimeError("this job was given a GPU, but PyTorch cannot use it (CUDA did not start). "
                           "Not falling back to the CPU; pass --device cpu if that is what you want.")
    return torch.device("cpu")


def make_deterministic(device):
    """Ask PyTorch for bit-reproducible kernels and plain float32 matmuls (no TF32)."""
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    # MPS lacks deterministic versions of some kernels; there we only warn.
    torch.use_deterministic_algorithms(True, warn_only=(device.type == "mps"))


class GrokStopper:
    """Tracks, per replica, the step since which test accuracy has stayed >= threshold (at every log).

    update() returns True once all replicas have stayed above threshold for at least `patience` steps.
    A replica that drops below threshold starts its count again."""

    def __init__(self, n_replicas: int, threshold: float, patience: int):
        self.threshold, self.patience = threshold, patience
        self.since = np.full(n_replicas, -1)          # -1 = currently below threshold

    def update(self, step: int, test_acc) -> bool:
        above = np.asarray(test_acc) >= self.threshold
        self.since = np.where(above, np.where(self.since < 0, step, self.since), -1)
        return bool(above.all() and (step - self.since).min() >= self.patience)


@torch.no_grad()
def apply_events(step, model, D, replicas, fork_check):
    for r, rep in enumerate(replicas):
        ulp, swap, noise = rep.get("ulp_at") == step, rep.get("swap_at") == step, rep.get("noise_at") == step
        drop, shrink = rep.get("drop_at") == step, rep.get("shrink_at") == step
        if not (ulp or swap or noise or drop or shrink):
            continue
        if "base" in rep:
            b = rep["base"]
            diff = max((model.W_in[r] - model.W_in[b]).abs().max().item(),
                       (model.W_out[r] - model.W_out[b]).abs().max().item())
            fork_check.append(dict(replica=r, base=b, step=step, max_abs_diff_before=diff))
        if ulp:
            model.nudge(r, rep["ulp_seed"])
        if noise:
            model.jitter(r, rep["noise_seed"], rep["noise_sigma"])
        if swap:
            swap_pair(D, r, rep["swap_seed"], rep.get("swap_n", 1))
        if drop:
            for a, b in rep["drop_pairs"]:
                hit = ((D["a_tr"][r] == a) & (D["b_tr"][r] == b)).nonzero().flatten()
                assert len(hit) == 1, f"pair ({a}, {b}) is not in replica {r}'s training set"
                D["w_tr"][r, hit] = 0
        if shrink:
            D["w_tr"][r, rep["shrink_keep"]:] = 0


@torch.no_grad()
def load_start_weights(model, replicas):
    """Replicas with start_from = [path, k] get the weights of network k in the saved file `path`."""
    files = {}
    for r, rep in enumerate(replicas):
        if "start_from" not in rep:
            continue
        path, k = rep["start_from"]
        if path not in files:
            files[path] = torch.load(path, map_location="cpu")
        for name in ("W_in", "W_out"):
            W, saved = getattr(model, name), files[path][name][k]
            assert saved.shape == W[r].shape, (f"{path} holds {name} of shape {tuple(saved.shape)}, "
                                               f"this batch needs {tuple(W[r].shape)}")
            W[r] = saved.to(dtype=W.dtype, device=W.device)


def minibatch_weights(sizes, n_train: int, seed: int, step: int, dtype=torch.float32):
    """Loss weights [R, n_train] for one step: replica r gets 1 on sizes[r] training pairs drawn at random
    (no pair twice within a step, a fresh draw every step) and 0 on all the others.

    How: give every pair a random score, rank the scores within each replica, keep the sizes[r] lowest ranks.
    The scores depend only on (seed, step), so a resumed batch draws exactly what the uninterrupted batch
    would have drawn. sizes: LongTensor [R] on the training device."""
    g = torch.Generator(device=sizes.device).manual_seed(seed * 1_000_003 + step)
    scores = torch.rand(len(sizes), n_train, generator=g, device=sizes.device)
    rank = scores.argsort(dim=1, stable=True).argsort(dim=1)      # rank[r, i] = position of pair i among replica r's scores
    return (rank < sizes[:, None]).to(dtype)


EVAL_ELEMENTS = 2 ** 30      # largest hidden-activation tensor evaluate() builds at once (4 GB in float32)


@torch.no_grad()
def test_accuracy_and_loss(model, D, hi):
    """Test accuracy and mean test loss per replica, shape [R] each.

    The test set is most of the p * p pairs, so at large p the hidden activations of all replicas on all
    test pairs do not fit on a GPU at once (p = 401, 16 replicas: 18 GB per tensor, and three are alive at
    the peak). When that tensor would exceed EVAL_ELEMENTS numbers, the test pairs go through in slices
    and the per-pair results are added up. Smaller batches take one slice, as before."""
    R, n = D["y_te"].shape
    chunk = max(1, EVAL_ELEMENTS // (R * model.width))        # test pairs per slice
    correct = torch.zeros(R, dtype=torch.long, device=D["y_te"].device)
    loss = torch.zeros(R, dtype=hi, device=D["y_te"].device)
    for i in range(0, n, chunk):
        y = D["y_te"][:, i:i + chunk]
        logits = model(D["a_te"][:, i:i + chunk], D["b_te"][:, i:i + chunk])
        correct += (logits.argmax(-1) == y).sum(-1)
        loss += per_example_ce(logits.to(hi), y).sum(-1)
    return correct.float() / n, loss / n


@torch.no_grad()
def evaluate(model, D):
    tr_logits = model(D["a_tr"], D["b_tr"])
    has64 = tr_logits.device.type != "mps"
    hi = torch.float64 if has64 else torch.float32
    test_acc, test_loss = test_accuracy_and_loss(model, D, hi)
    m = margins(tr_logits.to(hi), D["y_tr"])                       # [R, n_train]
    q = torch.quantile(m, torch.tensor([0.1, 0.5], dtype=m.dtype, device=m.device), dim=-1)
    out = {
        "train_acc": (tr_logits.argmax(-1) == D["y_tr"]).float().mean(-1),
        "test_acc": test_acc,
        "train_loss": per_example_ce(tr_logits.to(hi), D["y_tr"]).mean(-1),
        "test_loss": test_loss,
        "margin_min": m.min(-1).values,
        "margin_p10": q[0],
        "margin_med": q[1],
        "margin_max": m.max(-1).values,
        "deg_frac": (m > DEGRADED_MARGIN).float().mean(-1),
        "collapse_frac": collapse_fraction(tr_logits, D["y_tr"], torch.float32),
    }
    if has64:
        out["collapse64_frac"] = collapse_fraction(tr_logits, D["y_tr"], torch.float64)
    for name, W in (("in", model.W_in), ("out", model.W_out)):
        flat = W.reshape(W.shape[0], -1)
        out[f"l2_{name}"] = flat.norm(dim=-1)
        out[f"linf_{name}"] = flat.abs().max(-1).values
    return {k: v.cpu().double().numpy() for k, v in out.items()}


def _save(out_path, steps_logged, logs, meta, model=None, snaps=None):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    # Written under a temporary name and then renamed, so a job killed mid-save leaves the old file intact.
    np.savez_compressed(out_path + ".tmp.npz", step=np.array(steps_logged),
                        **{k: np.stack(v) for k, v in logs.items()})
    os.replace(out_path + ".tmp.npz", out_path + ".npz")
    with open(out_path + ".tmp.json", "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(out_path + ".tmp.json", out_path + ".json")
    if model is not None:
        torch.save({"W_in": model.W_in.detach().cpu(), "W_out": model.W_out.detach().cpu()},
                   out_path + ".final.pt")
    if snaps and snaps["step"]:
        torch.save({"step": snaps["step"], "W_in": torch.stack(snaps["W_in"]), "W_out": torch.stack(snaps["W_out"])},
                   out_path + ".snaps.pt")


FORK_KEYS = ("ulp_at", "noise_at", "swap_at", "drop_at", "shrink_at")


def _save_checkpoint(out_path, step, model, opt, steps_logged, logs, meta, snaps, stopper, D=None):
    """Everything needed to continue from `step` (= number of updates done so far). D: the training and
    test pairs, saved only when forks may have changed them."""
    state = {"step": step, "cfg": meta["cfg"], "replicas": meta["replicas"],
             "W_in": model.W_in.detach().cpu(), "W_out": model.W_out.detach().cpu(), "opt": opt.state_dict(),
             "steps_logged": steps_logged, "logs": {k: np.stack(v) for k, v in logs.items()},
             "snaps": snaps, "since": None if stopper is None else stopper.since,
             "seconds": meta["seconds"], "nonfinite": meta["nonfinite_loss_at_log_step"],
             "resumed_at": meta["resumed_at"], "fork_check": meta["fork_check"],
             "D": None if D is None else {k: v.cpu() for k, v in D.items()}}
    torch.save(state, out_path + ".ckpt.tmp")
    os.replace(out_path + ".ckpt.tmp", out_path + ".ckpt.pt")


def _load_checkpoint(out_path, cfg, replicas, model, opt, stopper):
    """Put a checkpoint's state back into model / opt / stopper; returns the rest (step, logs, snapshots)."""
    ck = torch.load(out_path + ".ckpt.pt", weights_only=False)
    assert ck["cfg"] == cfg and ck["replicas"] == replicas, "checkpoint is from a different batch"
    with torch.no_grad():
        model.W_in.copy_(ck["W_in"])
        model.W_out.copy_(ck["W_out"])
    opt.load_state_dict(ck["opt"])
    if stopper is not None:
        stopper.since = ck["since"]
    return ck


def train_batch(cfg: dict, replicas: list, out_path: str, device="auto", log_every=100,
                save_every=10_000, verbose=True, stop_rule=None, snapshot_steps=None, snapshot_replicas=None,
                resume=False, keep_checkpoint=False):
    """cfg: shared settings {p, width, frac, steps, loss, dtype, betas, init_scale}; optionally
    activation ("relu" default, or "quad") and optimizer ("adamw" default, or "sgd" with cfg["momentum"]).
    replicas: list of dicts {init_seed, mask_seed, lr, wd, eps[, ulp_flip, start_from, batch, fork keys]}.
    stop_rule: None, or {"threshold": 0.95, "patience": 5000} to end the batch early (see GrokStopper).
    snapshot_steps: None, or steps at which to keep every replica's weights (float16, <out_path>.snaps.pt).
    snapshot_replicas: None (all), or the replica indices to keep in those snapshots.
    resume: keep a checkpoint every save_every steps and start from it if one is there (see the top of this file).
    keep_checkpoint: also write a checkpoint at the last step and leave it there, so that another batch can
        start from the full state (weights and Adam's moments) of this one (shrink_fork.py does).
    Saves <out_path>.npz (logs, shape [n_logs, R]), <out_path>.json (cfg, replicas, environment) and
    <out_path>.final.pt (final weights)."""
    device = pick_device(device)
    make_deterministic(device)
    dtype = {"float32": torch.float32, "float64": torch.float64}[cfg["dtype"]]
    if device.type == "mps" and (cfg["loss"] == "ce64" or dtype == torch.float64):
        raise ValueError("MPS has no float64: run ce64 / float64 configs on CPU or CUDA")

    D = batched_split(cfg["p"], cfg["frac"], [r["mask_seed"] for r in replicas], device)
    if any(r.get("drop_at") is not None or r.get("shrink_at") is not None for r in replicas):
        D["w_tr"] = torch.ones(D["y_tr"].shape, dtype=dtype, device=device)   # 1 = pair is trained on
    model = BatchedMLP(cfg["p"], cfg["width"], [r["init_seed"] for r in replicas],
                       cfg.get("init_scale", 1.0), dtype,
                       ulp_flips=[r.get("ulp_flip") for r in replicas],
                       activation=cfg.get("activation", "relu")).to(device)
    load_start_weights(model, replicas)
    n_train = D["y_tr"].shape[1]
    batch_sizes = None                           # stays None unless some replica trains on minibatches
    if any("batch" in r for r in replicas):
        assert "w_tr" not in D, "minibatches are not combined with drop_at / shrink_at"
        batch_sizes = torch.tensor([r.get("batch", n_train) for r in replicas], device=device)
        assert ((batch_sizes >= 1) & (batch_sizes <= n_train)).all(), "batch must be between 1 and the training set size"
    if cfg.get("optimizer", "adamw") == "adamw":
        opt = BatchedAdamW(model.parameters(),
                           lr=[r["lr"] for r in replicas], weight_decay=[r["wd"] for r in replicas],
                           eps=[r["eps"] for r in replicas], betas=tuple(cfg.get("betas", (0.9, 0.98))))
    elif cfg["optimizer"] == "sgd":                # momentum SGD with an L2 penalty (eps and betas unused)
        opt = BatchedSGD(model.parameters(), lr=[r["lr"] for r in replicas],
                         weight_decay=[r["wd"] for r in replicas], momentum=cfg.get("momentum", 0.9))
    else:
        raise ValueError(f"unknown optimizer {cfg['optimizer']!r}")

    meta = {
        "cfg": cfg, "replicas": replicas, "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "torch": torch.__version__, "threads": torch.get_num_threads(),
        "tf32": bool(device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32),
        "seconds": None, "nonfinite_loss_at_log_step": None, "complete": False,
        "stop_rule": stop_rule, "stopped_early_at": None, "fork_check": [],
        "resumed_at": [],                        # steps at which a later job picked this batch up again
    }
    stopper = GrokStopper(len(replicas), **stop_rule) if stop_rule else None
    logs, steps_logged = {}, []
    snaps = {"step": [], "W_in": [], "W_out": []}
    snapshot_steps = set(snapshot_steps or [])
    keep = slice(None) if snapshot_replicas is None else torch.tensor(snapshot_replicas)
    meta["snapshot_replicas"] = snapshot_replicas
    start, t_before = 0, 0.0                     # first step of this call; seconds spent in earlier calls
    has_forks = any(k in r for r in replicas for k in FORK_KEYS)
    if resume:
        if os.path.exists(out_path + ".ckpt.pt"):
            ck = _load_checkpoint(out_path, cfg, replicas, model, opt, stopper)
            # Checkpoints written before forks could be resumed have no "D" or "fork_check" entry. That is
            # fine for a batch without forks (its training set never changes), and an error for one with.
            assert "D" in ck or not has_forks, "this checkpoint predates fork support and cannot resume a batch with forks"
            if ck.get("D") is not None:            # the training set as the forks so far have left it
                D.update({k: v.to(device) for k, v in ck["D"].items()})
            meta["fork_check"] = ck.get("fork_check", meta["fork_check"])
            start, snaps, t_before = ck["step"], ck["snaps"], ck["seconds"]
            steps_logged, logs = list(ck["steps_logged"]), {k: list(v) for k, v in ck["logs"].items()}
            meta["nonfinite_loss_at_log_step"] = ck["nonfinite"]
            meta["resumed_at"] = ck["resumed_at"] + [start]
            if verbose:
                print(f"resuming from step {start}", flush=True)
    t0 = time.time()
    for step in range(start, cfg["steps"] + 1):
        is_last = step == cfg["steps"]
        # The step a checkpoint was written at was snapshotted and logged before the write: only train from it.
        fresh = not (resume and step == start and start > 0)
        if step in snapshot_steps and fresh:
            snaps["step"].append(step)
            snaps["W_in"].append(model.W_in.detach().to("cpu", torch.float16)[keep])
            snaps["W_out"].append(model.W_out.detach().to("cpu", torch.float16)[keep])
        if (step % log_every == 0 or is_last) and fresh:
            row = evaluate(model, D)
            for k, v in row.items():
                logs.setdefault(k, []).append(v)
            steps_logged.append(step)
            if meta["nonfinite_loss_at_log_step"] is None and not np.isfinite(row["train_loss"]).all():
                meta["nonfinite_loss_at_log_step"] = step
            if verbose and step % (log_every * 50) == 0:
                te = row["test_acc"]
                print(f"step {step:>7}  test_acc min/med/max {te.min():.3f}/{np.median(te):.3f}/{te.max():.3f}"
                      f"  collapse med {np.median(row['collapse_frac']):.3f}  {time.time() - t0:.0f}s", flush=True)
            if stopper is not None and stopper.update(step, row["test_acc"]) and not is_last:
                meta["stopped_early_at"] = step
                break
            if step > 0 and step % save_every == 0 and not is_last:
                meta["seconds"] = round(t_before + time.time() - t0, 1)
                _save(out_path, steps_logged, logs, meta)
                if resume:
                    _save_checkpoint(out_path, step, model, opt, steps_logged, logs, meta, snaps, stopper,
                                     D if has_forks else None)
        if is_last:
            break
        apply_events(step, model, D, replicas, meta["fork_check"])
        opt.zero_grad()
        w = D.get("w_tr")                        # None = plain mean over every training pair
        if batch_sizes is not None:
            w = minibatch_weights(batch_sizes, n_train, cfg.get("batch_seed", 0), step, dtype)
        loss = training_loss(cfg["loss"], model(D["a_tr"], D["b_tr"]), D["y_tr"], w)   # [R]
        loss.sum().backward()
        opt.step()

    meta["seconds"], meta["complete"] = round(t_before + time.time() - t0, 1), True
    _save(out_path, steps_logged, logs, meta, model, snaps)
    if keep_checkpoint:
        _save_checkpoint(out_path, step, model, opt, steps_logged, logs, meta, snaps, stopper,
                         D if has_forks else None)
    elif resume and os.path.exists(out_path + ".ckpt.pt"):
        os.remove(out_path + ".ckpt.pt")
    return meta
