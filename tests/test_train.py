"""Checks for the early-stop rule in grokpred/train.py."""
import json

import numpy as np
import pytest
import torch

from grokpred.train import GrokStopper, train_batch

torch.use_deterministic_algorithms(True)


def test_stopper_waits_for_every_replica_and_restarts_after_a_drop():
    s = GrokStopper(n_replicas=2, threshold=0.95, patience=300)
    # replica 0 is above from step 100; replica 1 only from step 200
    assert not s.update(0, [0.10, 0.10])
    assert not s.update(100, [0.96, 0.10])
    assert not s.update(200, [0.97, 0.99])
    assert not s.update(400, [0.97, 0.99])       # replica 1 has held for 200 < 300 steps
    assert s.update(500, [0.97, 0.99])           # both have held for >= 300 steps
    # a drop below threshold restarts that replica's count
    s = GrokStopper(n_replicas=1, threshold=0.95, patience=300)
    for step, acc in [(0, 0.96), (100, 0.96), (200, 0.50), (300, 0.96), (500, 0.96)]:
        assert not s.update(step, [acc])
    assert s.update(600, [0.96])


def test_train_batch_stops_early_and_records_it(tmp_path):
    # threshold 0 is met from step 0, so with patience 200 and logs every 100 steps the batch must
    # stop at step 200, save its logs, and say so in the metadata.
    cfg = dict(p=11, width=16, frac=0.5, steps=1000, loss="margin", dtype="float32", betas=[0.9, 0.98])
    reps = [dict(init_seed=s, mask_seed=s, lr=1e-3, wd=1.0, eps=1e-8) for s in range(2)]
    out = str(tmp_path / "run")
    meta = train_batch(cfg, reps, out, device="cpu", log_every=100, verbose=False,
                       stop_rule={"threshold": 0.0, "patience": 200})
    assert meta["stopped_early_at"] == 200 and meta["complete"]
    logs = np.load(out + ".npz")
    assert list(logs["step"]) == [0, 100, 200]
    assert json.load(open(out + ".json"))["stopped_early_at"] == 200


def test_train_batch_without_rule_runs_the_full_budget(tmp_path):
    cfg = dict(p=11, width=16, frac=0.5, steps=300, loss="margin", dtype="float32", betas=[0.9, 0.98])
    reps = [dict(init_seed=0, mask_seed=0, lr=1e-3, wd=1.0, eps=1e-8)]
    meta = train_batch(cfg, reps, str(tmp_path / "run"), device="cpu", log_every=100, verbose=False)
    assert meta["stopped_early_at"] is None
    assert list(np.load(str(tmp_path / "run.npz"))["step"]) == [0, 100, 200, 300]


def _fork_run(tmp_path, replicas, steps=30):
    cfg = dict(p=11, width=16, frac=0.5, steps=steps, loss="margin", dtype="float32", betas=[0.9, 0.98])
    out = str(tmp_path / "fork")
    meta = train_batch(cfg, replicas, out, device="cpu", log_every=10, verbose=False)
    return meta, torch.load(out + ".final.pt")


def test_forks_match_their_twin_until_the_perturbation(tmp_path):
    base = dict(init_seed=3, mask_seed=4, lr=1e-2, wd=1.0, eps=1e-8)
    reps = [base, dict(base, ulp_at=7, ulp_seed=11, base=0), dict(base, swap_at=12, swap_seed=5, base=0),
            dict(base, base=0)]                                    # an unperturbed copy
    meta, W = _fork_run(tmp_path, reps)
    assert [c["max_abs_diff_before"] for c in meta["fork_check"]] == [0.0, 0.0]
    assert [c["step"] for c in meta["fork_check"]] == [7, 12]
    assert torch.equal(W["W_in"][0], W["W_in"][3])                 # copy without perturbation stays identical
    assert not torch.equal(W["W_in"][0], W["W_in"][1])             # perturbed forks diverge
    assert not torch.equal(W["W_in"][0], W["W_in"][2])


def test_nudge_at_step_0_equals_ulp_flip_at_construction(tmp_path):
    base = dict(init_seed=1, mask_seed=2, lr=1e-2, wd=1.0, eps=1e-8)
    _, W = _fork_run(tmp_path, [dict(base, ulp_flip=99), dict(base, ulp_at=0, ulp_seed=99)])
    assert torch.equal(W["W_in"][0], W["W_in"][1]) and torch.equal(W["W_out"][0], W["W_out"][1])


def test_swap_pair_moves_exactly_one_pair():
    from grokpred.data import batched_split, swap_pair
    D = batched_split(11, 0.5, [0, 1])
    before = {k: v.clone() for k, v in D.items()}
    swap_pair(D, r=1, seed=3)
    for k in D:                                                     # replica 0 untouched
        assert torch.equal(D[k][0], before[k][0])
    pairs = lambda a, b: set(zip(a.tolist(), b.tolist()))
    tr0, tr1 = pairs(before["a_tr"][1], before["b_tr"][1]), pairs(D["a_tr"][1], D["b_tr"][1])
    te0, te1 = pairs(before["a_te"][1], before["b_te"][1]), pairs(D["a_te"][1], D["b_te"][1])
    assert len(tr1) == len(tr0) and len(tr0 - tr1) == 1 and len(tr1 - tr0) == 1
    assert tr0 | te0 == tr1 | te1 and not (tr1 & te1)
    assert torch.equal(D["y_tr"][1], (D["a_tr"][1] + D["b_tr"][1]) % 11)


def test_swap_pair_moves_exactly_n_pairs():
    from grokpred.data import batched_split, swap_pair
    D = batched_split(11, 0.5, [0])
    before = {k: v.clone() for k, v in D.items()}
    swap_pair(D, r=0, seed=7, n=5)
    tr0 = set(zip(before["a_tr"][0].tolist(), before["b_tr"][0].tolist()))
    tr1 = set(zip(D["a_tr"][0].tolist(), D["b_tr"][0].tolist()))
    assert len(tr1) == len(tr0) and len(tr0 - tr1) == 5


def test_noise_fork_starts_identical_and_moves_by_about_sigma(tmp_path):
    from grokpred.model import BatchedMLP
    m = BatchedMLP(11, 64, [0, 0])
    m.jitter(1, seed=3, sigma=1e-3)
    assert torch.equal(m.W_out.new_tensor(0.0) + m.W_in[0], BatchedMLP(11, 64, [0]).W_in[0])
    rel = (m.W_in[1] - m.W_in[0]).std() / m.W_in[0].std()
    assert 0.8e-3 < rel.item() < 1.2e-3


def _accelerator():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return None


@pytest.mark.skipif(_accelerator() is None, reason="no GPU (CUDA or MPS) here")
def test_all_fork_kinds_run_on_the_gpu(tmp_path):
    # Every perturbation must work when the weights live on a GPU (a CPU-only test missed a device bug).
    base = dict(init_seed=0, mask_seed=0, lr=1e-2, wd=1.0, eps=1e-8)
    reps = [base, dict(base, ulp_at=2, ulp_seed=1, base=0), dict(base, noise_at=2, noise_seed=2, noise_sigma=1e-3, base=0),
            dict(base, swap_at=2, swap_seed=3, swap_n=4, base=0), dict(base, drop_at=2, drop_pairs=[_a_train_pair()], base=0)]
    cfg = dict(p=11, width=16, frac=0.5, steps=6, loss="margin", dtype="float32", betas=[0.9, 0.98])
    meta = train_batch(cfg, reps, str(tmp_path / "gpu"), device=_accelerator(), log_every=2, verbose=False,
                       snapshot_steps=[0, 4])
    diffs = [c["max_abs_diff_before"] for c in meta["fork_check"]]
    assert len(diffs) == 4
    if _accelerator() == "cuda":
        assert diffs == [0.0] * 4                 # CUDA kernels here are deterministic
    else:
        assert max(diffs) < 1e-6                  # MPS scatter-add is not deterministic: rounding-level drift


def _a_train_pair(p=11, frac=0.5, mask_seed=0, k=0):
    from grokpred.data import split_indices
    tr, _ = split_indices(p, frac, mask_seed)
    return [int(tr[k] // p), int(tr[k] % p)]


def test_weighted_loss_with_one_zero_is_the_mean_over_the_rest():
    from grokpred.losses import training_loss
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 7, 5, generator=g, dtype=torch.float64)
    y = torch.randint(0, 5, (2, 7), generator=g)
    w = torch.ones(2, 7, dtype=torch.float64)
    w[1, 3] = 0
    keep = [i for i in range(7) if i != 3]
    for kind in ("ce", "margin"):
        full = training_loss(kind, logits, y, w)
        assert torch.allclose(full[0], training_loss(kind, logits[:1], y[:1])[0])
        assert torch.allclose(full[1], training_loss(kind, logits[1:, keep], y[1:, keep])[0])


def test_drop_fork_matches_base_until_the_drop_then_differs(tmp_path):
    base = dict(init_seed=0, mask_seed=0, lr=1e-2, wd=1.0, eps=1e-8)
    reps = [base, dict(base, drop_at=10, drop_pairs=[_a_train_pair()], base=0)]
    meta, final = _fork_run(tmp_path, reps)
    assert [c["max_abs_diff_before"] for c in meta["fork_check"]] == [0.0]
    assert not torch.equal(final["W_in"][0], final["W_in"][1])


def test_drop_of_a_pair_not_in_training_fails(tmp_path):
    from grokpred.data import split_indices
    _, te = split_indices(11, 0.5, 0)
    test_pair = [int(te[0] // 11), int(te[0] % 11)]
    base = dict(init_seed=0, mask_seed=0, lr=1e-2, wd=1.0, eps=1e-8)
    with pytest.raises(AssertionError, match="not in replica"):
        _fork_run(tmp_path, [base, dict(base, drop_at=0, drop_pairs=[test_pair], base=0)])


def test_snapshots_hold_the_weights_at_those_steps(tmp_path):
    cfg = dict(p=11, width=16, frac=0.5, steps=20, loss="margin", dtype="float32", betas=[0.9, 0.98])
    reps = [dict(init_seed=s, mask_seed=s, lr=1e-2, wd=1.0, eps=1e-8) for s in (0, 1)]
    train_batch(cfg, reps, str(tmp_path / "long"), device="cpu", log_every=5, verbose=False, snapshot_steps=[0, 7, 20])
    train_batch(dict(cfg, steps=7), reps, str(tmp_path / "short"), device="cpu", log_every=5, verbose=False)
    snaps = torch.load(str(tmp_path / "long") + ".snaps.pt")
    short = torch.load(str(tmp_path / "short") + ".final.pt")
    final = torch.load(str(tmp_path / "long") + ".final.pt")
    assert snaps["step"] == [0, 7, 20] and snaps["W_in"].shape == (3, 2, 22, 16)
    assert torch.equal(snaps["W_in"][1], short["W_in"].half()) and torch.equal(snaps["W_out"][1], short["W_out"].half())
    assert torch.equal(snaps["W_in"][2], final["W_in"].half())


def test_snapshots_can_keep_only_some_replicas(tmp_path):
    cfg = dict(p=11, width=16, frac=0.5, steps=6, loss="margin", dtype="float32", betas=[0.9, 0.98])
    reps = [dict(init_seed=s, mask_seed=0, lr=1e-2, wd=1.0, eps=1e-8) for s in (0, 1, 2)]
    train_batch(cfg, reps, str(tmp_path / "x"), device="cpu", log_every=3, verbose=False,
                snapshot_steps=[6], snapshot_replicas=[2])
    snaps, final = torch.load(str(tmp_path / "x") + ".snaps.pt"), torch.load(str(tmp_path / "x") + ".final.pt")
    assert snaps["W_in"].shape == (1, 1, 22, 16)
    assert torch.equal(snaps["W_in"][0, 0], final["W_in"][2].half())


def test_batched_sgd_matches_torch_sgd():
    # BatchedSGD (per-replica lr and weight decay) against torch.optim.SGD run on each replica alone.
    from grokpred.optim import BatchedSGD
    torch.manual_seed(0)
    W = torch.randn(3, 5, 4, dtype=torch.float64)
    target = torch.randn(3, 5, 4, dtype=torch.float64)
    lrs, wds = [0.1, 0.03, 0.3], [0.0, 0.1, 1.0]
    batched = torch.nn.Parameter(W.clone())
    opt = BatchedSGD([batched], lr=lrs, weight_decay=wds, momentum=0.9)
    singles = [torch.nn.Parameter(W[r].clone()) for r in range(3)]
    opts = [torch.optim.SGD([w], lr=lr, weight_decay=wd, momentum=0.9) for w, lr, wd in zip(singles, lrs, wds)]
    for _ in range(25):
        opt.zero_grad()
        ((batched - target) ** 2).sum().backward()
        opt.step()
        for r in range(3):
            opts[r].zero_grad()
            ((singles[r] - target[r]) ** 2).sum().backward()
            opts[r].step()
    for r in range(3):
        assert torch.isfinite(batched[r]).all() and torch.allclose(batched[r], singles[r], rtol=1e-12, atol=1e-14)


def test_quadratic_activation_and_sgd_run_end_to_end(tmp_path):
    cfg = dict(p=11, width=16, frac=0.5, steps=20, loss="margin", dtype="float32", betas=[0.9, 0.98],
               activation="quad", optimizer="sgd", momentum=0.9)
    reps = [dict(init_seed=s, mask_seed=s, lr=0.5, wd=1e-3, eps=1e-8) for s in range(2)]
    meta = train_batch(cfg, reps, str(tmp_path / "q"), device="cpu", log_every=10, verbose=False)
    logs = np.load(str(tmp_path / "q.npz"))
    assert meta["complete"] and np.isfinite(logs["train_loss"]).all()
    assert logs["train_loss"][-1].mean() < logs["train_loss"][0].mean()        # it learns something
    # the quadratic network really squares: hidden activations are >= 0 and symmetric in the sign of the weights
    from grokpred.model import BatchedMLP
    m = BatchedMLP(11, 8, [0], activation="quad")
    a = torch.zeros(1, 3, dtype=torch.long); b = torch.arange(3)[None]
    h1 = m.hidden(a, b)
    with torch.no_grad():
        m.W_in.mul_(-1)
    assert torch.equal(h1, m.hidden(a, b)) and (h1 >= 0).all()


def test_resume_continues_exactly_where_an_interrupted_batch_stopped(tmp_path, monkeypatch):
    # The same batch twice: once straight through, once killed at step 350 and started again. The second
    # run must pick up at the last checkpoint (step 300) and end with identical logs, weights and snapshots,
    # and with the early-stop count carried over (threshold 0 is met from step 0, so both stop at step 450).
    import grokpred.train as T
    cfg = dict(p=11, width=16, frac=0.5, steps=1000, loss="margin", dtype="float32", betas=[0.9, 0.98])
    reps = [dict(init_seed=s, mask_seed=s, lr=1e-3, wd=1.0, eps=1e-8) for s in range(3)]
    kw = dict(device="cpu", log_every=50, save_every=100, verbose=False, snapshot_steps=[150, 400],
              stop_rule={"threshold": 0.0, "patience": 450})
    a, b = str(tmp_path / "straight"), str(tmp_path / "resumed")
    meta_a = train_batch(cfg, reps, a, **kw)

    real_evaluate, n_logs = T.evaluate, {"n": 0}

    def evaluate_then_die(model, D):
        n_logs["n"] += 1
        if n_logs["n"] == 8:                     # logs are at steps 0, 50, ...: the 8th is step 350
            raise KeyboardInterrupt
        return real_evaluate(model, D)

    monkeypatch.setattr(T, "evaluate", evaluate_then_die)
    with pytest.raises(KeyboardInterrupt):
        train_batch(cfg, reps, b, resume=True, **kw)
    monkeypatch.setattr(T, "evaluate", real_evaluate)
    meta_b = train_batch(cfg, reps, b, resume=True, **kw)

    assert meta_b["resumed_at"] == [300] and meta_a["stopped_early_at"] == meta_b["stopped_early_at"] == 450
    A, B = np.load(a + ".npz"), np.load(b + ".npz")
    assert sorted(A.files) == sorted(B.files)
    for k in A.files:
        assert np.array_equal(A[k], B[k]), k
    for suffix in (".final.pt", ".snaps.pt"):
        X, Y = torch.load(a + suffix), torch.load(b + suffix)
        assert X.keys() == Y.keys()
        assert all(torch.equal(torch.as_tensor(X[k]), torch.as_tensor(Y[k])) for k in X), suffix
    assert not (tmp_path / "resumed.ckpt.pt").exists()        # removed once the batch is complete


def test_resume_reads_a_checkpoint_written_before_forks_were_saved(tmp_path, monkeypatch):
    # Older checkpoints have no "D" (the training set after forks) and no "fork_check" entry. A batch without
    # forks must still continue from one. (A long run on the cluster started under the older code and its
    # follow-on job, running the newer code, died with KeyError 'D'.)
    import grokpred.train as T
    cfg = dict(p=11, width=16, frac=0.5, steps=600, loss="margin", dtype="float32", betas=[0.9, 0.98])
    reps = [dict(init_seed=s, mask_seed=s, lr=1e-3, wd=1.0, eps=1e-8) for s in range(4)]
    kw = dict(device="cpu", log_every=50, save_every=100, verbose=False)
    a, b = str(tmp_path / "straight"), str(tmp_path / "resumed")
    train_batch(cfg, reps, a, **kw)

    real_evaluate, n_logs = T.evaluate, {"n": 0}

    def evaluate_then_die(model, D):
        n_logs["n"] += 1
        if n_logs["n"] == 8:                     # the 8th log is step 350; the last checkpoint is step 300
            raise KeyboardInterrupt
        return real_evaluate(model, D)

    monkeypatch.setattr(T, "evaluate", evaluate_then_die)
    with pytest.raises(KeyboardInterrupt):
        train_batch(cfg, reps, b, resume=True, **kw)
    monkeypatch.setattr(T, "evaluate", real_evaluate)
    ck = torch.load(b + ".ckpt.pt", weights_only=False)
    del ck["D"], ck["fork_check"]                # what the older code wrote
    torch.save(ck, b + ".ckpt.pt")
    meta_b = train_batch(cfg, reps, b, resume=True, **kw)

    assert meta_b["resumed_at"] == [300] and meta_b["fork_check"] == []
    A, B = np.load(a + ".npz"), np.load(b + ".npz")
    for k in A.files:
        assert np.array_equal(A[k], B[k]), k


def test_shrink_keeps_the_first_pairs_and_survives_a_resume(tmp_path, monkeypatch):
    # Replica 0 is the base run. Replicas 1 and 2 have their training set cut to its first 20 pairs, one
    # before and one after the step the batch is killed at. Until its cut each copy must equal the base
    # (fork_check), after it it must differ, and the killed-and-resumed batch must match the straight one.
    import grokpred.train as T
    cfg = dict(p=11, width=16, frac=0.5, steps=600, loss="margin", dtype="float32", betas=[0.9, 0.98])
    base = dict(init_seed=0, mask_seed=0, lr=1e-3, wd=1.0, eps=1e-8)
    # (4 copies, not 3: on a CPU the last copy of an odd-sized batch can take another code path and drift
    # by rounding; see "Checks added 2026-11-23" in the README. GPUs do not show this.)
    reps = [base, dict(base, shrink_at=120, shrink_keep=20, base=0), dict(base, shrink_at=320, shrink_keep=20, base=0), base]
    kw = dict(device="cpu", log_every=50, save_every=100, verbose=False)
    a, b = str(tmp_path / "straight"), str(tmp_path / "resumed")
    meta_a = train_batch(cfg, reps, a, **kw)
    assert [c["max_abs_diff_before"] for c in meta_a["fork_check"]] == [0.0, 0.0]
    A = np.load(a + ".npz")
    step = list(A["step"])
    loss = A["train_loss"]
    assert np.array_equal(loss[: step.index(100) + 1, 1], loss[: step.index(100) + 1, 0])       # same until the cut
    assert not np.array_equal(loss[step.index(200):, 1], loss[step.index(200):, 0])             # different after
    assert np.array_equal(loss[: step.index(300) + 1, 2], loss[: step.index(300) + 1, 0])
    assert not np.array_equal(loss[step.index(400):, 2], loss[step.index(400):, 0])

    real_evaluate, n_logs = T.evaluate, {"n": 0}

    def evaluate_then_die(model, D):
        n_logs["n"] += 1
        if n_logs["n"] == 8:                     # the 8th log is step 350; the last checkpoint is at step 300
            raise KeyboardInterrupt
        return real_evaluate(model, D)

    monkeypatch.setattr(T, "evaluate", evaluate_then_die)
    with pytest.raises(KeyboardInterrupt):
        train_batch(cfg, reps, b, resume=True, **kw)
    monkeypatch.setattr(T, "evaluate", real_evaluate)
    meta_b = train_batch(cfg, reps, b, resume=True, **kw)
    assert meta_b["resumed_at"] == [300] and meta_b["fork_check"] == meta_a["fork_check"]
    B = np.load(b + ".npz")
    for k in A.files:
        assert np.array_equal(A[k], B[k]), k


def test_start_from_begins_at_the_saved_weights(tmp_path):
    # Train 3 networks for 40 steps, then start a second batch from networks 2 and 0 of the saved file.
    # Its step-0 log must be the first batch's last log for those networks, and with 0 further steps its
    # "final" weights must be the saved ones.
    cfg = dict(p=11, width=16, frac=0.5, steps=40, loss="margin", dtype="float32", betas=[0.9, 0.98])
    reps = [dict(init_seed=s, mask_seed=s + 5, lr=1e-2, wd=1.0, eps=1e-8) for s in range(3)]
    a, b = str(tmp_path / "first"), str(tmp_path / "second")
    train_batch(cfg, reps, a, device="cpu", log_every=10, verbose=False)
    again = [dict(reps[k], start_from=[a + ".final.pt", k]) for k in (2, 0)]
    train_batch(dict(cfg, steps=0), again, b, device="cpu", log_every=10, verbose=False)
    A, B = np.load(a + ".npz"), np.load(b + ".npz")
    for key in ("test_acc", "train_loss", "l2_in", "l2_out"):
        assert np.array_equal(B[key][0], A[key][-1][[2, 0]]), key
    WA, WB = torch.load(a + ".final.pt"), torch.load(b + ".final.pt")
    assert torch.equal(WB["W_in"], WA["W_in"][[2, 0]]) and torch.equal(WB["W_out"], WA["W_out"][[2, 0]])


def test_start_from_refuses_weights_of_another_shape(tmp_path):
    cfg = dict(p=11, width=16, frac=0.5, steps=0, loss="margin", dtype="float32", betas=[0.9, 0.98])
    rep = dict(init_seed=0, mask_seed=0, lr=1e-3, wd=1.0, eps=1e-8)
    a = str(tmp_path / "narrow")
    train_batch(cfg, [rep], a, device="cpu", verbose=False)
    with pytest.raises(AssertionError, match="shape"):
        train_batch(dict(cfg, width=32), [dict(rep, start_from=[a + ".final.pt", 0])], str(tmp_path / "wide"),
                    device="cpu", verbose=False)


def test_minibatch_weights_pick_exactly_that_many_pairs_and_change_every_step():
    from grokpred.train import minibatch_weights
    sizes = torch.tensor([1, 7, 60])
    w3 = minibatch_weights(sizes, 60, seed=0, step=3)
    assert w3.shape == (3, 60) and set(w3.unique().tolist()) == {0.0, 1.0}
    assert w3.sum(1).tolist() == [1.0, 7.0, 60.0]                         # the full-batch replica keeps every pair
    assert torch.equal(w3, minibatch_weights(sizes, 60, seed=0, step=3))  # same (seed, step): same draw
    assert not torch.equal(w3, minibatch_weights(sizes, 60, seed=0, step=4))
    assert not torch.equal(w3, minibatch_weights(sizes, 60, seed=1, step=3))
    # over many steps every pair is used about equally often: 7 of 60 pairs, so a share of 7 / 60 each
    share = torch.stack([minibatch_weights(sizes, 60, 0, s)[1] for s in range(3000)]).mean(0)
    assert (share - 7 / 60).abs().max() < 0.03


def test_minibatch_replica_differs_from_full_batch_and_survives_a_resume(tmp_path, monkeypatch):
    # Replicas 0 and 1 are the same network; 1 trains on 15 of its 60 pairs per step. Replica 2 has
    # batch = all 60 pairs, which must give the same training as full batch up to rounding (its loss is a
    # weighted mean with every weight 1). A killed-and-resumed batch must match the straight one exactly.
    import grokpred.train as T
    cfg = dict(p=11, width=16, frac=0.5, steps=600, loss="margin", dtype="float32", betas=[0.9, 0.98], batch_seed=3)
    base = dict(init_seed=0, mask_seed=0, lr=1e-3, wd=1.0, eps=1e-8)
    reps = [base, dict(base, batch=15), dict(base, batch=60), base]
    kw = dict(device="cpu", log_every=50, save_every=100, verbose=False)
    a, b = str(tmp_path / "straight"), str(tmp_path / "resumed")
    train_batch(cfg, reps, a, **kw)
    A = np.load(a + ".npz")
    assert not np.allclose(A["train_loss"][-1, 1], A["train_loss"][-1, 0], rtol=1e-3)     # minibatch: another path
    assert np.allclose(A["train_loss"][:, 2], A["train_loss"][:, 0], rtol=1e-3)           # batch = everything

    real_evaluate, n_logs = T.evaluate, {"n": 0}

    def evaluate_then_die(model, D):
        n_logs["n"] += 1
        if n_logs["n"] == 8:                     # the 8th log is step 350; the last checkpoint is at step 300
            raise KeyboardInterrupt
        return real_evaluate(model, D)

    monkeypatch.setattr(T, "evaluate", evaluate_then_die)
    with pytest.raises(KeyboardInterrupt):
        train_batch(cfg, reps, b, resume=True, **kw)
    monkeypatch.setattr(T, "evaluate", real_evaluate)
    meta_b = train_batch(cfg, reps, b, resume=True, **kw)
    assert meta_b["resumed_at"] == [300]
    B = np.load(b + ".npz")
    for k in A.files:
        assert np.array_equal(A[k], B[k]), k


def test_minibatch_is_refused_together_with_a_shrunk_training_set(tmp_path):
    cfg = dict(p=11, width=16, frac=0.5, steps=10, loss="margin", dtype="float32", betas=[0.9, 0.98])
    base = dict(init_seed=0, mask_seed=0, lr=1e-3, wd=1.0, eps=1e-8)
    with pytest.raises(AssertionError, match="not combined"):
        train_batch(cfg, [dict(base, batch=10), dict(base, shrink_at=5, shrink_keep=20)], str(tmp_path / "x"),
                    device="cpu", verbose=False)


def test_test_set_evaluation_in_slices_matches_one_pass(monkeypatch):
    # evaluate() cuts the test set into slices when all of it at once would be too large for the GPU.
    # With the limit forced down to 3 pairs per slice, accuracy must be identical and the loss equal to rounding.
    import grokpred.train as T
    from grokpred.data import batched_split
    from grokpred.model import BatchedMLP
    D = batched_split(11, 0.5, [0, 1, 2])
    model = BatchedMLP(11, 16, [0, 1, 2])
    whole = T.evaluate(model, D)
    monkeypatch.setattr(T, "EVAL_ELEMENTS", 3 * 3 * 16)          # 3 replicas x width 16 -> 3 test pairs per slice
    sliced = T.evaluate(model, D)
    assert np.array_equal(whole["test_acc"], sliced["test_acc"])
    assert np.allclose(whole["test_loss"], sliced["test_loss"], rtol=1e-12)
    # and the one-pass value is the plain definition
    logits = model(D["a_te"], D["b_te"])
    assert np.array_equal(whole["test_acc"], (logits.argmax(-1) == D["y_te"]).float().mean(-1).double().numpy())


def test_a_gpu_job_does_not_fall_back_to_the_cpu(monkeypatch):
    from grokpred.train import pick_device
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("SLURM_JOB_GPUS", raising=False)
    monkeypatch.delenv("SLURM_GPUS_ON_NODE", raising=False)
    assert pick_device("auto").type == "cpu"                     # a laptop, or a CPU job: fine
    monkeypatch.setenv("SLURM_JOB_GPUS", "0")
    with pytest.raises(RuntimeError, match="given a GPU"):
        pick_device("auto")
    assert pick_device("cpu").type == "cpu"                      # asking for the CPU by name still works
