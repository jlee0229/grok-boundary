"""Checks for the two extra settings of scaling.py, squared-error loss and the initialization scale,
and for analyze_knobs.py, which compares such runs with step 5's."""
import json

import numpy as np
import torch

from analyze_knobs import arm_name, baseline_rows, boundary, paired, summarize
from grokpred.losses import training_loss
from grokpred.model import BatchedMLP
from grokpred.train import train_batch
from scaling import run_name
from scaling_sweep import knobs

torch.use_deterministic_algorithms(True)


def test_mse_is_the_squared_distance_to_the_one_hot_target():
    # one replica, two examples, three classes
    logits = torch.tensor([[[1.0, 0.0, 0.0],        # exactly the target for class 0: error 0
                            [0.5, 0.5, 2.0]]])      # target class 1: (0.5)^2 + (0.5 - 1)^2 + (2)^2 = 4.5
    y = torch.tensor([[0, 1]])
    assert torch.allclose(training_loss("mse", logits, y), torch.tensor([2.25]))        # mean of 0 and 4.5
    # with weights, an example with weight 0 is left out of the mean
    assert torch.allclose(training_loss("mse", logits, y, torch.tensor([[0.0, 1.0]])), torch.tensor([4.5]))


def test_mse_gradient_points_from_the_output_to_the_target():
    logits = torch.tensor([[[0.5, 0.5, 2.0]]], requires_grad=True)
    training_loss("mse", logits, torch.tensor([[1]])).sum().backward()
    # d/dz |z - t|^2 = 2 (z - t), with t = (0, 1, 0)
    assert torch.allclose(logits.grad, torch.tensor([[[1.0, -1.0, 4.0]]]))


def test_each_replica_gets_its_own_mse():
    logits = torch.zeros(2, 4, 5)
    logits[1] += 1.0                                 # replica 1 outputs 1 everywhere
    y = torch.zeros(2, 4, dtype=torch.long)
    # all-zero outputs miss only the one target entry: 1. All-one outputs miss the four other entries: 4.
    assert torch.allclose(training_loss("mse", logits, y), torch.tensor([1.0, 4.0]))


def test_run_name_only_mentions_settings_that_differ_from_the_default():
    assert run_name(97, 512, 0.2) == "p97_w512_f0.2000"                       # earlier runs keep their names
    assert run_name(97, 512, 0.2, 0.3) == "p97_w512_f0.2000_wd0.3"
    assert run_name(97, 512, 0.2, loss="mse") == "p97_w512_f0.2000_mse"
    assert run_name(97, 512, 0.2, init_scale=0.25) == "p97_w512_f0.2000_init0.25"
    assert run_name(97, 512, 0.2, 0.3, "mse", 4.0) == "p97_w512_f0.2000_wd0.3_mse_init4"


def test_sweep_reads_the_same_settings_from_the_arguments_it_passes_on():
    assert knobs(["--steps", "1000"]) == dict(wd=1.0, loss="margin", init_scale=1.0)
    assert knobs(["--loss", "mse", "--wd", "0.3", "--init_scale", "0.5"]) == dict(wd=0.3, loss="mse", init_scale=0.5)


def test_init_scale_multiplies_every_starting_weight():
    plain = BatchedMLP(11, 16, [0, 1])
    half = BatchedMLP(11, 16, [0, 1], init_scale=0.5)
    assert torch.equal(half.W_in, plain.W_in * 0.5) and torch.equal(half.W_out, plain.W_out * 0.5)
    # two layers, so the outputs at the start are scaled by the square
    a, b = torch.tensor([[1, 2], [3, 4]]), torch.tensor([[5, 6], [7, 8]])
    assert torch.allclose(half(a, b), plain(a, b) * 0.25)


def test_mse_with_another_init_scale_trains_end_to_end(tmp_path):
    cfg = dict(p=11, width=32, frac=0.5, steps=300, loss="mse", dtype="float32", betas=[0.9, 0.98], init_scale=2.0)
    reps = [dict(init_seed=s, mask_seed=s, lr=1e-2, wd=0.0, eps=1e-8) for s in range(2)]
    out = str(tmp_path / "run")
    meta = train_batch(cfg, reps, out, device="cpu", log_every=100, verbose=False)
    assert meta["complete"] and meta["nonfinite_loss_at_log_step"] is None
    saved = json.load(open(out + ".json"))["cfg"]
    assert saved["loss"] == "mse" and saved["init_scale"] == 2.0
    # squared error was really what got minimized: the final weights fit the training pairs better than the start
    logs = np.load(out + ".npz")
    assert (logs["train_acc"][-1] > logs["train_acc"][0]).all()


# ---------- analyze_knobs.py ----------

def _row(frac, mask, t95, acc):
    return dict(frac=frac, mask=mask, init=0, t95=t95, acc_at_T=acc)


def test_summary_counts_only_runs_that_got_there_within_the_budget():
    rows = [_row(0.5, 0, 400.0, 1.0), _row(0.5, 1, 900.0, 0.99), _row(0.5, 2, 1500.0, 0.6),    # the third is too late
            _row(0.4, 0, None, 0.2), _row(0.4, 1, None, 0.4), _row(0.4, 2, 800.0, 0.97)]
    s = summarize(rows, T=1000)
    assert s[0.5]["reached"] == 2 and s[0.5]["t95"] == 650.0 and s[0.5]["acc"] == 0.99
    assert s[0.4]["reached"] == 1 and s[0.4]["t95"] is None      # a minority got there: no median step
    # the median test accuracy goes 0.4 -> 0.99 between the two fractions; it crosses 0.95 at 0.4 + 0.1 * 0.55 / 0.59
    assert abs(boundary(s) - (0.4 + 0.1 * 0.55 / 0.59)) < 1e-9


def test_paired_compares_each_network_with_its_same_seed_twin():
    base = [_row(0.5, 0, 400.0, 1.0), _row(0.5, 1, 800.0, 1.0), _row(0.5, 2, None, 0.5), _row(0.5, 3, 5000.0, 1.0)]
    arm = [_row(0.5, 0, 200.0, 1.0), _row(0.5, 1, 1000.0, 1.0), _row(0.5, 2, 300.0, 1.0), _row(0.5, 3, 300.0, 1.0)]
    # masks 2 and 3 drop out: the baseline twin never got there, or got there after the budget
    n, ratio, sooner = paired(arm, base, T=1000)
    assert n == 2 and sooner == 1 and abs(ratio - (0.5 + 1.25) / 2) < 1e-9


def test_arm_names_say_which_setting_differs():
    assert arm_name("margin", 1.0) == "control (nothing changed)"
    assert arm_name("mse", 1.0) == "squared error" and arm_name("margin", 0.25) == "init scale 0.25"


def test_baseline_is_read_at_the_arm_budget_from_either_table(tmp_path):
    run = dict(p=31, width=512, frac=0.5, mask=0, init=1, t95=700.0)
    other_p = dict(run, p=97)
    # step 5's table keeps the test accuracy at fixed steps under "acc_at", the long runs' table under "curve"
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    json.dump([dict(run, acc_at={"1000": 0.9, "5000": None}), dict(other_p, acc_at={"1000": 0.1})], open(tmp_path / "a/runs.json", "w"))
    json.dump([dict(run, curve={"1000": 0.8})], open(tmp_path / "b/long_runs.json", "w"))
    assert [r["acc_at_T"] for r in baseline_rows(tmp_path / "a", 31, 512, 1000)] == [0.9]      # the other p is left out
    assert baseline_rows(tmp_path / "a", 31, 512, 5000) == []                                  # no value at that step
    assert [r["acc_at_T"] for r in baseline_rows(tmp_path / "b", 31, 512, 1000)] == [0.8]


def test_baseline_beyond_its_own_budget_keeps_grokked_runs_and_prefers_the_first_folder(tmp_path):
    (tmp_path / "long").mkdir(); (tmp_path / "short").mkdir()
    run = dict(p=31, width=512, mask=0, init=0)
    # the long runs cover fraction 0.4 up to step 5000
    json.dump([dict(run, frac=0.4, t95=None, curve={"5000": 0.7})], open(tmp_path / "long/long_runs.json", "w"))
    # the short runs stopped at step 1000: one grokked at 0.5, one did not; and they also have fraction 0.4
    json.dump([dict(run, frac=0.5, t95=600.0, final_test=0.99, acc_at={"1000": 0.99}),
               dict(run, frac=0.5, mask=1, t95=None, final_test=0.3, acc_at={"1000": 0.3}),
               dict(run, frac=0.4, t95=None, final_test=0.2, acc_at={"1000": 0.2, "5000": 0.25})],
              open(tmp_path / "short/runs.json", "w"))
    rows = baseline_rows([tmp_path / "long", tmp_path / "short"], 31, 512, 5000)
    got = sorted((r["frac"], r["mask"], r["acc_at_T"]) for r in rows)
    # 0.4 comes from the long runs only; at 0.5 the grokked run keeps 0.99 and the unfinished one is left out
    assert got == [(0.4, 0, 0.7), (0.5, 0, 0.99)]
