"""Step 5: run several train fractions of one (p, width) inside one GPU job.

    python scaling_sweep.py --p 197 --width 512 --fracs 0.14 0.16 0.2 --workers 1 [--masks 4 --inits 4]

Each fraction is one call of scaling.py, run as its own process with its own log file. `--workers`
of them run at a time on the same GPU (small p leaves most of a GPU idle, so several fit; large p
should use 1). Fractions are started smallest first: those run longest, because runs near or below
the critical fraction use the whole step budget while larger fractions stop early.

A fraction whose results are already complete in --out is skipped, so a job that was cut off
(time limit, preemption) can simply be submitted again.
"""
import argparse
import json
import os
import subprocess
import sys
import time

from scaling import LOSS, WD, run_name, scaled_width


def knobs(extra):
    """The settings that scaling.py puts into the file name, read from the arguments passed on to it:
    {"wd": ..., "loss": ..., "init_scale": ...} (a setting that is not given keeps scaling.py's default)."""
    def value(flag, default, kind):
        return kind(extra[extra.index(flag) + 1]) if flag in extra else default
    return dict(wd=value("--wd", WD, float), loss=value("--loss", LOSS, str), init_scale=value("--init_scale", 1.0, float))


def is_done(out, p, width, frac, **kn):
    path = f"{out}/{run_name(p, width, frac, **kn)}.json"
    return os.path.exists(path) and json.load(open(path)).get("complete") is True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, required=True)
    ap.add_argument("--width", type=int, default=512, help="0 = proportional to p")
    ap.add_argument("--fracs", type=float, nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="runs/scaling")
    ap.add_argument("rest", nargs=argparse.REMAINDER, help="after --, extra arguments passed on to scaling.py")
    a = ap.parse_args()
    extra = [x for x in a.rest if x != "--"]
    width = a.width or scaled_width(a.p)
    os.makedirs(a.out, exist_ok=True)
    kn = knobs(extra)          # scaling.py puts these settings into the file name, so look for that name here too

    pending = [f for f in sorted(a.fracs) if not is_done(a.out, a.p, width, f, **kn)]
    print(f"p={a.p} width={width}: {len(pending)} of {len(a.fracs)} fractions to run: {pending}", flush=True)
    active, failed, t0 = {}, [], time.time()
    while pending or active:
        while pending and len(active) < a.workers:
            f = pending.pop(0)
            log = open(f"{a.out}/{run_name(a.p, width, f, **kn)}.log", "w")
            cmd = [sys.executable, "-u", "scaling.py", "--p", str(a.p), "--width", str(width), "--frac", str(f),
                   "--out", a.out] + extra
            active[f] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log)
            print(f"[{time.time() - t0:7.0f}s] start f={f}", flush=True)
        for f, (proc, log) in list(active.items()):
            if proc.poll() is not None:
                log.close()
                tail = open(log.name).read().strip().splitlines()[-1:]
                print(f"[{time.time() - t0:7.0f}s] end   f={f} rc={proc.returncode}  {tail}", flush=True)
                if proc.returncode != 0:
                    failed.append(f)
                del active[f]
        time.sleep(2)
    print(f"all done in {time.time() - t0:.0f}s; failed: {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
