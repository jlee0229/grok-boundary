"""Print the sbatch commands for step 5's full sweep, from the pilot summaries.

    python slurm/submit_scaling.py runs/orcd_step5/scaling_pilot [p or p:width ...] | ssh <cluster> bash

One Slurm job per (p, width), or several for large p (the fractions are dealt out in turn, so each job
gets a mix of slow and fast ones). Jobs skip fractions that are already complete, so a job that was
preempted or timed out can be submitted again as is.

Settings per p (SETTINGS): masks x inits, fractions run at a time on one GPU, number of jobs, step
budget. Small p is cheap and its runs scatter more, so it gets 8 x 8 runs. Large p is expensive and its
runs agree closely (within ~3% in the pilots), so it gets fewer: 4 x 4 at p = 97-197, 3 x 3 at p = 251 and
for the wide p = 197 network, 2 x 2 at p = 401. From p = 197 up the lowest planned fraction (0.88 x the
pilot's f_c, expected never to grok) is left out: the next one already checks the far side of the boundary.
The budget is 300,000 steps up to p = 127 and 150,000 above (the fits use the same range of times at every
p; the longer budget checks the law's extrapolation where it is cheap). p = 251 and width 4096 at p = 97
have settings here and were piloted, but their sweeps were not run: with six GPUs the larger sizes would
have taken most of a day, and p = 197 and 401 bracket 251.
Environment: GROK_PARTITION (default mit_normal_gpu,mit_preemptable), GROK_HOME on the cluster (default ~/grok),
GROK_SBATCH (extra sbatch options, e.g. "--exclude=node2902" for a node whose GPU fails every job at start).
"""
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from plan_scaling import plan

def S(masks, inits, workers, jobs, budget=300_000, hours=6, skip_lowest=False):
    return dict(masks=masks, inits=inits, workers=workers, jobs=jobs, budget=budget, hours=hours, skip_lowest=skip_lowest)


# key: (p, width) if listed, else (p, "wide") for a width above 512, else p
SETTINGS = {31: S(8, 8, 4, 1, hours=3), 43: S(8, 8, 4, 1, hours=3), 61: S(8, 8, 4, 1, hours=5),
            97: S(4, 4, 3, 1, hours=4), 127: S(4, 4, 3, 1, hours=5), 197: S(4, 4, 2, 2, budget=150_000),
            251: S(3, 3, 1, 3, budget=150_000, skip_lowest=True), 401: S(2, 2, 1, 4, budget=150_000, skip_lowest=True),
            (197, "wide"): S(3, 3, 2, 3, budget=150_000, skip_lowest=True),
            (251, "wide"): S(3, 3, 1, 4, budget=150_000, skip_lowest=True),
            (401, "wide"): S(2, 2, 1, 6, budget=150_000, skip_lowest=True),
            # width sweep at p = 97 (the pilots showed the boundary moving with width)
            (97, 128): S(4, 4, 3, 1, hours=3), (97, 256): S(4, 4, 3, 1, hours=3), (97, 1024): S(4, 4, 2, 1, hours=5),
            (97, 2048): S(3, 3, 1, 2, skip_lowest=True), (97, 4096): S(2, 2, 1, 2, budget=150_000, skip_lowest=True)}
PARTITION = os.environ.get("GROK_PARTITION", "mit_normal_gpu,mit_preemptable")
HOME = os.environ.get("GROK_HOME", "~/grok")
EXTRA = os.environ.get("GROK_SBATCH", "")


def main(pilot_dir, *only):
    for js in sorted(pathlib.Path(pilot_dir).glob("*.pilot.json")):
        P = plan(js)
        if "error" in P or (only and str(P["p"]) not in only and f"{P['p']}:{P['width']}" not in only):
            continue
        key = (P["p"], P["width"])
        if key not in SETTINGS:
            key = (P["p"], "wide") if P["width"] > 512 and (P["p"], "wide") in SETTINGS else P["p"]
        C = SETTINGS[key]
        all_fracs = P["fracs"][1:] if C["skip_lowest"] else P["fracs"]
        for j in range(C["jobs"]):
            fracs = all_fracs[j::C["jobs"]]
            print(f"cd {HOME}/logs && sbatch -J s{P['p']}w{P['width']}{'abcdefgh'[j] if C['jobs'] > 1 else ''} -p {PARTITION} "
                  f"--gres=gpu:1 --requeue {EXTRA} -t {C['hours']:02d}:00:00 {HOME}/src/slurm/job.sh scaling_sweep.py --p {P['p']} "
                  f"--width {P['width']} --workers {C['workers']} --out {HOME}/runs/scaling --fracs {' '.join(map(str, fracs))} "
                  f"-- --masks {C['masks']} --inits {C['inits']} --steps {C['budget']} --patience 2000")


if __name__ == "__main__":
    main(*sys.argv[1:])
