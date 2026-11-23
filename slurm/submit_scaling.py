"""Print the sbatch commands for step 5's full sweep, from the pilot summaries.

    python slurm/submit_scaling.py runs/orcd_step5/scaling_pilot [p or p:width ...] | ssh <cluster> bash

One Slurm job per (p, width), or several for large p (the fractions are dealt out in turn, so each job
gets a mix of slow and fast ones). Jobs skip fractions that are already complete, so a job that was
preempted or timed out can be submitted again as is.

Settings per p (SETTINGS): masks x inits, fractions run at a time on one GPU, number of jobs, step
budget. Small p is cheap and noisier, so it gets 8 x 8 runs; from p = 97 up, 4 x 4.
Environment: GROK_PARTITION (default mit_normal_gpu,mit_preemptable), GROK_HOME on the cluster (default ~/grok).
"""
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from plan_scaling import plan

#                  masks inits workers jobs budget   hours     (key: p, or (p, "wide") for width proportional to p)
SETTINGS = {31: (8, 8, 4, 1, 300_000, 3), 43: (8, 8, 4, 1, 300_000, 3), 61: (8, 8, 4, 1, 300_000, 5),
            97: (4, 4, 3, 1, 300_000, 4), 127: (4, 4, 3, 1, 300_000, 5), 197: (4, 4, 2, 2, 300_000, 6),
            251: (4, 4, 1, 3, 300_000, 6), 401: (4, 2, 1, 6, 200_000, 6),
            (197, "wide"): (4, 4, 2, 3, 300_000, 6), (251, "wide"): (4, 4, 1, 5, 300_000, 6),
            (401, "wide"): (4, 2, 1, 9, 200_000, 6)}
PARTITION = os.environ.get("GROK_PARTITION", "mit_normal_gpu,mit_preemptable")
HOME = os.environ.get("GROK_HOME", "~/grok")


def main(pilot_dir, *only):
    for js in sorted(pathlib.Path(pilot_dir).glob("*.pilot.json")):
        P = plan(js)
        if "error" in P or (only and str(P["p"]) not in only and f"{P['p']}:{P['width']}" not in only):
            continue
        wide = P["width"] > 512 and (P["p"], "wide") in SETTINGS
        masks, inits, workers, n_jobs, budget, hours = SETTINGS[(P["p"], "wide") if wide else P["p"]]
        for j in range(n_jobs):
            fracs = P["fracs"][j::n_jobs]
            print(f"cd {HOME}/logs && sbatch -J s{P['p']}w{P['width']}{'abcdefgh'[j] if n_jobs > 1 else ''} -p {PARTITION} "
                  f"--gres=gpu:1 --requeue -t {hours:02d}:00:00 {HOME}/src/slurm/job.sh scaling_sweep.py --p {P['p']} "
                  f"--width {P['width']} --workers {workers} --out {HOME}/runs/scaling --fracs {' '.join(map(str, fracs))} "
                  f"-- --masks {masks} --inits {inits} --steps {budget} --patience 2000")


if __name__ == "__main__":
    main(*sys.argv[1:])
