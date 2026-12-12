"""Runs all experiments (one parameter varied at a time). Resumable: finished runs are skipped."""
import argparse, os
from concurrent.futures import ProcessPoolExecutor
from train import run

# group -> {config name: overrides}. Every group contains the baseline (SB3 defaults, final reward).
GROUPS = {
    "reward":  {"final": {"reward_mode": "final"}, "step": {"reward_mode": "step"}},
    "clip":    {f"clip={v}": {"clip_range": v} for v in (0.1, 0.2, 0.3)},
    "epochs":  {f"epochs={v}": {"n_epochs": v} for v in (3, 10, 20)},
    "batch":   {f"batch={v}": {"batch_size": v} for v in (32, 64, 256)},
    "gae":     {f"lambda={v}": {"gae_lambda": v} for v in (0.8, 0.95, 1.0)},
    "normalize": {"norm=off": {"normalize": False}, "norm=on": {"normalize": True}},
}
# Hyperparameter groups are run with the reward mode given by --reward-mode (default: final).


def jobs(args):
    seen = {}
    for g, cfgs in GROUPS.items():
        for name, over in cfgs.items():
            cfg = dict(over, n_cities=args.n_cities, timesteps=args.timesteps)
            if g != "reward":
                cfg.setdefault("reward_mode", args.reward_mode)
            key = tuple(sorted((k, str(v)) for k, v in cfg.items()))
            if key in seen:      # same config already scheduled (e.g. the baseline)
                continue
            seen[key] = name
            tag = f"{g}__{name}"
            for s in args.seeds:
                yield tag, cfg, s


def work(job):
    tag, cfg, s, root = job
    out = os.path.join(root, tag)
    if os.path.exists(os.path.join(out, f"seed{s}.json")):
        return tag, s, "skipped"
    r = run(cfg, s, out)
    return tag, s, f"{r['final_length']:.3f}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-cities", type=int, default=10)
    p.add_argument("--timesteps", type=int, default=100_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--reward-mode", default="final")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--out", default="results")
    a = p.parse_args()
    todo = [(t, c, s, a.out) for t, c, s in jobs(a)]
    print(f"{len(todo)} runs, {a.workers} workers")
    with ProcessPoolExecutor(a.workers) as ex:
        for tag, s, msg in ex.map(work, todo):
            print(f"[{tag} seed={s}] {msg}", flush=True)
