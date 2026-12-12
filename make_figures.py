"""Builds the report's tables (Markdown + LaTeX) and learning-curve figures from results/."""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = sys.argv[1] if len(sys.argv) > 1 else "results"
os.makedirs("figures", exist_ok=True)
runs = {}
for d in sorted(glob.glob(f"{root}/*__*")):
    tag = os.path.basename(d)
    runs[tag] = [json.load(open(f)) for f in sorted(glob.glob(f"{d}/seed*.json"))]

rows, groups = [], {}
for tag, rs in runs.items():
    g, name = tag.split("__")
    groups.setdefault(g, []).append(tag)
    fin = np.array([r["final_length"] for r in rs])
    nn = rs[0]["nn_mean"]
    hits = [r["steps_to_nn"] for r in rs if r["steps_to_nn"] is not None]
    rows.append(dict(group=g, name=name, n=len(rs), mean=fin.mean(), std=fin.std(),
                     gap=100 * (fin.mean() - nn) / nn, hit=f"{len(hits)}/{len(rs)}",
                     steps=int(np.mean(hits)) if hits else None,
                     time=np.mean([r["train_time"] for r in rs])))
nn = next(iter(runs.values()))[0]["nn_mean"]
rnd = next(iter(runs.values()))[0]["random_mean"]

md = [f"Reference (100 fixed test instances): nearest neighbor = {nn:.3f}, random tour = {rnd:.3f}\n",
      "| Group | Config | Seeds | Mean tour length ± std (across seeds) | Gap vs NN (%) | Seeds beating NN | Steps to beat NN (mean) | Train time (s) |",
      "|---|---|---|---|---|---|---|---|"]
tex = [r"\begin{tabular}{llccccc}", r"\toprule",
       r"Group & Config & Length $\pm$ std & Gap vs NN (\%) & Beat NN & Steps to NN & Time (s) \\", r"\midrule"]
for r in rows:
    st = "-" if r["steps"] is None else f"{r['steps']:,}"
    md.append(f"| {r['group']} | {r['name']} | {r['n']} | {r['mean']:.3f} ± {r['std']:.3f} | {r['gap']:+.1f} | {r['hit']} | {st} | {r['time']:.0f} |")
    tex.append(f"{r['group']} & {r['name'].replace('_', ' ')} & {r['mean']:.3f} $\\pm$ {r['std']:.3f} & {r['gap']:+.1f} & {r['hit']} & {st} & {r['time']:.0f} \\\\")
tex += [r"\bottomrule", r"\end{tabular}"]
open("figures/summary.md", "w").write("\n".join(md))
open("figures/summary.tex", "w").write("\n".join(tex))

for g, tags in groups.items():
    plt.figure(figsize=(6, 4))
    for tag in tags:
        rs = runs[tag]
        steps = np.array([s for s, _ in rs[0]["curve"]])
        Y = np.array([[l for _, l in r["curve"]] for r in rs])
        m, s = Y.mean(0), Y.std(0)
        plt.plot(steps, m, label=tag.split("__")[1])
        plt.fill_between(steps, m - s, m + s, alpha=0.2)
    plt.axhline(nn, color="k", ls="--", lw=1, label="nearest neighbor")
    plt.xlabel("training steps"); plt.ylabel("mean tour length (100 test instances)")
    plt.title(f"Effect of: {g}"); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(f"figures/curves_{g}.png", dpi=150); plt.close()
print("\n".join(md))
