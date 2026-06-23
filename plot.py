"""
plot.py - figures for the information-channel experiment.

  python plot.py results/full.json

Produces two figures next to the json:
  *_trajectories.png : accuracy vs iteration, one line per channel/param
  *_fidelity.png     : THE money figure - asymptotic accuracy vs measured
                       training-label fidelity, pooled across all runs, coloured
                       by channel. The thesis predicts verifier and anchor points
                       fall on one curve; replace sits at the floor.
"""
import json
import sys
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG = "#0c0e10"; FG = "#f6f1e7"; GOLD = "#d9ad63"
COLORS = {"verifier": "#d9ad63", "anchor": "#6fb1c9",
          "self_judge": "#c98a6f", "replace": "#9aa0a6"}


def style(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color("#3a3d40")
    ax.tick_params(colors=FG)
    ax.xaxis.label.set_color(FG); ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)
    ax.grid(True, color="#23262a", lw=0.6)


def main(path):
    d = json.load(open(path))
    recs = d["records"]
    base = os.path.splitext(path)[0]

    # group by (channel, param, seed) for trajectories; average seeds
    series = defaultdict(lambda: defaultdict(list))   # (chan,param) -> iter -> [acc]
    for r in recs:
        series[(r["channel"], r["param"])][r["iter"]].append(r["acc"])

    fig, ax = plt.subplots(figsize=(9, 5.5)); fig.patch.set_facecolor(BG)
    for (chan, param), iters in sorted(series.items()):
        xs = sorted(iters)
        ys = [sum(iters[i]) / len(iters[i]) for i in xs]
        lbl = f"{chan}({param})"
        ax.plot(xs, ys, marker="o", ms=3, lw=1.8, color=COLORS.get(chan, FG),
                alpha=0.9 if chan in ("verifier", "replace") else 0.5, label=lbl)
    style(ax)
    ax.set_xlabel("self-training iteration"); ax.set_ylabel("test accuracy")
    ax.set_title("Self-training trajectories by information channel")
    ax.legend(fontsize=7, ncol=2, facecolor=BG, edgecolor="#3a3d40", labelcolor=FG)
    fig.tight_layout(); fig.savefig(base + "_trajectories.png", dpi=160)
    print("wrote", base + "_trajectories.png")

    # money figure: asymptotic acc (mean of last 2 iters) vs measured fidelity
    pts = defaultdict(list)   # channel -> [(fidelity, acc)]
    for (chan, param), _ in series.items():
        runs = [r for r in recs if r["channel"] == chan and r["param"] == param]
        last = max(r["iter"] for r in runs)
        tail = [r for r in runs if r["iter"] >= last - 1]
        fid = sum(r["fidelity"] for r in tail) / len(tail)
        acc = sum(r["acc"] for r in tail) / len(tail)
        pts[chan].append((fid, acc))

    fig, ax = plt.subplots(figsize=(8, 6)); fig.patch.set_facecolor(BG)
    for chan, ps in pts.items():
        ps.sort()
        xs = [p[0] for p in ps]; ys = [p[1] for p in ps]
        ax.scatter(xs, ys, s=90, color=COLORS.get(chan, FG), label=chan,
                   edgecolor=BG, zorder=3)
    style(ax)
    ax.set_xlabel("training-label fidelity  (fraction correct, however sourced)")
    ax.set_ylabel("asymptotic test accuracy")
    ax.set_title("Fidelity sets the ceiling - the source does not")
    ax.legend(fontsize=9, facecolor=BG, edgecolor="#3a3d40", labelcolor=FG)
    fig.tight_layout(); fig.savefig(base + "_fidelity.png", dpi=160)
    print("wrote", base + "_fidelity.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/full.json")
