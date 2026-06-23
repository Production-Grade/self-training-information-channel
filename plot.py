"""
plot.py - figures for the information-channel experiment.

  python plot.py results/medium.json

Writes, next to the json:
  *_trajectories.png : accuracy vs iteration, per channel/param
  *_fidelity.png     : asymptotic accuracy vs measured training-label fidelity,
                       pooled. Verifier and anchor on one curve = fidelity, not
                       source, sets the ceiling (the interchangeability claim).
  *_coverage.png     : hard-problem accuracy vs iteration. THE non-obvious figure:
                       does a perfect verifier only lift the easy band (coverage
                       collapse) while a real-data anchor lifts the hard band too?
  *_tradeoff.png     : asymptotic accuracy vs output entropy. Verifier(q=1) high
                       accuracy / low diversity vs anchor's balance.
And prints the q<->r EXCHANGE RATE: which anchor fraction r buys the same
asymptotic accuracy as a verifier of fidelity q.
"""
import json
import sys
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BG = "#0c0e10"; FG = "#f6f1e7"; GOLD = "#d9ad63"
COLORS = {"verifier": "#d9ad63", "anchor": "#6fb1c9",
          "self_judge": "#c98a6f", "replace": "#9aa0a6"}


def style(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color("#3a3d40")
    ax.tick_params(colors=FG)
    ax.xaxis.label.set_color(FG); ax.yaxis.label.set_color(FG); ax.title.set_color(FG)
    ax.grid(True, color="#23262a", lw=0.6)


def save(fig, path):
    fig.tight_layout(); fig.savefig(path, dpi=160, facecolor=BG); print("wrote", path)


def main(path):
    d = json.load(open(path))
    recs = d["records"]
    base = os.path.splitext(path)[0]
    has = lambda k: any(k in r for r in recs)

    # series[(chan,param)][iter] -> {metric: [vals over seeds]}
    series = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in recs:
        for k in ("acc", "fidelity", "diversity", "entropy", "hard_acc", "easy_acc"):
            if k in r:
                series[(r["channel"], r["param"])][r["iter"]][k].append(r[k])

    def mean_iter(cp, it, k):
        vals = series[cp][it].get(k, [])
        return sum(vals) / len(vals) if vals else None

    def asym(cp, k):                       # mean of last two iterations, over seeds
        its = sorted(series[cp])
        tail = its[-2:] if len(its) >= 2 else its
        vals = [mean_iter(cp, it, k) for it in tail]
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None

    cps = sorted(series)

    # 1. trajectories ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5.5)); fig.patch.set_facecolor(BG)
    for chan, param in cps:
        its = sorted(series[(chan, param)])
        ys = [mean_iter((chan, param), it, "acc") for it in its]
        ax.plot(its, ys, marker="o", ms=3, lw=1.8, color=COLORS.get(chan, FG),
                alpha=0.95 if chan in ("verifier", "replace") else 0.55,
                label=f"{chan}({param})")
    style(ax); ax.set_xlabel("self-training iteration"); ax.set_ylabel("test accuracy")
    ax.set_title("Self-training trajectories by information channel")
    ax.legend(fontsize=7, ncol=2, facecolor=BG, edgecolor="#3a3d40", labelcolor=FG)
    save(fig, base + "_trajectories.png")

    # 2. fidelity interchangeability -----------------------------------------
    fig, ax = plt.subplots(figsize=(8, 6)); fig.patch.set_facecolor(BG)
    pts = defaultdict(list)
    for chan, param in cps:
        f, a = asym((chan, param), "fidelity"), asym((chan, param), "acc")
        if f is not None and a is not None:
            pts[chan].append((f, a))
    for chan, ps in pts.items():
        ps.sort()
        ax.scatter([p[0] for p in ps], [p[1] for p in ps], s=95,
                   color=COLORS.get(chan, FG), label=chan, edgecolor=BG, zorder=3)
    style(ax)
    ax.set_xlabel("training-label fidelity  (fraction correct, however sourced)")
    ax.set_ylabel("asymptotic accuracy")
    ax.set_title("Fidelity sets the ceiling - the source does not")
    ax.legend(fontsize=9, facecolor=BG, edgecolor="#3a3d40", labelcolor=FG)
    save(fig, base + "_fidelity.png")

    # 3. coverage collapse (the non-obvious figure) --------------------------
    if has("hard_acc"):
        # representative line per channel: verifier strongest q, anchor strongest r
        rep = {}
        for chan, param in cps:
            if chan not in rep or param > rep[chan][1]:
                rep[chan] = (chan, param)
        fig, ax = plt.subplots(figsize=(9, 5.5)); fig.patch.set_facecolor(BG)
        for chan, cp in rep.items():
            its = sorted(series[cp])
            hard = [mean_iter(cp, it, "hard_acc") for it in its]
            easy = [mean_iter(cp, it, "easy_acc") for it in its]
            ax.plot(its, hard, marker="o", ms=3, lw=2.2, color=COLORS.get(chan, FG),
                    label=f"{chan}({cp[1]}) hard")
            ax.plot(its, easy, ls="--", lw=1.2, color=COLORS.get(chan, FG), alpha=0.5)
        style(ax); ax.set_xlabel("self-training iteration")
        ax.set_ylabel("accuracy  (solid = hard band, dashed = easy band)")
        ax.set_title("Does the loop lift the hard band, or only the easy one?")
        ax.legend(fontsize=8, facecolor=BG, edgecolor="#3a3d40", labelcolor=FG)
        save(fig, base + "_coverage.png")

    # 4. accuracy vs diversity tradeoff --------------------------------------
    if has("entropy"):
        fig, ax = plt.subplots(figsize=(8, 6)); fig.patch.set_facecolor(BG)
        for chan, param in cps:
            e, a = asym((chan, param), "entropy"), asym((chan, param), "acc")
            if e is not None and a is not None:
                ax.scatter(e, a, s=95, color=COLORS.get(chan, FG), edgecolor=BG, zorder=3)
        for chan in COLORS:
            ax.scatter([], [], s=95, color=COLORS[chan], label=chan, edgecolor=BG)
        style(ax); ax.set_xlabel("output entropy  (distribution spread)")
        ax.set_ylabel("asymptotic accuracy")
        ax.set_title("Accuracy vs diversity: where does each channel land?")
        ax.legend(fontsize=9, facecolor=BG, edgecolor="#3a3d40", labelcolor=FG)
        save(fig, base + "_tradeoff.png")

    # 5. q <-> r exchange rate (printed) -------------------------------------
    ver = sorted((p, asym(("verifier", p), "acc")) for c, p in cps if c == "verifier")
    anc = sorted((p, asym(("anchor", p), "acc")) for c, p in cps if c == "anchor")
    ver = [(q, a) for q, a in ver if a is not None]
    anc = [(r, a) for r, a in anc if a is not None]
    if len(ver) >= 2 and len(anc) >= 2:
        print("\n=== q <-> r EXCHANGE RATE (matched asymptotic accuracy) ===")
        a_an = np.array([a for _, a in anc]); r_an = np.array([r for r, _ in anc])
        order = np.argsort(a_an)
        for q, acc in ver:
            r_eq = float(np.interp(acc, a_an[order], r_an[order]))
            print(f"  verifier q={q:<4}  (acc {acc:.3f})  ==  anchor r≈{r_eq:.2f} real-data fraction")
        print("  -> a verifier and a real-data anchor are interchangeable channels;")
        print("     the table is the exchange rate between them.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/medium.json")
