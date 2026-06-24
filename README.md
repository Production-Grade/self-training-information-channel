# When self-training compounds, and when it collapses

A small, controlled experiment on recursive self-training: training a model on
its own output. The question it answers is **what decides whether that loop makes
the model better or quietly destroys it.**

The short version: a self-training loop's fate is set by the **fidelity of the
information it imports each round, not by where that information comes from.** A
quality checker (a verifier) and a slice of retained real data turn out to be
interchangeable channels of the same fidelity. A channel below a certain quality
makes the model *worse than not training at all*.

Full write-up: **[Can AI Teach Itself, or Does It Just Eat Itself?](https://productiongrade.substack.com)**

## The setup

A small decoder-only transformer trained **from scratch** on synthetic arithmetic
(two-digit `+`, `-`, `*`). Arithmetic has free, perfect ground truth, so quality is
measured exactly and there is no pretraining confound. We bring the model to a
starting accuracy, then run self-training loops that differ in **one variable only,
the information channel:**

| channel | what it does |
|---|---|
| `verifier(q)` | keep the model's own answers a checker of accuracy `q` marks correct |
| `anchor(r)` | no checker; mix a fraction `r` of real labelled data into each round |
| `self_judge` | the model keeps only answers it agrees with itself on (self-consistency) |
| `replace` | train on all of its own output, no real data (the closed-loop control) |

The information channels use a restart-from-seed + accumulating-buffer recipe so
they do not drift; `replace` stays naive-cumulative so it can collapse. Each round
we log accuracy plus the measured fidelity of the training set (fraction of labels
actually correct, however sourced).

## What we found

![Accuracy vs training-label fidelity: every channel lands on one line](results/medium_fidelity.png)

- **The source doesn't matter, the fidelity does.** Verifier and real-data anchor
  runs fall on a single accuracy-vs-fidelity curve. `replace` sits at the floor.
- **A mediocre checker is worse than nothing.** From a ~80% start, a perfect
  checker compounds to ~88%, a 75%-accurate one helps (~83%), but a coin-flip
  checker (q=0.5) drops the model to ~78%, below where it started.
- **A verifier and real data are interchangeable, at a measurable rate.** Roughly,
  a 75%-accurate checker buys what ~38% real data buys; a 50% checker buys ~10%.
  A little real data goes a long way.
- **Collapse is quiet and selective.** The closed loop spirals down (training-set
  fidelity erodes round over round) and loses the *hardest* cases first, so average
  accuracy hides the rot.
- **Compounding is bounded.** Even a perfect channel plateaus after a few rounds.

## Run

```bash
pip install -r requirements.txt          # torch (CUDA / Apple-MPS / CPU) + matplotlib
python selftrain.py --config smoke       # quick pipeline check
python selftrain.py --config medium      # the sweep behind the figures
python plot.py results/medium.json       # writes the figures + prints the exchange rate
```

Auto-selects CUDA → MPS → CPU. Results stream to `results/<config>.json`. A `full`
config (wider sweep, more seeds) is included for a publication-grade run.

## Caveats

This is a small model on a clean, synthetic task, chosen so the loop is fully
controlled and the ground truth is free. It is a demonstration of the mechanism,
not a frontier-scale measurement. The specific numbers are illustrative; what
travels is the shape.

## License

MIT — see [LICENSE](LICENSE).
