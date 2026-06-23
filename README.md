# Experiment: the information channel, not the verifier

Tests the article's thesis empirically: **a recursive self-training loop's fate
is set by the fidelity of the information it imports each round, not by where
that information comes from.** A ground-truth verifier and a retained real-data
anchor should be interchangeable channels of the same fidelity; "self-judge" is
a low-fidelity channel; "replace" imports nothing and collapses.

## Design
A small decoder-only transformer trained **from scratch** on synthetic
arithmetic (ground truth is free, so there is no pretraining confound — the
defensible choice). Matched self-training loops differ in exactly one variable,
the information channel:

- `verifier(q)` — keep the model's own answers a verifier of fidelity `q` marks correct (STaR / ReST-EM)
- `anchor(r)` — no verifier; mix in fraction `r` of real labelled data (Kazdan ACCUMULATE)
- `self_judge` — self-consistency majority vote, no ground truth
- `replace` — train on all self-output, no real data (the collapse control)

**Money figure:** asymptotic accuracy vs the *empirically measured* training-label
fidelity, pooled across runs. Prediction: verifier and anchor land on one curve;
replace sits at the floor.

## Run (recommended sequence on the M5 Max)
```bash
pip install -r requirements.txt         # torch (MPS/CUDA) + matplotlib
python selftrain.py --config smoke       # ~15 min on an M4 - pipeline sanity check
python selftrain.py --config medium      # first clean fidelity figure (~30-60 min on M-Max)
python plot.py results/medium.json       # *_trajectories.png + *_fidelity.png
python selftrain.py --config full        # publication sweep (5 verifier q x 5 anchor r x 3 seeds x 10 iters)
python plot.py results/full.json
```
Auto-selects CUDA → MPS → CPU. Results stream to `results/<config>.json` so a run
can be inspected (or resumed-by-rerun) at any point.

## STATUS (2026-06-23) — VALIDATED, ready for the real sweep
- ✅ Pipeline works end to end on MPS; real bug fixed (`float('-inf')` attention
  mask → NaNs on Metal → constant output; now a boolean causal mask).
- ✅ ReST-EM recipe implemented: information channels (verifier/anchor/self-judge)
  **restart from the seed checkpoint each iteration and retrain on an accumulating
  buffer**; `replace` stays naive-cumulative as the collapse control.
- ✅ **verifier now COMPOUNDS** in the smoke run (2-digit +/-, M4):
  seed 0.34 → 0.40 → 0.45 → 0.45 → 0.46 → 0.50 as the verified buffer grows
  (≈1k → ≈4k examples). This is the behaviour that was collapsing before the fix.
- The `medium`/`full` sweeps add the verifier-fidelity (q) and anchor-fraction (r)
  axes needed for the money figure.

## The results to look for
The article's edge is the *non-obvious* claims, not "fidelity matters" (which is
durr). `plot.py` produces four figures + a printed table aimed at them:

- `*_fidelity.png` - verifier(q) and anchor(r) fall on **one curve**: fidelity,
  not source, sets the ceiling (interchangeability). Replace collapses at the floor.
- `*_coverage.png` - **the sharp one.** Solid = hard-band accuracy, dashed = easy.
  Does a perfect verifier lift only the easy band (coverage / diversity collapse)
  while a real-data anchor lifts the hard band too? If yes, "just build a better
  verifier" is incomplete - the failure mode is silent narrowing, not low accuracy.
- `*_tradeoff.png` - asymptotic accuracy vs output entropy: where each channel
  lands (verifier high-acc/low-diversity vs anchor's balance).
- `*_trajectories.png` - accuracy vs iteration per channel.
- printed **q <-> r exchange rate**: which real-data fraction r buys the same
  asymptotic accuracy as a verifier of fidelity q. A *quantitative* equivalence
  ("q=0.75 == r=0.15"), not a platitude.

What confirms the thesis: verifier and anchor interchangeable on `_fidelity`;
verifier's hard-band lagging on `_coverage` while anchor closes it; a clean
exchange rate. What would *refute* it (and we report honestly if so): verifier
and anchor on different curves, or no coverage gap.

## Tuning knobs if a sweep looks off
seed accuracy should land ~35-60% (room to move): adjust `seed_steps`. If a channel
drifts down, lower `ft_lr`; if it's flat-but-noisy, raise `samples_per` or `gen_n`.
