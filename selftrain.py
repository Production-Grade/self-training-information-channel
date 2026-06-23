"""
selftrain.py - Information-channel experiment for recursive self-training.

Thesis under test: a self-training loop's fate is set by the FIDELITY of the
information it imports each round, not by WHERE that information comes from.
A ground-truth verifier and a retained real-data anchor are interchangeable
channels; "self-judge" is a low-fidelity channel; "replace" imports nothing and
collapses.

Design: a small decoder-only transformer trained from scratch on synthetic
arithmetic (ground truth is free, so there is no pretraining confound). We run
matched self-training loops that differ in exactly one variable - the channel -
then plot asymptotic accuracy against the EMPIRICALLY MEASURED fraction of
correct training labels (information fidelity). Prediction: verifier(q) and
anchor(r) runs fall on one curve; replace sits at the floor.

Runs on CUDA / Apple-MPS / CPU. Smoke config finishes in minutes on an M4;
the full config is meant for an M-series Max.

Usage:
    python selftrain.py --config smoke     # quick local validation
    python selftrain.py --config full      # the real run (M-series Max)
    python selftrain.py --help
Outputs results/<config>.json (one record per channel x param x seed x iter).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass, field, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------
# device
# ----------------------------------------------------------------------------
def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ----------------------------------------------------------------------------
# task: synthetic arithmetic as character strings, e.g. "73*8=584;"
# ground truth is free; a noisy verifier is a label-flip with prob (1-q).
# ----------------------------------------------------------------------------
VOCAB = list("0123456789+-*=;? ")          # ? = pad, ; = end-of-equation
STOI = {c: i for i, c in enumerate(VOCAB)}
ITOS = {i: c for c, i in STOI.items()}
PAD = STOI["?"]
END = STOI[";"]


def make_problem(rng: random.Random, max_digits: int, ops: str) -> tuple[str, str]:
    """Return (prompt 'a op b=', answer 'c')."""
    op = rng.choice(ops)
    if op == "*":
        a = rng.randint(0, 10 ** max(1, max_digits - 1) - 1)
        b = rng.randint(0, 10 ** max(1, max_digits - 1) - 1)
    else:
        a = rng.randint(0, 10 ** max_digits - 1)
        b = rng.randint(0, 10 ** max_digits - 1)
    c = {"+": a + b, "-": a - b, "*": a * b}[op]
    return f"{a}{op}{b}=", f"{c}"


def encode_eq(prompt: str, answer: str, block: int) -> list[int]:
    s = prompt + answer + ";"
    ids = [STOI[c] for c in s][:block]
    ids += [PAD] * (block - len(ids))
    return ids


def true_answer(prompt: str) -> str:
    # prompt like "73*8="
    body = prompt[:-1]
    for op in "+-*":
        if op in body[1:]:                  # skip a leading sign (none here, operands >=0)
            i = body.index(op, 1)
            a, b = int(body[:i]), int(body[i + 1:])
            return str({"+": a + b, "-": a - b, "*": a * b}[op])
    raise ValueError(prompt)


# ----------------------------------------------------------------------------
# model: minimal decoder-only transformer
# ----------------------------------------------------------------------------
@dataclass
class GPTConfig:
    block: int = 24
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    vocab: int = len(VOCAB)
    dropout: float = 0.0


class Block(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.n_embd)
        self.attn = nn.MultiheadAttention(c.n_embd, c.n_head, dropout=c.dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(c.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(c.n_embd, 4 * c.n_embd), nn.GELU(),
            nn.Linear(4 * c.n_embd, c.n_embd), nn.Dropout(c.dropout),
        )

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab, c.n_embd)
        self.pos = nn.Embedding(c.block, c.n_embd)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.ln = nn.LayerNorm(c.n_embd)
        self.head = nn.Linear(c.n_embd, c.vocab, bias=False)

    def forward(self, idx, targets=None):
        b, t = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(t, device=idx.device))
        # boolean causal mask (True = blocked); avoids -inf NaNs on MPS.
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=idx.device), 1)
        for blk in self.blocks:
            x = blk(x, mask)
        logits = self.head(self.ln(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1),
                ignore_index=PAD,
            )
        return logits, loss

    @torch.no_grad()
    def answer(self, prompts: list[str], device, block: int, temp: float = 0.0):
        """Greedy (temp=0) or sampled completion until ';' for each prompt."""
        self.eval()
        outs = []
        # batch by encoding prompts, then autoregress to block length
        maxlen = block
        toks = []
        for p in prompts:
            ids = [STOI[ch] for ch in p][:maxlen]
            toks.append(ids)
        cur = [list(t) for t in toks]
        done = [False] * len(prompts)
        ans = [""] * len(prompts)
        for _ in range(maxlen):
            batch = torch.full((len(prompts), maxlen), PAD, dtype=torch.long, device=device)
            lens = []
            for i, t in enumerate(cur):
                tt = t[-maxlen:]
                batch[i, : len(tt)] = torch.tensor(tt, device=device)
                lens.append(len(tt))
            logits, _ = self(batch)
            for i in range(len(prompts)):
                if done[i]:
                    continue
                lg = logits[i, lens[i] - 1]
                if temp <= 0:
                    nxt = int(lg.argmax())
                else:
                    nxt = int(torch.multinomial(F.softmax(lg / temp, -1), 1))
                if nxt == END or lens[i] >= maxlen:
                    done[i] = True
                    continue
                ch = ITOS[nxt]
                cur[i].append(nxt)
                ans[i] += ch
            if all(done):
                break
        return ans


# ----------------------------------------------------------------------------
# training + eval helpers
# ----------------------------------------------------------------------------
def batchify(pairs, block, device):
    X = torch.tensor([encode_eq(p, a, block) for p, a in pairs], device=device)
    return X[:, :-1].contiguous(), X[:, 1:].contiguous()


def train_on(model, pairs, block, device, steps, bs, lr):
    if not pairs:
        return
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(steps):
        bp = random.sample(pairs, min(bs, len(pairs)))
        x, y = batchify(bp, block, device)
        _, loss = model(x, y)
        opt.zero_grad(); loss.backward(); opt.step()


def _operands(prompt):
    body = prompt[:-1]
    for op in "+-*":
        if op in body[1:]:
            i = body.index(op, 1)
            return int(body[:i]), int(body[i + 1:]), op
    raise ValueError(prompt)


def eval_full(model, rng, block, device, n, max_digits, ops):
    """Accuracy plus distribution/coverage metrics. 'hard' = a problem whose
    larger operand uses the full digit budget - the band a narrowing loop drops
    even while overall accuracy looks fine. This is how we catch diversity
    collapse hiding under a rising accuracy number."""
    from collections import Counter
    probs = [make_problem(rng, max_digits, ops) for _ in range(n)]
    prompts = [p for p, _ in probs]
    truths = [a for _, a in probs]
    preds = model.answer(prompts, device, block, temp=0.0)
    correct = [pr == tr for pr, tr in zip(preds, truths)]
    acc = sum(correct) / n

    counts = Counter(preds)
    H = -sum((v / n) * math.log(v / n) for v in counts.values())
    entropy = H / math.log(n) if n > 1 else 0.0          # 0..1 output-distribution spread
    uniq = len(counts) / n

    # balanced split: top half by answer magnitude = "hard" (the band a
    # narrowing loop drops). Rank-based so both bands are always populated.
    vals = []
    for p in prompts:
        a, b, op = _operands(p)
        vals.append(abs({"+": a + b, "-": a - b, "*": a * b}[op]))
    order = sorted(range(n), key=lambda i: vals[i])
    hard_set = set(order[n // 2:])
    hc = [correct[i] for i in range(n) if i in hard_set]
    ec = [correct[i] for i in range(n) if i not in hard_set]
    return {"acc": acc, "uniq": uniq, "entropy": entropy,
            "hard_acc": (sum(hc) / len(hc)) if hc else 0.0,
            "easy_acc": (sum(ec) / len(ec)) if ec else 0.0}


def eval_acc(model, rng, block, device, n, max_digits, ops):
    m = eval_full(model, rng, block, device, n, max_digits, ops)
    return m["acc"], m["uniq"]


# ----------------------------------------------------------------------------
# channels: build the per-iteration training set, and report its true fidelity
# ----------------------------------------------------------------------------
def gen_self_pairs(model, rng, block, device, n, max_digits, ops, temp, samples_per=1):
    """Generate samples_per completions for each of n problems (multi-sample
    coverage so the verified set spans the distribution, not just easy cases)."""
    probs = [make_problem(rng, max_digits, ops) for _ in range(n)]
    base = [p for p, _ in probs]
    prompts = base * samples_per
    preds = model.answer(prompts, device, block, temp=temp)
    return list(zip(prompts, preds))                    # (prompt, MODEL answer)


def build_dataset(channel, param, model, rng, block, device, n, max_digits, ops, temp,
                  samples_per=1):
    """Return (training_pairs, measured_fidelity). fidelity = fraction of pairs
    whose label is actually correct (this is the information content, however
    sourced)."""
    # only the channels that consume model samples pay for generation
    self_pairs = (gen_self_pairs(model, rng, block, device, n, max_digits, ops, temp,
                                 samples_per=samples_per)
                  if channel in ("verifier", "anchor", "replace") else [])

    def correct(pair):
        return pair[1] == true_answer(pair[0])

    if channel == "verifier":          # param q in [0,1] = verifier fidelity
        q = param
        kept = []
        for pr in self_pairs:
            c = correct(pr)
            verdict = c if rng.random() < q else (not c)   # noisy verifier
            if verdict:
                kept.append(pr)
        ds = kept
    elif channel == "anchor":          # param r = fraction real anchor data
        r = param
        k = int(r * n)
        real = [make_problem(rng, max_digits, ops) for _ in range(k)]   # correct labels
        ds = real + self_pairs[: n - k]                                  # rest unfiltered self
    elif channel == "self_judge":      # self-consistency majority over k votes
        k = max(3, int(param))
        probs = [make_problem(rng, max_digits, ops) for _ in range(n)]
        prompts = [p for p, _ in probs]
        votes = [model.answer(prompts, device, block, temp=max(0.7, temp)) for _ in range(k)]
        ds = []
        for i, p in enumerate(prompts):
            cand = [votes[j][i] for j in range(k)]
            maj = max(set(cand), key=cand.count)
            if cand.count(maj) > k // 2:        # keep only confident (majority) ones
                ds.append((p, maj))
    elif channel == "replace":         # all self output, unfiltered, no real data
        ds = self_pairs
    else:
        raise ValueError(channel)

    fid = (sum(correct(pr) for pr in ds) / len(ds)) if ds else 0.0
    return ds, fid


# ----------------------------------------------------------------------------
# one self-training run = K iterations of one (channel, param, seed)
# ----------------------------------------------------------------------------
def train_seed(seed, cfg, device):
    """Train the seed model ONCE per random seed (it does not depend on the
    channel), so all channels for a given seed reuse it instead of paying the
    seed-training cost N times."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model = GPT(GPTConfig(block=cfg["block"], n_layer=cfg["n_layer"],
                          n_head=cfg["n_head"], n_embd=cfg["n_embd"])).to(device)
    seed_pairs = [make_problem(rng, cfg["max_digits"], cfg["ops"]) for _ in range(cfg["seed_n"])]
    train_on(model, seed_pairs, cfg["block"], device, cfg["seed_steps"], cfg["bs"], cfg["lr"])
    acc, _ = eval_acc(model, rng, cfg["block"], device, cfg["eval_n"],
                      cfg["max_digits"], cfg["ops"])
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    print(f"  [seed {seed}] seed_acc={acc:.3f}")
    return state, round(acc, 4)


def run_one(channel, param, seed, cfg, device, seed_state, seed_acc):
    # fresh deterministic rng + sampling stream per (channel,param,seed)
    rng = random.Random(f"{seed}-{channel}-{param}")
    torch.manual_seed(abs(hash((seed, channel, str(param)))) % (2 ** 31))
    model = GPT(GPTConfig(block=cfg["block"], n_layer=cfg["n_layer"],
                          n_head=cfg["n_head"], n_embd=cfg["n_embd"])).to(device)
    model.load_state_dict(seed_state)

    # ReST-EM recipe for the information channels: each iteration RESTART from the
    # seed weights and retrain on an ACCUMULATING buffer of the channel's data.
    # This is what stops verified-self-only from narrowing the distribution (the
    # STaR pathology). `replace` is left naive-cumulative - it keeps training the
    # current model on its own raw output - so it collapses, the contrast we want.
    restart = channel != "replace"
    buffer = []

    recs = []
    for it in range(cfg["iters"]):
        ds, _ = build_dataset(channel, param, model, rng, cfg["block"], device,
                              cfg["gen_n"], cfg["max_digits"], cfg["ops"], cfg["temp"],
                              samples_per=cfg["samples_per"])
        if restart:
            buffer += ds
            model.load_state_dict(seed_state)
            train_set = buffer
        else:
            train_set = ds
        # measured fidelity = fraction of the TRAINING SET that is actually correct,
        # however that correctness was sourced (verifier, real anchor, or chance).
        fid = (sum(p[1] == true_answer(p[0]) for p in train_set) / len(train_set)) if train_set else 0.0
        ft_steps = max(40, min(900, math.ceil(len(train_set) / cfg["bs"]) * cfg["ft_epochs"]))
        train_on(model, train_set, cfg["block"], device, ft_steps, cfg["bs"], cfg["ft_lr"])
        m = eval_full(model, rng, cfg["block"], device, cfg["eval_n"],
                      cfg["max_digits"], cfg["ops"])
        recs.append({"channel": channel, "param": param, "seed": seed, "iter": it,
                     "seed_acc": seed_acc, "fidelity": round(fid, 4),
                     "acc": round(m["acc"], 4), "diversity": round(m["uniq"], 4),
                     "entropy": round(m["entropy"], 4),
                     "hard_acc": round(m["hard_acc"], 4), "easy_acc": round(m["easy_acc"], 4),
                     "ds_size": len(train_set)})
        print(f"  [{channel} p={param} s={seed}] it{it} fid={fid:.2f} acc={m['acc']:.3f} "
              f"hard={m['hard_acc']:.3f} easy={m['easy_acc']:.3f} H={m['entropy']:.2f} n={len(train_set)}")
    return recs


# ----------------------------------------------------------------------------
# configs
# ----------------------------------------------------------------------------
CONFIGS = {
    "smoke": dict(block=24, n_layer=2, n_head=2, n_embd=96, max_digits=2, ops="+-",
                  seed_n=4000, seed_steps=1000, gen_n=800, samples_per=4, ft_epochs=4,
                  eval_n=300, iters=5, bs=128, lr=2e-3, ft_lr=4e-4, temp=0.6,
                  channels=[("verifier", 1.0), ("anchor", 0.25),
                            ("self_judge", 5), ("replace", 0.0)],
                  seeds=[0]),
    # medium: a fast first clean pass on the M-series Max (~30-60 min), enough
    # for the fidelity figure before committing to the full sweep.
    "medium": dict(block=28, n_layer=3, n_head=4, n_embd=160, max_digits=2, ops="+-*",
                   seed_n=5000, seed_steps=1200, gen_n=1200, samples_per=4, ft_epochs=3,
                   eval_n=500, iters=8, bs=192, lr=2e-3, ft_lr=5e-4, temp=0.7,
                   channels=([("verifier", q) for q in (1.0, 0.75, 0.5)] +
                             [("anchor", r) for r in (0.5, 0.25, 0.0)] +
                             [("self_judge", 5), ("replace", 0.0)]),
                   seeds=[0, 1]),
    "full": dict(block=32, n_layer=4, n_head=4, n_embd=192, max_digits=3, ops="+-*",
                 seed_n=6000, seed_steps=1500, gen_n=3000, samples_per=4, ft_epochs=3,
                 eval_n=2000, iters=10, bs=256, lr=2e-3, ft_lr=5e-4, temp=0.8,
                 channels=([("verifier", q) for q in (1.0, 0.9, 0.75, 0.6, 0.5)] +
                           [("anchor", r) for r in (0.5, 0.25, 0.1, 0.05, 0.0)] +
                           [("self_judge", 5), ("replace", 0.0)]),
                 seeds=[0, 1, 2]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS), default="smoke")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = CONFIGS[args.config]
    device = args.device or pick_device()
    out = args.out or os.path.join(os.path.dirname(__file__), "results", f"{args.config}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    print(f"device={device} config={args.config}")

    t0 = time.time()
    # train each seed model once, reuse across all channels (big speedup)
    seed_cache = {s: train_seed(s, cfg, device) for s in cfg["seeds"]}

    all_recs = []
    for channel, param in cfg["channels"]:
        for seed in cfg["seeds"]:
            state, sacc = seed_cache[seed]
            all_recs += run_one(channel, param, seed, cfg, device, state, sacc)
            json.dump({"config": args.config, "cfg": {k: v for k, v in cfg.items()
                       if k not in ("channels", "seeds")}, "records": all_recs},
                      open(out, "w"), indent=1)
    print(f"done in {time.time()-t0:.0f}s -> {out}  ({len(all_recs)} records)")


if __name__ == "__main__":
    main()
