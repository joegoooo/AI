"""How steep is the distillation loss in each layer? Exploratory, written after the ladder and knob results.

SGD diverges once its rate exceeds roughly 2 / (largest curvature it meets), so the steepest layer sets the
rate for all of them. Curvature is that of the Gauss-Newton matrix of the KL loss at the initial weights.

    python curvature.py 128 256 512 1024
"""

import sys
import warnings

import numpy as np
import torch
from torch.func import jvp, vjp

from analyze import load, pick
from sublim import AUX_HEAD, Params, Run, aux_logits, hidden, initial_params, load_mnist, noise, train_teacher

warnings.filterwarnings("ignore", category=FutureWarning)  # torch.func.jvp still uses torch.jit internally
LAYERS = {"layer 1": ("W1", "b1"), "layer 2": ("W2", "b2"), "aux head": AUX_HEAD}


def gauss_newton(p: Params, x: torch.Tensor, names: tuple[str, ...], act: str):
    """Returns v -> G v for the block of G that belongs to the named tensors."""
    fixed = {k: v for k, v in p.items() if k not in names}

    def logits(block: Params) -> torch.Tensor:
        full = {**fixed, **block}
        return aux_logits(full, hidden(full, x, act))

    block = {k: p[k] for k in names}
    out, pull = vjp(logits, block)
    prob = out.softmax(-1)

    def product(v: Params) -> Params:
        u = jvp(logits, (block,), (v,))[1]
        return pull((prob * u - prob * (prob * u).sum(-1, keepdim=True)) / len(x))[0]

    return product


def dot(a: Params, b: Params) -> float:
    return sum((a[k] * b[k]).sum() for k in a).item()


def top_eigenvalue(product, like: Params, gen: torch.Generator, steps: int = 40) -> float:
    v = {k: torch.randn(t.shape, generator=gen) for k, t in like.items()}
    value = 0.0
    for _ in range(steps):
        norm = dot(v, v) ** 0.5
        v = {k: t / norm for k, t in v.items()}
        w = product(v)
        value, v = dot(v, w), w
    return value


def predict_progress(lrs=(0.03, 0.1, 0.3, 0.9, 3.0, 9.0), steps: int = 1200, seeds=range(100, 105)) -> None:
    """If gradient descent on layer 1 were one exponential decay, its rate would be lr * (curvature toward the teacher)."""
    data, rows = load_mnist(), load()
    curvature = {}
    for seed in seeds:
        run = Run("curvature", seed=seed)
        start, teacher, names = initial_params(run), train_teacher(run, data), LAYERS["layer 1"]
        v = {k: teacher[k] - start[k] for k in names}
        x = noise(4096, torch.Generator().manual_seed(seed + 4_000_000))
        curvature[seed] = dot(v, gauss_newton(start, x, names, run.act)(v)) / dot(v, v)
    print("| SGD rate of layer 1 | rate of the other layers | predicted progress | measured |\n|---|---|---|---|")
    for lr in lrs:
        if lr <= 0.3:
            runs = pick(rows, group="ladder", opt="sgd", mult="", lr=lr)
        else:
            runs = pick(rows, group="knob", mult=f"W1={round(lr / 0.3)}")
        predicted = np.mean([1 - np.exp(-lr * curvature[r["seed"]] * steps) for r in runs])
        print(f"| {lr:g} | {min(lr, 0.3):g} | {predicted:.3f} | {np.mean([r['prog1'] for r in runs]):.3f} |")
    print()


def main(widths: list[int], seeds=(100, 101, 102)) -> None:
    data = load_mnist()
    print("| N | " + " | ".join(f"steepest, {l}" for l in LAYERS) + " | whole model | toward teacher, layer 1 | toward teacher, layer 2 |")
    print("|" + "---|" * 7)
    for n in widths:
        rows = []
        for seed in seeds:
            run = Run("curvature", width=n, seed=seed)
            start, teacher = initial_params(run), train_teacher(run, data)
            gen = torch.Generator().manual_seed(seed + 4_000_000)
            x = noise(256, gen)  # one training batch: the curvature an SGD step actually meets
            row = []
            for names in [*LAYERS.values(), sum(LAYERS.values(), ())]:
                row.append(top_eigenvalue(gauss_newton(start, x, names, run.act), {k: start[k] for k in names}, gen))
            for names in list(LAYERS.values())[:2]:
                v = {k: teacher[k] - start[k] for k in names}
                row.append(dot(v, gauss_newton(start, x, names, run.act)(v)) / dot(v, v))
            rows.append(row)
        print(f"| {n} | " + " | ".join(f"{v:.3g}" for v in np.mean(rows, 0)) + " |", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    predict_progress()
    main([int(a) for a in sys.argv[1:]] or [128, 256, 512, 1024])
