"""Why one learning rate starves the first layer. Exploratory, written after the ladder and knob results.

Curvature means the Gauss-Newton matrix of the distillation loss at the initial weights. The steepest direction
caps the SGD rate at about 2 / curvature; a direction of curvature c is learned after about 1 / (rate * c) steps.

    python curvature.py steepness 128 256 512 1024 2048    # steepest direction of each layer
    python curvature.py theory                        # predict first-layer progress of SGD without training
"""

import sys
import warnings

import numpy as np
import torch
from torch.func import jvp, vjp

from analyze import Results, configs, load, pick, tuned
from sublim import ACTIVATIONS, AUX_HEAD, BODY, Mnist, Params, Run, aux_logits, hidden, initial_params, load_mnist, noise, train_teacher

warnings.filterwarnings("ignore", category=FutureWarning)  # torch.func.jvp still uses torch.jit internally
LAYERS = {"layer 1": ("W1", "b1"), "layer 2": ("W2", "b2"), "auxiliary head": AUX_HEAD}
SEEDS = range(100, 105)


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


def top_eigenvalue(product, like: Params, gen: torch.Generator, steps: int = 30) -> float:
    v = {k: torch.randn(t.shape, generator=gen) for k, t in like.items()}
    value = 0.0
    for _ in range(steps):
        norm = dot(v, v) ** 0.5
        v = {k: t / norm for k, t in v.items()}
        w = product(v)
        value, v = dot(v, w), w
    return value


def steepness(widths: list[int], acts=("relu",), seeds=SEEDS[:3]) -> None:
    """Measured on one training batch, which is the curvature an SGD step actually meets."""
    print("| activation | N | " + " | ".join(LAYERS) + " | whole model | rate limit, whole model | rate limit, layer 1 |\n" + "|---" * 8 + "|")
    for act in acts:
        for n in widths:
            rows = []
            for seed in seeds:
                p = initial_params(Run("curvature", width=n, act=act, seed=seed))
                gen = torch.Generator().manual_seed(seed + 4_000_000)
                x = noise(256, gen)
                blocks = [*LAYERS.values(), sum(LAYERS.values(), ())]
                rows.append([top_eigenvalue(gauss_newton(p, x, b, act), {k: p[k] for k in b}, gen) for b in blocks])
            m = np.mean(rows, 0)
            print(f"| {act} | {n} | " + " | ".join(f"{v:.2f}" for v in m) + f" | {2 / m[-1]:.2f} | {2 / m[0]:.1f} |", flush=True)
    print()


def constant_rates(r: dict) -> dict[str, float]:
    """Learning rate of each tensor in a run of sgd, sgdm, or heavyball."""
    names = BODY + AUX_HEAD
    if r["mult"] == "balance":
        return {k: r["lr"] / r["grad_rms"][k] for k in names}
    scale = {k: float(v) for k, v in (kv.split("=") for kv in r["mult"].split(",") if kv)}
    return {k: r["lr"] * scale.get(k, 1.0) for k in names}


def rate_over_limit(r: dict) -> float:
    """How far the constant rates of a run exceed what the initial curvature allows; steps are unstable above 1.

    A step multiplies the error by 1 - DG, D = the rates, so the largest eigenvalue of sqrt(D) G sqrt(D) must stay
    below 2, or below 2 (1 + beta) / (1 - beta) with momentum. Bias-corrected momentum opens with a full plain step.
    """
    p = initial_params(Run("limit", width=r["width"], m=r["m"], act=r["act"], seed=r["seed"]))
    gen = torch.Generator().manual_seed(r["seed"] + 4_000_000)
    root = {k: v**0.5 for k, v in constant_rates(r).items()}
    product = gauss_newton(p, noise(r["batch"], gen), tuple(root), r["act"])

    def scaled(v: Params) -> Params:
        w = product({k: root[k] * t for k, t in v.items()})
        return {k: root[k] * t for k, t in w.items()}

    limit = 2 * 1.9 / 0.1 if r["opt"] == "heavyball" else 2
    return top_eigenvalue(scaled, {k: p[k] for k in root}, gen) / limit


@torch.no_grad()
def first_layer_spectrum(run: Run, data: Mnist, samples: int = 32768) -> tuple[np.ndarray, np.ndarray]:
    """Curvatures of the first layer, and the share of the teacher's squared displacement found at each of them.

    Noise pixels are independent with variance 1/3, so the first-layer curvature is close to M ⊗ I/3, where M is the
    N x N second moment of the loss-weighted backward signal at the first pre-activation. Only M needs decomposing.
    """
    p, teacher, f = initial_params(run), train_teacher(run, data), ACTIVATIONS[run.act]
    gen = torch.Generator().manual_seed(run.seed + 5_000_000)
    moment, chunk = torch.zeros(run.width, run.width), 4096
    for _ in range(samples // chunk):
        z1 = noise(chunk, gen) @ p["W1"].T + p["b1"]
        z2 = f(z1) @ p["W2"].T + p["b2"]
        d1, d2 = ((z > 0).float() if run.act == "relu" else 1 - f(z) ** 2 for z in (z1, z2))
        q = (f(z2) @ p["Wa"].T + p["ba"]).softmax(-1)
        for a in range(run.m):  # softmax Hessian = C'C, one row of C at a time
            c = -q.clone()
            c[:, a] += 1
            back = ((c * q[:, a : a + 1].sqrt()) @ p["Wa"] * d2 @ p["W2"]) * d1
            moment += back.T @ back / samples
    values, vectors = torch.linalg.eigh(moment)
    share = (vectors.T @ (teacher["W1"] - p["W1"])).square().sum(1)
    return values.clamp(min=0).numpy() / 3, (share / share.sum()).numpy()


def predicted_progress(spectrum: tuple[np.ndarray, np.ndarray], rate: float, steps: int) -> float:
    """Each direction closes a fraction rate * curvature of its remaining distance per step."""
    curvature, share = spectrum
    return float((share * (1 - np.clip(1 - rate * curvature, 0, 1) ** steps)).sum())


def progress_from_dose(spectrum: tuple[np.ndarray, np.ndarray], dose: float) -> float:
    """The same for a rate that changes during training: only its sum over the steps matters when single steps are small."""
    curvature, share = spectrum
    return float((share * (1 - np.exp(-curvature * dose))).sum())


def layer1_rate(r: dict) -> float:
    return constant_rates(r)["W1"]


def layer1_dose(r: dict) -> float:
    """Total learning rate handed to the first layer; recorded for normalized optimizers, implied for the others."""
    return r["dose1"] if r["opt"] in ("global", "tensor", "adam") else layer1_rate(r) * r["steps"]


def theory(rows: Results) -> None:
    data, cache = load_mnist(), {}

    def spectrum(r: dict) -> tuple[np.ndarray, np.ndarray]:
        key = (r["width"], r["act"], r["seed"])
        if key not in cache:
            cache[key] = first_layer_spectrum(Run("theory", width=r["width"], act=r["act"], seed=r["seed"]), data)
        return cache[key]

    def predict(r: dict) -> float:
        return predicted_progress(spectrum(r), layer1_rate(r), r["steps"])

    def line(label: str, runs: Results) -> None:
        print(f"| {label} | {layer1_rate(runs[0]):.3g} | {np.mean([predict(r) for r in runs]):.3f} | {np.mean([r['prog1'] for r in runs]):.3f} | {np.mean([r['acc'] for r in runs]):.3f} |", flush=True)

    print("| students (SGD) | layer-1 rate | progress predicted | measured | accuracy |\n" + "|---" * 5 + "|")
    ladder, knob, tanh = pick(rows, group="ladder", opt="sgd", mult=""), pick(rows, group="knob"), pick(rows, group="tanh", opt="sgd")
    for lr in (0.03, 0.1, 0.3):
        line("ReLU, N = 256, one rate", pick(ladder, lr=lr))
    for c in (3, 10, 30):
        line("ReLU, N = 256, layer 1 sped up", pick(knob, mult=f"W1={c}"))
    for lr in (0.03, 0.1, 0.3, 1.0):
        line("tanh, N = 256, one rate", pick(tanh, lr=lr, mult=""))
    for m in ("W1=10", "W1=33.3333"):
        line("tanh, N = 256, layer 1 sped up", pick(tanh, mult=m))
    for r in sorted({(r["lr"], r["steps"]) for r in pick(rows, group="long", opt="sgd")}):
        line(f"ReLU, N = 256, {r[1]:,} steps", pick(rows, group="long", opt="sgd", lr=r[0]))
    for n in sorted({r["width"] for r in pick(rows, group="width")} - {256}):
        wide = pick(rows, group="width", width=n, opt="sgd")
        line(f"ReLU, N = {n}, best single rate", tuned(pick(wide, mult="")))
        line(f"ReLU, N = {n}, best layer-1 rate", tuned([r for r in wide if r["mult"]]))

    print("\n| students (one or more RMS) | lr | total layer-1 rate / steps | progress predicted | measured | accuracy |\n" + "|---" * 6 + "|")
    errors = []
    for (opt, lr, _, _), g in sorted(configs(pick(rows, group="dose") + pick(rows, group="fineradam")).items()):
        predicted, measured = np.mean([progress_from_dose(spectrum(r), r["dose1"]) for r in g]), np.mean([r["prog1"] for r in g])
        print(f"| {opt} | {lr:g} | {np.mean([r['dose1'] / r['steps'] for r in g]):.1f} | {predicted:.3f} | {measured:.3f} | {np.mean([r['acc'] for r in g]):.3f} |")
        if opt != "adam" and g[0]["group"] == "dose":
            errors.append(abs(predicted - measured))
    print(f"\nPrediction 12: largest of {len(errors)} errors for global and tensor is {max(errors):.3f} [predicted < 0.1]: {'yes' if max(errors) < 0.1 else 'NO'}\n")


if __name__ == "__main__":
    command, *args = sys.argv[1:] or ["theory"]
    if command == "theory":
        theory(load())
    else:
        steepness([int(a) for a in args] or [128, 256, 512, 1024, 2048])
        steepness([256], ("tanh",))
