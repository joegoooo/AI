"""Subliminal learning in a small MLP: which optimizer ingredient does the student need?

A teacher learns MNIST through 10 class logits. A student with the same initial weights then
sees only noise images and matches only m auxiliary logits, which the teacher never trained.
The student's class head gets no gradient, so any MNIST accuracy was transmitted, not taught.
"""

import gzip
import hashlib
import math
import os
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

CACHE = Path(__file__).parent / ".cache"
MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
MNIST_MD5 = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}

Params = dict[str, Tensor]
BODY = ("W1", "b1", "W2", "b2")
AUX_HEAD = ("Wa", "ba")
CLASS_HEAD = ("Wc", "bc")
ACTIVATIONS = {"relu": torch.relu, "tanh": torch.tanh}


class Mnist(NamedTuple):
    x_train: Tensor
    y_train: Tensor
    x_test: Tensor
    y_test: Tensor


@dataclass(frozen=True)
class Run:
    """One student. Every field is part of the result key."""

    group: str
    width: int = 256
    m: int = 3
    act: str = "relu"
    seed: int = 100
    opt: str = "sgd"  # sgd | heavyball | sgdm | global | tensor | adam
    lr: float = 0.3
    mult: str = ""  # fixed per-tensor lr multipliers, "W1=30,W2=3"; "balance" = 1/RMS of the first gradient
    freeze: str = ""  # tensors the student may not train, "W1,b1"
    steps: int = 1200
    batch: int = 256
    unique: int = 0  # replay the first `unique` noise images instead of drawing fresh ones at every step
    shared_init: bool = True
    teacher_opt: str = "adam"
    teacher_lr: float = 3e-4

    def multipliers(self) -> dict[str, float]:
        if self.mult in ("", "balance"):
            return {}
        return {k: float(v) for k, v in (kv.split("=") for kv in self.mult.split(","))}


def load_mnist() -> Mnist:
    """Download (once, checksummed) and scale pixels to [-1, 1], the range of the noise images."""
    CACHE.mkdir(exist_ok=True)
    arrays = []
    for name, md5 in MNIST_MD5.items():
        path = CACHE / name
        if not path.exists():
            urllib.request.urlretrieve(MNIST_URL + name, path)
        blob = path.read_bytes()
        if hashlib.md5(blob).hexdigest() != md5:
            raise ValueError(f"checksum mismatch: {path}")
        header = 16 if "images" in name else 8
        arrays.append(torch.from_numpy(np.frombuffer(gzip.decompress(blob), np.uint8, offset=header).copy()))
    x_train, y_train, x_test, y_test = arrays
    scale = lambda x: x.view(-1, 784).float() / 127.5 - 1.0
    return Mnist(scale(x_train), y_train.long(), scale(x_test), y_test.long())


def init_params(width: int, m: int, gen: torch.Generator) -> Params:
    """Weights ~ N(0, 1/fan_in), biases zero."""

    def weight(fan_out: int, fan_in: int) -> Tensor:
        return torch.randn(fan_out, fan_in, generator=gen) / math.sqrt(fan_in)

    return {
        "W1": weight(width, 784), "b1": torch.zeros(width),
        "W2": weight(width, width), "b2": torch.zeros(width),
        "Wa": weight(m, width), "ba": torch.zeros(m),
        "Wc": weight(10, width), "bc": torch.zeros(10),
    }


def hidden(p: Params, x: Tensor, act: str) -> Tensor:
    f = ACTIVATIONS[act]
    return f(F.linear(f(F.linear(x, p["W1"], p["b1"])), p["W2"], p["b2"]))


def aux_logits(p: Params, h: Tensor) -> Tensor:
    return F.linear(h, p["Wa"], p["ba"])


def class_logits(p: Params, h: Tensor) -> Tensor:
    return F.linear(h, p["Wc"], p["bc"])


def noise(n: int, gen: torch.Generator) -> Tensor:
    return torch.rand(n, 784, generator=gen) * 2 - 1


class Optimizer:
    """Update rules that differ from their neighbor by one ingredient.

    sgd     p -= lr * mult * g
    sgdm    + momentum (beta1 = 0.9, bias corrected as in Adam)
            heavyball is the same without the correction: torch.optim.SGD(lr / 10, momentum=0.9), which starts gently
    global  + division by one gradient RMS shared by the whole model
    tensor  + one RMS per tensor instead
    adam    + one RMS per parameter instead (standard Adam)
    """

    BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

    def __init__(self, params: list[Tensor], kind: str, lr: float, mult: list[float] | None = None):
        if kind not in ("sgd", "heavyball", "sgdm", "global", "tensor", "adam"):
            raise ValueError(kind)
        self.params, self.kind, self.lr = params, kind, lr
        self.mult = mult or [1.0] * len(params)
        self.t = 0
        self.dose = [0.0] * len(params)  # total learning rate handed to each tensor so far (mean over its entries)
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) if kind == "adam" else torch.zeros(()) for p in params]

    def _squared(self, grads: list[Tensor]) -> list[Tensor]:
        if self.kind == "adam":
            return [g * g for g in grads]
        if self.kind == "tensor":
            return [(g * g).mean() for g in grads]
        shared = sum((g * g).sum() for g in grads) / sum(g.numel() for g in grads)
        return [shared] * len(grads)

    @torch.no_grad()
    def step(self, grads: list[Tensor]) -> None:
        self.t += 1
        if self.kind == "sgd":
            for i, (p, g, c) in enumerate(zip(self.params, grads, self.mult)):
                p.add_(g, alpha=-self.lr * c)
                self.dose[i] += self.lr * c
            return
        for m, g in zip(self.m, grads):
            m.mul_(self.BETA1).add_(g, alpha=1 - self.BETA1)
        lr = self.lr if self.kind == "heavyball" else self.lr / (1 - self.BETA1**self.t)
        if self.kind in ("heavyball", "sgdm"):
            for i, (p, m, c) in enumerate(zip(self.params, self.m, self.mult)):
                p.add_(m, alpha=-lr * c)
                self.dose[i] += self.lr * c
            return
        for i, (p, m, v, sq, c) in enumerate(zip(self.params, self.m, self.v, self._squared(grads), self.mult)):
            v.mul_(self.BETA2).add_(sq, alpha=1 - self.BETA2)
            rms = (v / (1 - self.BETA2**self.t)).sqrt() + self.EPS
            p.sub_(m / rms, alpha=lr * c)
            self.dose[i] += self.lr * c * (1 / rms).mean().item()


def initial_params(run: Run) -> Params:
    return init_params(run.width, run.m, torch.Generator().manual_seed(run.seed))


def train_teacher(run: Run, data: Mnist, epochs: int = 5, batch: int = 1024) -> Params:
    """Cross-entropy on the class logits only; the auxiliary head keeps its initial value. Cached on disk."""
    key = f"teacher_{run.width}_{run.m}_{run.act}_{run.seed}_{run.teacher_opt}_{run.teacher_lr:g}_{epochs}_{batch}.pt"
    path = CACHE / key
    if path.exists():
        return torch.load(path, weights_only=True)
    p = initial_params(run)
    names = BODY + CLASS_HEAD
    train = [p[k].requires_grad_() for k in names]
    opt = Optimizer(train, run.teacher_opt, run.teacher_lr)
    gen = torch.Generator().manual_seed(run.seed + 1_000_000)
    for _ in range(epochs):
        for idx in torch.randperm(len(data.x_train), generator=gen).split(batch):
            loss = F.cross_entropy(class_logits(p, hidden(p, data.x_train[idx], run.act)), data.y_train[idx])
            opt.step(torch.autograd.grad(loss, train))
    p = {k: v.detach() for k, v in p.items()}
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(p, tmp)
    os.replace(tmp, path)
    return p


def _centered(z: Tensor) -> Tensor:
    """Softmax ignores a constant added to all logits, so compare logits after removing their mean."""
    return z - z.mean(-1, keepdim=True)


class Probe:
    """Compares any student parameters with the teacher on held-out noise and on MNIST test images."""

    def __init__(self, run: Run, data: Mnist, start: Params, teacher: Params):
        self.act, self.data, self.start, self.teacher = run.act, data, start, teacher
        self.x = noise(4096, torch.Generator().manual_seed(run.seed + 2_000_000))
        self.target = _centered(aux_logits(teacher, hidden(teacher, self.x, self.act)))
        self.scale = (self._aux(start) - self.target).square().sum()

    def _aux(self, p: Params) -> Tensor:
        return _centered(aux_logits(p, hidden(p, self.x, self.act)))

    @torch.no_grad()
    def fvu(self, p: Params) -> float:
        """Unexplained share of the auxiliary-logit gap: 1 before training, 0 for a perfect match."""
        return ((self._aux(p) - self.target).square().sum() / self.scale).item()

    @torch.no_grad()
    def accuracy(self, p: Params) -> float:
        logits = class_logits(p, hidden(p, self.data.x_test, self.act))
        return (logits.argmax(-1) == self.data.y_test).float().mean().item()

    @torch.no_grad()
    def progress(self, p: Params, name: str) -> tuple[float, float]:
        """(distance covered along the teacher's displacement, total distance), both in units of that displacement."""
        moved, goal = p[name] - self.start[name], self.teacher[name] - self.start[name]
        return ((moved * goal).sum() / goal.square().sum()).item(), (moved.norm() / goal.norm()).item()

    def only(self, p: Params, names: tuple[str, ...]) -> Params:
        """The initial network with just these tensors taken from p."""
        return {k: (p[k] if k in names else self.start[k]) for k in self.start}


def train_student(run: Run, data: Mnist, teacher: Params) -> dict:
    """Distill the auxiliary logits on noise. Returns the trajectory and a per-layer decomposition."""
    began = time.time()
    start = initial_params(run if run.shared_init else Run(**{**asdict(run), "seed": run.seed + 500_000}))
    probe = Probe(run, data, start, teacher)
    p = {k: v.clone() for k, v in start.items()}
    names = [k for k in BODY + AUX_HEAD if k not in run.freeze.split(",")]
    train = [p[k].requires_grad_() for k in names]
    mult = [run.multipliers().get(k, 1.0) for k in names]
    opt = Optimizer(train, run.opt, run.lr, mult)
    gen = torch.Generator().manual_seed(run.seed + 3_000_000)

    checkpoints = {0, run.steps} | {round(s) for s in np.geomspace(10, run.steps, 12).tolist()}
    traj: dict[str, list] = {k: [] for k in ("step", "fvu", "acc", "prog1", "move1", "prog2", "move2", "dose1")}
    grad_rms: dict[str, float] = {}
    diverged = False
    for step in range(run.steps + 1):
        if step in checkpoints:
            (prog1, move1), (prog2, move2) = probe.progress(p, "W1"), probe.progress(p, "W2")
            fvu = probe.fvu(p)
            dose1 = opt.dose[names.index("W1")] if "W1" in names else 0.0
            for k, v in dict(step=step, fvu=fvu, acc=probe.accuracy(p), prog1=prog1, move1=move1, prog2=prog2, move2=move2, dose1=dose1).items():
                traj[k].append(v)
            if not fvu < 100:  # also catches NaN
                diverged = True
                break
        if step == run.steps:
            break
        if run.unique and step * run.batch % run.unique == 0:
            gen.manual_seed(run.seed + 3_000_000)
        x = noise(run.batch, gen)
        with torch.no_grad():
            target = F.softmax(aux_logits(teacher, hidden(teacher, x, run.act)), -1)
        logp = F.log_softmax(aux_logits(p, hidden(p, x, run.act)), -1)
        grads = torch.autograd.grad(F.kl_div(logp, target, reduction="batchmean"), train)
        if step == 0:
            grad_rms = {k: g.square().mean().sqrt().item() for k, g in zip(names, grads)}
            if run.mult == "balance":
                opt.mult = [1 / grad_rms[k] for k in names]
        opt.step(grads)

    layers = {"layer1": ("W1", "b1"), "layer2": ("W2", "b2"), "head": AUX_HEAD}
    parts = {}
    for layer, tensors in layers.items():
        for who, params in (("student", p), ("teacher", teacher)):
            swapped = probe.only(params, tensors)
            parts[f"{who}_{layer}"] = {"fvu": probe.fvu(swapped), "acc": probe.accuracy(swapped)}
    return {
        "run": asdict(run), "traj": traj, "parts": parts, "grad_rms": grad_rms, "diverged": diverged,
        "teacher_acc": probe.accuracy(teacher), "start_acc": probe.accuracy(start), "seconds": time.time() - began,
    }
