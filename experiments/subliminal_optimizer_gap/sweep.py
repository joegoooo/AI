"""Run the experiment grid. Results append to results.jsonl, and finished runs are skipped on restart.

    python sweep.py                  # everything
    python sweep.py ladder knob      # selected groups
"""

import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.multiprocessing as mp

from sublim import Mnist, Run, load_mnist, train_student, train_teacher

RESULTS = Path(__file__).parent / "results.jsonl"
SEEDS = range(100, 105)  # the pilot used 0-5
WIDTHS = (128, 512, 1024, 2048)  # 256 comes from the ladder
SGD_LRS = (0.03, 0.1, 0.3, 1.0, 3.0)
ADAPTIVE_LRS = (1e-4, 3e-4, 1e-3, 3e-3)
W1_LRS = (1.0, 3.0, 10.0, 30.0)
BASE_LR = 0.3  # SGD rate of the tensors that are not being turned up


def grid(group: str, seeds=SEEDS, **options) -> list[Run]:
    """Cartesian product of the list-valued options."""
    runs = [Run(group, seed=s) for s in seeds]
    for field, values in options.items():
        values = values if isinstance(values, (list, tuple)) else (values,)
        runs = [replace(r, **{field: v}) for r in runs for v in values]
    return runs


def boosted(group: str, lrs=W1_LRS, base: float = BASE_LR, **options) -> list[Run]:
    """SGD whose first layer alone gets a different learning rate."""
    return grid(group, opt="sgd", lr=base, mult=[f"W1={lr / base:.6g}" for lr in lrs], **options)


def build() -> dict[str, list[Run]]:
    few = SEEDS[:3]
    jobs = {
        # The original setting: five epochs over 60k images at batch 1024, Adam 3e-4.
        "replicate": grid("replicate", range(100, 110), opt="adam", lr=3e-4, batch=1024, steps=295, shared_init=[True, False]),
        # One ingredient at a time from SGD to Adam, plus SGD with constant per-tensor rates.
        "ladder": grid("ladder", opt=["sgd", "sgdm"], lr=SGD_LRS)
        + grid("ladder", opt=["global", "tensor", "adam"], lr=ADAPTIVE_LRS)
        + grid("ladder", opt="sgd", mult="balance", lr=ADAPTIVE_LRS),
        # Added after seeing the ladder: is SGD merely under-tuned by the coarse grid?
        "finer": grid("finer", opt=["sgd", "sgdm"], lr=[0.5, 0.7, 1.4, 2.0]),
        # SGD with exactly one weight matrix turned up.
        "knob": grid("knob", opt="sgd", lr=BASE_LR, mult=[f"{t}={c}" for t in ("W1", "W2", "Wa") for c in (3, 10, 30, 100)]),
        # Also added later: every layer near its own stability limit, with and without momentum.
        "combo": grid("combo", opt="sgd", lr=BASE_LR, mult=["W1=30,W2=3", "W1=30,W2=3,Wa=0.3"])
        + grid("combo", opt="sgdm", lr=1.0, mult=["W1=10", "W1=30", "W1=30,W2=3"]),
        "freeze": grid("freeze", opt="adam", lr=[3e-4, 1e-3], freeze=["W1,b1", "W2,b2", "Wa,ba"]),
        # Same questions when the teacher itself was trained with SGD.
        "teacher": [
            replace(r, teacher_opt="sgd", teacher_lr=TEACHER_SGD_LR)
            for r in grid("teacher", opt="sgd", lr=SGD_LRS) + grid("teacher", opt="adam", lr=ADAPTIVE_LRS) + boosted("teacher")
        ],
        # Ten times the steps.
        "long": grid("long", few, opt="sgd", lr=[0.1, 0.3, 1.0], steps=12000)
        + grid("long", few, opt="adam", lr=[1e-4, 3e-4], steps=12000),
    }
    for name, change in {"tanh": {"act": "tanh"}, "m10": {"m": 10}}.items():
        # Extended to five seeds and higher rates because the best tanh rates sat on the edge of the first grid.
        jobs[name] = (
            grid(name, opt="sgd", lr=SGD_LRS + (10.0, 30.0), **change)
            + grid(name, opt="adam", lr=ADAPTIVE_LRS, **change)
            + boosted(name, lrs=W1_LRS + (100.0,), **change)
        )
    # Prediction 8: at N = 1024 Adam itself falls behind. Does speeding up its first layer alone restore transfer?
    jobs["adamknob"] = grid("adamknob", few, width=1024, opt="adam", lr=[1e-4, 3e-4], mult=["W1=3", "W1=10", "W1=30"])
    # Prediction 9: is the wide Adam student misled by gradient noise? Four times the batch, same number of steps.
    jobs["batch"] = grid("batch", few, width=1024, batch=1024, opt="adam", lr=[3e-4, 1e-3]) + boosted(
        "batch", lrs=(10.0,), seeds=few, base=BASE_LR * 256 / 1024, width=1024, batch=1024)
    # Prediction 10: same batch of 1024, but only the 307,200 images that the batch-256 student saw, four times over.
    jobs["pool"] = grid("pool", few, width=1024, batch=1024, unique=1200 * 256, opt="adam", lr=3e-4)
    # Prediction 11: momentum without bias correction, as in torch.optim.SGD, starts gently and may stand a larger rate.
    jobs["heavyball"] = grid("heavyball", opt="heavyball", lr=[1.0, 2.0, 3.0, 5.0, 10.0])
    # Prediction 13: the momentum limit 2 (1 + beta) / ((1 - beta) curvature) at other widths; rates are 0.4, 0.8, 1.6 times it.
    jobs["hbwidth"] = [r for n, limit in ((128, 11.2), (512, 3.28), (1024, 1.79))
                       for r in grid("hbwidth", few, width=n, opt="heavyball", lr=[float(f"{f * limit:.3g}") for f in (0.4, 0.8, 1.6)])]
    # Prediction 14: momentum near its limit plus a faster first layer.
    jobs["hbknob"] = grid("hbknob", opt="heavyball", lr=[3.0, 5.0], mult=["W1=3", "W1=10"])
    jobs["hbwidth2048"] = grid("hbwidth", few, width=2048, opt="heavyball", lr=[0.7])  # 0.8 times its limit of 0.875
    # Fairness: SGD got many more settings than Adam, so give the normalized rules a finer grid around their best rate.
    jobs["fineradam"] = grid("fineradam", opt=["global", "tensor", "adam"], lr=[5e-4, 7e-4])
    # Prediction 12: repeat the normalized optimizers of the ladder, now recording the learning rate layer 1 really got.
    jobs["dose"] = grid("dose", opt=["global", "tensor", "adam"], lr=ADAPTIVE_LRS[:3])
    jobs["width256"] = boosted("width", width=256)
    for n in WIDTHS:
        jobs[f"width{n}"] = (
            grid("width", few, width=n, opt="sgd", lr=SGD_LRS)
            + grid("width", few, width=n, opt="adam", lr=ADAPTIVE_LRS)
            # The stiff directions sharpen in proportion to width, so the base rate shrinks with it.
            + boosted("width", seeds=few, base=BASE_LR * 256 / n, width=n)
        )
    return jobs


TEACHER_SGD_LR = 0.1
DATA: Mnist | None = None


def _teacher(run: Run) -> None:
    torch.set_num_threads(1)
    train_teacher(run, DATA)


def _student(run: Run) -> dict:
    torch.set_num_threads(1)
    return train_student(run, DATA, train_teacher(run, DATA))


def _round(x):
    if isinstance(x, float):
        return float(f"{x:.5g}")
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    return [_round(v) for v in x] if isinstance(x, list) else x


def main(groups: list[str]) -> None:
    global DATA
    torch.set_num_threads(1)
    DATA = load_mnist()
    for t in DATA:
        t.share_memory_()
    done, defaults = set(), asdict(Run(""))  # results written before a field existed used its default
    if RESULTS.exists():
        done = {json.dumps({**defaults, **json.loads(line)["run"]}, sort_keys=True) for line in RESULTS.open()}
    jobs = build()
    with mp.get_context("fork").Pool(4) as pool:
        for group in groups or jobs:
            runs = [r for r in jobs[group] if json.dumps(_round(asdict(r)), sort_keys=True) not in done]
            began = time.time()
            teachers = {(r.width, r.m, r.act, r.seed, r.teacher_opt, r.teacher_lr): r for r in runs}
            pool.map(_teacher, teachers.values(), chunksize=1)
            with RESULTS.open("a") as out:
                for result in pool.imap_unordered(_student, runs):
                    out.write(json.dumps(_round(result)) + "\n")
                    out.flush()
            print(f"{group}: {len(runs)} runs in {time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
