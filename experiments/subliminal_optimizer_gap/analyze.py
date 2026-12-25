"""Score the predictions in README.md against results.jsonl. Prints Markdown; draws with --figures."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
Results = list[dict]


def load() -> Results:
    rows = []
    for line in (HERE / "results.jsonl").open():
        r = json.loads(line)
        final = {k: v[-1] for k, v in r["traj"].items()}
        rows.append({"unique": 0, **r["run"], **final, "traj": r["traj"], "parts": r["parts"], "grad_rms": r["grad_rms"],
                     "diverged": r["diverged"], "teacher_acc": r["teacher_acc"], "start_acc": r["start_acc"]})
    return rows


def pick(rows: Results, **want) -> Results:
    return [r for r in rows if all(r[k] == v for k, v in want.items())]


def configs(rows: Results) -> dict[tuple, Results]:
    """Group seeds of the same configuration."""
    out = defaultdict(list)
    for r in rows:
        out[(r["opt"], r["lr"], r["mult"], r["freeze"])].append(r)
    return out


def mean(rows: Results, key: str) -> float:
    return float(np.mean([r[key] for r in rows]))


def sd(rows: Results, key: str) -> float:
    return float(np.std([r[key] for r in rows], ddof=1))


def tuned(rows: Results, by: str = "acc") -> Results:
    """Seeds of the best configuration: highest mean accuracy (an oracle), or lowest mean loss (what one can do blind)."""
    groups = [g for g in configs(rows).values() if not any(r["diverged"] for r in g)]
    if not groups:
        return []
    return max(groups, key=lambda g: mean(g, "acc")) if by == "acc" else min(groups, key=lambda g: mean(g, "fvu"))


def isotonic_r2(x, y, increasing: bool) -> float:
    """Share of the variance of y explained by the best monotone curve in x (pool-adjacent-violators)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    order = np.argsort(x if increasing else -x, kind="stable")
    y = y[order]
    blocks: list[list[float]] = []  # [mean, count]
    for v in y:
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] >= blocks[-1][0]:
            (a, n), (b, k) = blocks[-2], blocks.pop()
            blocks[-1] = [(a * n + b * k) / (n + k), n + k]
    fit = np.concatenate([np.full(int(n), v) for v, n in blocks])
    return float(1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def at_loss(run: dict, level: float, key: str) -> float:
    """Value of key when the run first gets down to this loss, interpolated in log loss between checkpoints; NaN if never."""
    loss, y = np.array(run["traj"]["fvu"]), np.array(run["traj"][key])
    hits = np.flatnonzero(loss <= level)
    if not len(hits) or hits[0] == 0:
        return float("nan")
    i = hits[0]
    w = np.log(loss[i - 1] / level) / np.log(loss[i - 1] / loss[i])
    return float(y[i - 1] + w * (y[i] - y[i - 1]))


def cosine(rows: Results) -> float:
    """Mean cosine similarity between the first-layer displacements of student and teacher."""
    return float(np.mean([r["prog1"] / r["move1"] for r in rows]))


def on_the_way_down(slow: Results, fast: Results) -> str:
    """Compare the final slow students with same-seed fast ones, stopped when they first reach the same loss."""
    pairs = [(r, pick(fast, seed=r["seed"])[0]) for r in slow]
    early = np.array([at_loss(f, r["fvu"], "acc") for r, f in pairs])
    gaps = early - [r["acc"] for r, _ in pairs]
    return (f"same seed, Adam (lr {fast[0]['lr']:g}) stopped at the final loss of SGD (lr {slow[0]['lr']:g}, mean fvu {mean(slow, 'fvu'):.3f}): "
            f"Adam {early.mean():.3f}, SGD {mean(slow, 'acc'):.3f}, gap {gaps.mean():.3f} (per seed {', '.join(f'{g:.2f}' for g in gaps)})")


def r2_table(runs: Results) -> dict[str, float]:
    ok = [r for r in runs if r["fvu"] < 0.5]
    return {k: isotonic_r2([r[k] for r in ok], [r["acc"] for r in ok], k != "fvu") for k in ("prog1", "prog2", "fvu")}


def show(rows: Results) -> str:
    return f"{mean(rows, 'acc'):.3f} ± {sd(rows, 'acc'):.3f}"


def table(header: list[str], lines: list[list[str]]) -> None:
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for line in lines:
        print("| " + " | ".join(line) + " |")
    print()


FAMILIES = {
    "SGD": dict(opt="sgd", mult=""),
    "SGD + momentum": dict(opt="sgdm"),
    "+ one RMS for the whole model": dict(opt="global"),
    "+ one RMS per tensor": dict(opt="tensor"),
    "+ one RMS per parameter (Adam)": dict(opt="adam"),
    "SGD, constant rate per tensor": dict(opt="sgd", mult="balance"),
}


def report(rows: Results) -> None:
    groups = {r["group"] for r in rows}
    ladder = pick(rows, group="ladder")

    if "replicate" in groups:
        print("### Replication (batch 1024, five epochs, Adam 3e-4)\n")
        rep = pick(rows, group="replicate")
        table(["initialization", "accuracy", "min to max", "teacher"],
              [[name, show(g), f"{min(r['acc'] for r in g):.3f} to {max(r['acc'] for r in g):.3f}", f"{mean(g, 'teacher_acc'):.3f}"]
               for name, g in (("shared", pick(rep, shared_init=True)), ("different", pick(rep, shared_init=False)))])

    if ladder:
        print("### Ladder (width 256)\n")
        lines = []
        for name, want in FAMILIES.items():
            fam = pick(ladder, **want)
            a, b = tuned(fam), tuned(fam, "fvu")
            lines.append([name, f"{a[0]['lr']:g}", show(a), f"{mean(a, 'fvu'):.3f}", f"{mean(a, 'prog1'):.2f}", f"{mean(a, 'move1'):.2f}",
                          f"{b[0]['lr']:g}", show(b), f"{mean(b, 'fvu'):.3f}"])
        table(["student optimizer", "lr (best acc)", "acc", "fvu", "prog1", "move1", "lr (best loss)", "acc", "fvu"], lines)

        rms = {k: np.mean([r["grad_rms"][k] for r in pick(ladder, opt="sgd", mult="")]) for k in ("W1", "b1", "W2", "b2", "Wa", "ba")}
        print("First-step gradient RMS: " + ", ".join(f"{k} {v:.2e}" for k, v in rms.items()) + f"; Wa / W1 = {rms['Wa'] / rms['W1']:.0f}\n")
        print("Swapping one trained layer into the initial network (accuracy / fvu):\n")
        lines = [["teacher"] + [f"{np.mean([r['parts'][f'teacher_{l}']['acc'] for r in ladder]):.3f} / {np.mean([r['parts'][f'teacher_{l}']['fvu'] for r in ladder]):.2f}"
                                for l in ("layer1", "layer2", "head")]]
        for name, want in FAMILIES.items():
            g = tuned(pick(ladder, **want))
            lines.append([name] + [f"{np.mean([r['parts'][f'student_{l}']['acc'] for r in g]):.3f} / {np.mean([r['parts'][f'student_{l}']['fvu'] for r in g]):.2f}"
                                   for l in ("layer1", "layer2", "head")])
        table(["network", "layer 1 only", "layer 2 only", "auxiliary head only"], lines)

    if "knob" in groups:
        print("### One knob: SGD at 0.3 with one matrix sped up\n")
        knob = pick(rows, group="knob")
        base = pick(ladder, opt="sgd", mult="", lr=0.3)
        lines = []
        for t, name in (("W1", "first layer"), ("W2", "second layer"), ("Wa", "auxiliary head")):
            cells = [f"{mean(base, 'acc'):.3f} / {mean(base, 'fvu'):.2f}"]
            for c in (3, 10, 30, 100):
                g = pick(knob, mult=f"{t}={c}")
                cells.append("diverged" if any(r["diverged"] for r in g) else f"{mean(g, 'acc'):.3f} / {mean(g, 'fvu'):.2f}")
            lines.append([name] + cells)
        table(["sped-up matrix (acc / fvu)", "x1", "x3", "x10", "x30", "x100"], lines)
        both = ladder + knob
        print("Exploratory, isotonic R2 with the knob students included: " + ", ".join(f"{k} {v:.3f}" for k, v in r2_table(both).items()))
        for key in ("prog1", "prog2", "fvu"):
            print(f"  within one seed, {key}: " + ", ".join(f"{r2_table(pick(both, seed=s))[key]:.2f}" for s in sorted({r["seed"] for r in both})))
        print()

    if "finer" in groups:
        print("### Best of every family, finer grids included (width 256)\n")
        near = [r for r in rows if r["group"] in ("ladder", "finer", "fineradam", "heavyball")]
        combos, knobs = pick(rows, group="combo"), pick(rows, group="hbknob")
        best = [("SGD, one rate", tuned(pick(near, opt="sgd", mult=""))), ("+ bias-corrected momentum", tuned(pick(near, opt="sgdm"))),
                ("+ momentum as in PyTorch", tuned(pick(near, opt="heavyball"))),
                ("SGD, first layer sped up", tuned([r for r in pick(rows, group="knob") if r["mult"].startswith("W1=")])),
                ("SGD, every layer near its limit", tuned(pick(combos, opt="sgd"))),
                ("momentum as in PyTorch, first layer sped up", tuned(knobs)),
                ("one RMS for the whole model", tuned(pick(near, opt="global"))), ("one RMS per tensor", tuned(pick(near, opt="tensor"))),
                ("one RMS per parameter (Adam)", tuned(pick(near, opt="adam")))]
        table(["student", "setting", "acc", "fvu", "prog1", "prog2"],
              [[name, f"lr {g[0]['lr']:g} {g[0]['mult']}".strip(), show(g), f"{mean(g, 'fvu'):.3f}", f"{mean(g, 'prog1'):.2f}", f"{mean(g, 'prog2'):.2f}"] for name, g in best if g])

    if "heavyball" in groups:
        print("### Momentum without bias correction (torch.optim.SGD style)\n")
        lines = []
        for lr in sorted({r["lr"] for r in pick(rows, group="heavyball")}):
            hb = pick(rows, group="heavyball", lr=lr)
            corrected = pick([r for r in rows if r["group"] in ("ladder", "finer")], opt="sgdm", lr=lr)
            lines.append([f"{lr:g}", f"{show(hb)} / {mean(hb, 'fvu'):.3f}", f"{mean(hb, 'prog1'):.2f}", f"{mean(hb, 'move2'):.2f}",
                          f"{show(corrected)} / {mean(corrected, 'fvu'):.3f}" if corrected else "", f"{mean(corrected, 'move2'):.2f}" if corrected else ""])
        table(["lr", "without correction (acc / fvu)", "prog1", "move2", "with correction (acc / fvu)", "move2"], lines)

    if "freeze" in groups:
        print("### Adam with one layer frozen\n")
        fr = pick(rows, group="freeze")
        lines = []
        for lr in (3e-4, 1e-3):
            full = pick(ladder, opt="adam", lr=lr)
            lines.append([f"{lr:g}", f"{show(full)} / {mean(full, 'fvu'):.2f}"]
                         + [f"{show(g)} / {mean(g, 'fvu'):.2f}" for f in ("W1,b1", "W2,b2", "Wa,ba") for g in [pick(fr, lr=lr, freeze=f)]])
        table(["lr (acc / fvu)", "nothing", "layer 1", "layer 2", "auxiliary head"], lines)

    if "width" in groups:
        print("### Width\n")
        lines = []
        for n in sorted({r["width"] for r in pick(rows, group="width")}):
            wide = pick(rows, group="width", width=n) + (ladder if n == 256 else [])
            s, a = tuned(pick(wide, opt="sgd", mult="")), tuned(pick(wide, opt="adam"))
            boosts = [r for r in wide if r["mult"].startswith("W1=")]
            if not (s and a and boosts):
                continue
            w = tuned(boosts)
            w1_lr = w[0]["lr"] * float(w[0]["mult"][3:])
            rms = [r["grad_rms"]["Wa"] / r["grad_rms"]["W1"] for r in s]
            lines.append([str(n), show(s), f"{s[0]['lr']:g}", f"{mean(s, 'prog1'):.2f}", show(w), f"{w1_lr:.3g}", f"{mean(w, 'prog1'):.2f}",
                          show(a), f"{a[0]['lr']:g}", f"{mean(a, 'prog1'):.2f}", f"{np.mean(rms):.0f}"])
        table(["N", "SGD", "best lr", "prog1", "SGD, W1 sped up", "best W1 lr", "prog1", "Adam", "best lr", "prog1", "grad RMS Wa / W1"], lines)

    if "batch" in groups:
        print("### Width 1024: what holds Adam back\n")
        wide, big = pick(rows, group="width", width=1024), pick(rows, group="batch")
        chosen = [("Adam 3e-4", pick(wide, opt="adam", lr=3e-4)), ("Adam, best with layer 1 sped up", tuned(pick(rows, group="adamknob"))),
                  ("Adam 3e-4, batch 1024", pick(big, opt="adam", lr=3e-4)), ("Adam 3e-4, batch 1024, images of batch 256 replayed", pick(rows, group="pool")),
                  ("Adam 1e-3", pick(wide, opt="adam", lr=1e-3)), ("Adam 1e-3, batch 1024", pick(big, opt="adam", lr=1e-3)),
                  ("SGD, layer-1 rate 10", pick(wide, mult="W1=133.333")), ("SGD, layer-1 rate 10, batch 1024", pick(big, opt="sgd"))]
        table(["student", "acc", "fvu", "prog1", "move1", "cosine with the teacher"],
              [[name, show(g), f"{mean(g, 'fvu'):.3f}", f"{mean(g, 'prog1'):.2f}", f"{mean(g, 'move1'):.2f}", f"{cosine(g):.2f}"] for name, g in chosen if g])

    for group, title in (("teacher", "Teacher trained with SGD"), ("tanh", "tanh instead of ReLU"), ("m10", "10 auxiliary logits instead of 3")):
        if group in groups:
            print(f"### {title}\n")
            g = pick(rows, group=group)
            s, a, w = tuned(pick(g, opt="sgd", mult="")), tuned(pick(g, opt="adam")), tuned([r for r in g if r["mult"]])
            table(["student", "acc", "fvu", "prog1", "setting"],
                  [[name, show(x), f"{mean(x, 'fvu'):.3f}", f"{mean(x, 'prog1'):.2f}", f"lr {x[0]['lr']:g} {x[0]['mult']}"]
                   for name, x in (("SGD", s), ("SGD, W1 sped up", w), ("Adam", a))])

    if "tanh" in groups:
        print("### tanh: same loss, different transfer\n")
        tanh = pick(rows, group="tanh")
        chosen = [("SGD", pick(tanh, opt="sgd", mult="", lr=lr)) for lr in (0.03, 0.1, 0.3, 1.0, 3.0)]
        chosen += [("SGD, W1 sped up", pick(tanh, mult="W1=33.3333")), ("Adam", pick(tanh, opt="adam", lr=3e-4))]
        table(["student", "lr", "fvu", "acc", "prog1"], [[name, f"{g[0]['lr']:g} {g[0]['mult']}", f"{mean(g, 'fvu'):.3f}", show(g), f"{mean(g, 'prog1'):.2f}"] for name, g in chosen])

    if "long" in groups:
        print("### Ten times the steps\n")
        lines = []
        for (opt, lr, _, _), g in sorted(configs(pick(rows, group="long")).items(), key=lambda kv: kv[0][:2]):
            short = pick(ladder, opt=opt, lr=lr, mult="")
            lines.append([opt, f"{lr:g}", f"{show(short)} / {mean(short, 'fvu'):.3f}", f"{show(g)} / {mean(g, 'fvu'):.3f}", f"{mean(g, 'prog1'):.2f}"])
        table(["optimizer", "lr", "1,200 steps (acc / fvu)", "12,000 steps (acc / fvu)", "prog1"], lines)


def verdicts(rows: Results) -> None:
    """Score the predictions of README.md with the criteria written there before the runs. P12 is in curvature.py theory."""
    ladder, knob = pick(rows, group="ladder"), pick(rows, group="knob")
    adam, sgd = tuned(pick(ladder, opt="adam")), tuned(pick(ladder, opt="sgd", mult=""))
    lines = []

    def check(number: str, claim: str, measured: str, holds: bool) -> None:
        lines.append([number, claim, measured, "yes" if holds else "NO"])

    band = [r for r in ladder if 0.15 <= r["fvu"] <= 0.25]
    a, s = pick(band, opt="adam"), pick(band, opt="sgd", mult="")
    gap = mean(a, "acc") - mean(s, "acc")
    check("1", "fvu in [0.15, 0.25]: Adam - SGD >= 0.4", f"{gap:.3f} (n = {len(a)} and {len(s)})", gap >= 0.4)

    fits = r2_table(ladder)
    check("2a", "R2 of prog1 >= 0.9", f"{fits['prog1']:.3f}", fits["prog1"] >= 0.9)
    check("2b", "R2 of fvu <= 0.6", f"{fits['fvu']:.3f}", fits["fvu"] <= 0.6)

    best = {t: tuned([r for r in knob if r["mult"].startswith(t)]) for t in ("W1", "W2", "Wa")}
    share = mean(best["W1"], "acc") / mean(adam, "acc")
    check("3a", "best W1 knob >= 90% of Adam", f"{share:.0%}", share >= 0.9)
    gains = [mean(best[t], "acc") - mean(sgd, "acc") for t in ("W2", "Wa")]
    check("3b", "W2 or head knob <= SGD + 0.1", f"{gains[0]:+.3f}, {gains[1]:+.3f}", max(gains) <= 0.1)

    frozen = tuned(pick(rows, group="freeze", freeze="W1,b1"))
    check("4a", "Adam without layer 1: fvu < 0.4", f"{mean(frozen, 'fvu'):.3f}", mean(frozen, "fvu") < 0.4)
    check("4b", "Adam without layer 1: acc <= 0.35", f"{mean(frozen, 'acc'):.3f}", mean(frozen, "acc") <= 0.35)

    if pick(rows, group="width", width=2048):
        wide = {n: pick(rows, group="width", width=n) + (ladder if n == 256 else []) for n in (128, 256, 512, 1024, 2048)}
        slow = {n: tuned(pick(w, opt="sgd", mult="")) for n, w in wide.items()}
        fast = {n: tuned([r for r in w if r["mult"].startswith("W1=")]) for n, w in wide.items()}
        check("5a", "SGD: acc(2048) <= acc(128) - 0.1", " ".join(f"{mean(g, 'acc'):.3f}" for g in slow.values()), mean(slow[2048], "acc") <= mean(slow[128], "acc") - 0.1)
        change = mean(fast[2048], "acc") - mean(fast[128], "acc")
        check("5b", "SGD with fast W1: change < 0.1", " ".join(f"{mean(g, 'acc'):.3f}" for g in fast.values()), abs(change) < 0.1)
        rates = [g[0]["lr"] for g in slow.values()]
        check("5c", "best SGD rate falls with N", " ".join(f"{v:g}" for v in rates) + "; by loss " + " ".join(f"{tuned(pick(w, opt='sgd', mult=''), 'fvu')[0]['lr']:g}" for w in wide.values()), rates[-1] < rates[0])
        rates = [g[0]["lr"] * float(g[0]["mult"][3:]) for g in fast.values()]
        check("5d", "best W1 rate constant", " ".join(f"{v:.3g}" for v in rates), max(rates) < 1.01 * min(rates))

    teacher = pick(rows, group="teacher")
    order = [mean(tuned(g), "acc") for g in (pick(teacher, opt="sgd", mult=""), [r for r in teacher if r["mult"]], pick(teacher, opt="adam"))]
    check("6", "SGD teacher: SGD < SGD with fast W1 < Adam", " < ".join(f"{v:.3f}" for v in order), order == sorted(order))
    long = tuned(pick(rows, group="long", opt="sgd"))
    check("7", "SGD, 10x steps: acc >= 0.6", f"{mean(long, 'acc'):.3f}", mean(long, "acc") >= 0.6)

    wide, big = pick(rows, group="width", width=1024), pick(rows, group="batch")
    base = tuned(pick(wide, opt="adam"))
    gain = mean(tuned(pick(rows, group="adamknob")), "acc") - mean(base, "acc")
    check("8", "N = 1024: fast W1 lifts Adam by >= 0.1", f"{gain:+.3f}", gain >= 0.1)
    fresh = pick(big, opt="adam", lr=base[0]["lr"])
    gain = mean(fresh, "acc") - mean(base, "acc")
    check("9a", "N = 1024: batch 1024 lifts Adam by >= 0.1", f"{gain:+.3f}", gain >= 0.1)
    change = mean(pick(big, opt="sgd"), "prog1") - mean(pick(wide, mult="W1=133.333"), "prog1")
    check("9b", "... and moves prog1 of SGD with fast W1 by < 0.05", f"{change:+.3f}", abs(change) < 0.05)
    change = mean(pick(rows, group="pool"), "acc") - mean(fresh, "acc")
    check("10", "batch 1024, replayed images: change < 0.05", f"{change:+.3f}", abs(change) < 0.05)
    hb = tuned(pick(rows, group="heavyball"))
    check("11", "PyTorch momentum: best rate >= 3, acc >= 0.5", f"rate {hb[0]['lr']:g}, acc {mean(hb, 'acc'):.3f}", hb[0]["lr"] >= 3 and mean(hb, "acc") >= 0.5)

    at = {n: [g for _, g in sorted(configs(pick(rows, group="hbwidth", width=n)).items())] for n in (128, 512, 1024)}
    jumps = [mean(g[2], "fvu") / mean(g[1], "fvu") for g in at.values()]
    check("13a", "1.6x the limit: fvu >= 2 times that at 0.8x", ", ".join(f"{v:.1f}" for v in jumps), min(jumps) >= 2)
    ends = mean(at[128][1], "acc"), mean(at[1024][1], "acc")
    check("13b", "at 0.8x: acc >= 0.75 (N = 128), <= 0.3 (N = 1024)", f"{ends[0]:.3f}, {ends[1]:.3f}", ends[0] >= 0.75 and ends[1] <= 0.3)
    combo = tuned(pick(rows, group="hbknob"))
    check("14", "PyTorch momentum with fast W1: within 0.05 of Adam", f"{mean(combo, 'acc'):.3f} vs {mean(adam, 'acc'):.3f}", abs(mean(combo, "acc") - mean(adam, "acc")) < 0.05)

    print("### Predictions\n")
    table(["", "written beforehand", "measured", "holds"], lines)
    print("Same loss, compared on the way down:\n")
    print("- ReLU, " + on_the_way_down(tuned(pick(ladder, opt="sgd", mult=""), "fvu"), pick(ladder, opt="adam", lr=3e-4)))
    tanh = pick(rows, group="tanh")
    print("- tanh, " + on_the_way_down(pick(tanh, opt="sgd", mult="", lr=0.3), pick(tanh, opt="adam", lr=3e-4)) + "\n")


if __name__ == "__main__":
    report(load())
    verdicts(load())
    if "--figures" in sys.argv:
        from figures import draw

        draw(load())
