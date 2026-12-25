"""Four figures: transfer lags the loss, first-layer progress tracks it better, one curve covers every optimizer, and what width does."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator

from analyze import Results, configs, isotonic_r2, mean, pick, tuned

OUT = Path(__file__).parent / "figures"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": AXIS, "axes.linewidth": 1, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})


def accuracy_axis(ax) -> None:
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.axhline(0.1, color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1)


def log_ticks(ax, ticks, labels) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(labels)


def trajectories(rows: Results) -> None:
    """Loss (top) and accuracy (bottom) during training, for ReLU (left) and tanh (right)."""
    tanh = pick(rows, group="tanh")
    columns = {
        "ReLU": (pick(rows, group="ladder", opt="sgd", mult="", lr=0.3), pick(rows, group="knob", mult="W1=30"), pick(rows, group="ladder", opt="adam", lr=3e-4)),
        "tanh": (pick(tanh, opt="sgd", mult="", lr=0.3), pick(tanh, mult="W1=33.3333"), pick(tanh, opt="adam", lr=3e-4)),
    }
    names = (("SGD, one rate (0.3)", BLUE), ("SGD, first layer about 30 times faster", ORANGE), ("Adam (0.0003)", AQUA))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey="row")
    for column, (act, groups) in enumerate(columns.items()):
        for row, key in enumerate(("fvu", "acc")):
            ax = axes[row, column]
            if key == "acc":
                accuracy_axis(ax)
            else:
                ax.set_ylim(0, 1)
                ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
            for group, (name, color) in zip(groups, names):
                x = np.array(group[0]["traj"]["step"][1:])
                y = np.array([r["traj"][key][1:] for r in group])
                ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.1, lw=0, zorder=2)
                ax.plot(x, y.mean(0), color=color, lw=2, solid_capstyle="round", label=name, zorder=3)
            log_ticks(ax, [10, 30, 100, 300, 1000], ["10", "30", "100", "300", "1,000"])
            ax.tick_params(axis="x", pad=7)
            ax.set_xlim(10, 1200)
        axes[0, column].set_title(f"{act} network")
        axes[1, column].set_xlabel("Training step")
    axes[0, 0].set_ylabel("Unexplained share (loss)")
    axes[1, 0].set_ylabel("Student accuracy on MNIST")
    axes[1, 0].text(11, 0.085, "chance 10%", color=MUTED, fontsize=10, va="top")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, handletextpad=0.6, columnspacing=2.4)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=3, h_pad=2)
    fig.savefig(OUT / "trajectories.png", dpi=200)
    plt.close(fig)


def loss_versus_progress(rows: Results) -> None:
    kept = [r for r in pick(rows, group="ladder") if r["fvu"] < 0.5]
    family = {
        "One rate for the whole model": (BLUE, lambda r: r["opt"] in ("sgd", "sgdm", "global") and not r["mult"]),
        "Constant rate per layer (SGD)": (ORANGE, lambda r: r["mult"] == "balance"),
        "Rate scaled per layer or parameter (Adam)": (AQUA, lambda r: r["opt"] in ("tensor", "adam")),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    panels = (("fvu", "Matching the loss does not match the transfer", "Unexplained share of the distillation target (loss)"),
              ("prog1", "First-layer progress tracks it better", "Progress of the first layer toward the teacher"))
    for ax, (key, title, label) in zip(axes, panels):
        accuracy_axis(ax)
        for name, (color, member) in family.items():
            group = [r for r in kept if member(r)]
            ax.scatter([r[key] for r in group], [r["acc"] for r in group], s=46, color=color, edgecolor="white", lw=1.2, label=name, zorder=3)
        r2 = isotonic_r2([r[key] for r in kept], [r["acc"] for r in kept], key != "fvu")
        ax.set_title(f"{title}\n", pad=4)
        ax.text(0, 1.02, f"best monotone curve explains {r2:.0%} of the variance", transform=ax.transAxes, color=MUTED, fontsize=10.5)
        ax.set_xlabel(label)
    log_ticks(axes[0], [0.05, 0.1, 0.2, 0.4], ["5%", "10%", "20%", "40%"])
    axes[0].set_ylabel("Student accuracy on MNIST (never trained)")
    axes[1].text(axes[1].get_xlim()[1], 0.112, "chance 10%", color=MUTED, fontsize=10, ha="right", va="bottom")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, handletextpad=0.3, columnspacing=2)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=3)
    fig.savefig(OUT / "loss_vs_progress.png", dpi=200)
    plt.close(fig)


def one_curve(rows: Results) -> None:
    """Every N = 256 ReLU optimizer, reduced to the average learning rate it handed to the first layer."""
    from curvature import first_layer_spectrum, layer1_dose, progress_from_dose, rate_over_limit
    from sublim import Run, load_mnist

    names = ("ladder", "finer", "heavyball", "knob", "combo", "hbknob", "dose")
    pool = [r for r in rows if r["group"] in names and not (r["group"] == "ladder" and r["opt"] in ("global", "tensor", "adam"))]
    pool = [g for g in configs(pool).values() if mean(g, "fvu") < 1]
    normalized = lambda r: r["opt"] in ("global", "tensor", "adam")
    family = {
        "SGD, one rate (with or without momentum)": (BLUE, lambda r: not normalized(r) and not r["mult"]),
        "SGD, constant rate per layer": (ORANGE, lambda r: not normalized(r) and r["mult"]),
        "Rate divided by gradient size (Adam and simpler versions)": (AQUA, normalized),
    }
    x = np.geomspace(0.02, 60, 100)
    spectra = [first_layer_spectrum(Run("figure", seed=s), load_mnist()) for s in sorted({r["seed"] for g in pool for r in g})]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3))
    axes[0].plot(x, [np.mean([progress_from_dose(s, 1200 * v) for s in spectra]) for v in x], color=INK, lw=2, zorder=2)
    axes[0].text(0.62, 0.2, "predicted from the\ninitial network,\nnothing fitted", color=INK, fontsize=10.5, ha="right", va="bottom")
    for name, (color, member) in family.items():
        for g in pool:
            if not member(g[0]):
                continue
            stable = normalized(g[0]) or rate_over_limit(g[0]) <= 1
            rate = np.mean([layer1_dose(r) / r["steps"] for r in g])
            for ax, key in zip(axes, ("prog1", "acc")):
                ax.scatter(rate, mean(g, key), s=52, color=color if stable else "white", edgecolor="white" if stable else color, lw=1.2 if stable else 1.8, zorder=4 if stable else 3, clip_on=False)
    axes[0].set_ylim(0, 1.3)
    axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0, 1.25], ["0%", "25%", "50%", "75%", "100%", "125%"])
    axes[0].set_ylabel("Progress of the first layer toward the teacher")
    axes[0].set_title("Layer 1's learning rate sets how far it gets")
    accuracy_axis(axes[1])
    axes[1].set_ylabel("Student accuracy on MNIST")
    axes[1].set_title("and how much ability is transmitted")
    axes[1].text(0.022, 0.085, "chance 10%", color=MUTED, fontsize=10, va="top")
    for ax in axes:
        log_ticks(ax, [0.03, 0.1, 0.3, 1, 3, 10, 30], ["0.03", "0.1", "0.3", "1", "3", "10", "30"])
        ax.set_xlim(0.02, 60)
        ax.set_xlabel("Average learning rate received by the first layer")
    handles = [plt.Line2D([], [], ls="", marker="o", ms=8, color=color, mec="white", label=name) for name, (color, _) in family.items()]
    handles.append(plt.Line2D([], [], ls="", marker="o", ms=7.5, color="white", mec=MUTED, mew=1.8, label="Hollow: above the stability limit at initialization"))
    fig.legend(handles=handles, loc="lower center", ncol=2, handletextpad=0.3, columnspacing=2)
    fig.tight_layout(rect=(0, 0.11, 1, 1), w_pad=3)
    fig.savefig(OUT / "one_curve.png", dpi=200)
    plt.close(fig)


def line(ax, x, groups: list[Results], color: str, label: str, end: str = "", dy: float = 0) -> None:
    y = np.array([mean(g, "acc") for g in groups])
    lo, hi = (np.array([f([r["acc"] for r in g]) for g in groups]) for f in (min, max))
    ax.fill_between(x, lo, hi, color=color, alpha=0.1, lw=0, zorder=2)
    ax.plot(x, y, color=color, lw=2, marker="o", ms=8, mec="white", mew=1.5, solid_capstyle="round", label=label, zorder=3)
    if end:
        ax.annotate(end, (x[-1], y[-1]), xytext=(10, dy), textcoords="offset points", va="center", color=INK, fontsize=10.5, annotation_clip=False)


def knob_and_width(rows: Results) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.7))
    ladder, knob = pick(rows, group="ladder"), pick(rows, group="knob")
    base = pick(ladder, opt="sgd", mult="", lr=0.3)
    x = [1, 3, 10, 30, 100]
    accuracy_axis(left)
    for t, color, end in (("Wa", GRAY, ""), ("W2", GRAY, "second layer or\nauxiliary head"), ("W1", ORANGE, "first layer")):
        groups = [base] + [pick(knob, mult=f"{t}={c}") for c in x[1:]]
        line(left, x, groups, color, t, end, dy=14 if t == "W2" else 0)
    adam = mean(tuned(pick(ladder + pick(rows, group="fineradam"), opt="adam")), "acc")
    left.axhline(adam, color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
    left.text(1, adam + 0.015, f"tuned Adam {adam:.0%}", color=MUTED, fontsize=10, va="bottom")
    log_ticks(left, x, ["×1", "×3", "×10", "×30", "×100"])
    left.set_xlabel("Learning-rate multiplier on one weight matrix (SGD, N = 256)")
    left.set_ylabel("Student accuracy on MNIST")
    left.set_title("Only speeding up the first layer helps")
    left.text(1, 0.085, "chance 10%", color=MUTED, fontsize=10, va="top")

    accuracy_axis(right)
    width = pick(rows, group="width") + pick(rows, group="hbwidth")
    ns = sorted({r["width"] for r in width if r["opt"] == "adam"} | {256})
    at = lambda n: pick(width, width=n) + (ladder + pick(rows, group="heavyball") if n == 256 else [])
    series = (("Adam", AQUA, lambda r: r["opt"] == "adam"), ("SGD, first layer sped up", ORANGE, lambda r: r["mult"].startswith("W1=")),
              ("SGD, one rate", BLUE, lambda r: r["opt"] == "sgd" and not r["mult"]), ("", BLUE, lambda r: r["opt"] == "heavyball"))
    for name, color, member in series:
        line(right, ns, [tuned([r for r in at(n) if member(r)]) for n in ns], color, name)
    right.annotate("with momentum", (512, 0.53), xytext=(-10, -14), textcoords="offset points", color=INK, fontsize=10.5, ha="right")
    right.annotate("no momentum", (256, 0.25), xytext=(8, 11), textcoords="offset points", color=INK, fontsize=10.5)
    log_ticks(right, ns, [f"{n:,}" for n in ns])
    right.set_xlabel("Hidden width N (learning rate tuned at every width)")
    right.set_title("One shared rate fails in wide networks")
    handles, labels = right.get_legend_handles_labels()
    keep = [i for i, name in enumerate(labels) if name and not name.startswith("_")]
    right.legend([handles[i] for i in keep], [labels[i] for i in keep], loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, columnspacing=1.6, handletextpad=0.5)
    fig.tight_layout(w_pad=6)
    fig.savefig(OUT / "knob_and_width.png", dpi=200)
    plt.close(fig)


def draw(rows: Results) -> None:
    OUT.mkdir(exist_ok=True)
    trajectories(rows)
    loss_versus_progress(rows)
    one_curve(rows)
    knob_and_width(rows)
