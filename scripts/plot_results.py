"""The figure from the constructed-list runs, both seeds (the same numbers as `summarise.py constructed`).

figures/alpha_10k.png: WER and false triggers against bias strength α on the shared 10k list, static vs
CTC-gated, with no biasing as a reference line.

CPU only: python scripts/plot_results.py   (needs the "plots" extra: matplotlib)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from summarise import load_constructed

C = {"static": "#2a78d6", "ctc": "#eb6834", "prompt": "#1baf7a", "none": "#8a8984"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
SETS = {"earnings22": "English (Earnings-22)", "fleurs_nl": "Dutch (FLEURS)"}
OUT = Path("figures")


def style(ax):
    ax.set_facecolor(SURF)
    ax.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)


def mean(v, k):
    xs = [x[k] for x in v]
    return sum(xs) / len(xs), min(xs), max(xs)


def alpha_10k(rows):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), facecolor=SURF, sharex=True)
    for col, ds in enumerate(SETS):
        for row, (k, label) in enumerate((("wer", "WER (%)"), ("ft", "false triggers / 100 clips"))):
            ax = axes[row][col]
            style(ax)
            base = mean(rows[(ds, "none", "none", 0)], k)[0]
            ax.axhline(base, color=C["none"], lw=1.5, zorder=1)
            ax.annotate(
                "no biasing", (0.6, base), xytext=(0, 4), textcoords="offset points", fontsize=8, color=INK2
            )
            for method in ("static", "ctc"):
                pts = sorted(
                    (a, mean(v, k))
                    for (d, l, m, a), v in rows.items()
                    if d == ds and l == "shared10k" and m == method
                )
                xs = [a for a, _ in pts]
                ax.fill_between(
                    xs, [p[1] for _, p in pts], [p[2] for _, p in pts], color=C[method], alpha=0.15, lw=0
                )
                ax.plot(xs, [p[0] for _, p in pts], color=C[method], lw=2, marker="o", ms=6, mec=SURF, mew=2)
                ax.annotate("static" if method == "static" else "CTC-gated", (xs[-1], pts[-1][1][0]),
                            xytext=(6, 0), textcoords="offset points", fontsize=8, color=INK2, va="center")  # fmt: skip
            if row == 0:
                ax.set_title(SETS[ds], loc="left", fontsize=11, color=INK)
            if row == 1:
                ax.set_xlabel("bias strength α", color=INK2, fontsize=9)
            if col == 0:
                ax.set_ylabel(label, color=INK2, fontsize=9)
            ax.set_xlim(0.5, 9.5)
    fig.suptitle("One shared 10k-word list: WER and false triggers vs bias strength (mean of 2 seeds, band = range)",
                 x=0.01, ha="left", fontsize=12, color=INK)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "alpha_10k.png", dpi=150, facecolor=SURF)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    alpha_10k(load_constructed())
    print("wrote", OUT / "alpha_10k.png")


if __name__ == "__main__":
    main()
