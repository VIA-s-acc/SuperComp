import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from make_table import GRID, INK, MUTED

HERE = Path(__file__).parent
OUT = HERE / "results"
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#104281", "#3987e5", "#f0efec", "#e34948", "#8f1d1d"])
BLOCK = "#2a78d6"


def style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.tick_params(colors=MUTED, length=0)
    for side in ax.spines.values():
        side.set_visible(False)


def split(n, parts, c):
    base, extra = divmod(n, parts)
    return 1 + c * base + min(c, extra), base + (c < extra)


def choose_decomp(M, N, P):
    nx, ny = M - 1, N - 1
    best = None
    for px in range(1, P + 1):
        if P % px or px > nx or P // px > ny:
            continue
        py = P // px
        r = max(-(-nx // px) / (ny // py), -(-ny // py) / (nx // px))
        if best is None or r < best[2]:
            best = (px, py, r)
    return best


def block_edges(M, N, P):
    px, py, _ = choose_decomp(M, N, P)
    h1, h2 = 2 / M, 2 / N
    xs = [-1 + (split(M - 1, px, c)[0] - 0.5) * h1 for c in range(px)] + [1 - h1 / 2]
    ys = [-1 + (split(N - 1, py, c)[0] - 0.5) * h2 for c in range(py)] + [1 - h2 / 2]
    return px, py, xs, ys


def frame(ax):
    t = np.linspace(np.pi, 1.5 * np.pi, 200)
    ax.plot(1 + np.cos(t), 1 + np.sin(t), color=INK, linewidth=1.4)
    ax.set_aspect("equal")
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])


def draw_blocks(ax, M, N, P, color=INK, width=0.9):
    _, _, xs, ys = block_edges(M, N, P)
    for x in xs[1:-1]:
        ax.plot([x, x], [-1, 1], color=color, linewidth=width, linestyle=(0, (4, 2)))
    for y in ys[1:-1]:
        ax.plot([-1, 1], [y, y], color=color, linewidth=width, linestyle=(0, (4, 2)))


def decomposition():
    M, N = 400, 600
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.0), dpi=150)
    t = np.linspace(np.pi, 1.5 * np.pi, 200)
    for ax, P in zip(axes, [8, 16, 32]):
        px, py, xs, ys = block_edges(M, N, P)
        for a in range(px):
            for b in range(py):
                shade = "#dbe8f8" if (a + b) % 2 == 0 else "#f4f3f0"
                ax.fill_between([xs[a], xs[a + 1]], ys[b], ys[b + 1], color=shade, linewidth=0)
        ax.fill(np.r_[1 + np.cos(t), 1], np.r_[1 + np.sin(t), 1], color="white", alpha=0.75, linewidth=0)
        draw_blocks(ax, M, N, P, color=BLOCK, width=1.1)
        frame(ax)
        ni = [split(M - 1, px, c)[1] for c in range(px)]
        nj = [split(N - 1, py, c)[1] for c in range(py)]
        r = choose_decomp(M, N, P)[2]
        size = f"{min(ni)}–{max(ni)} × {min(nj)}–{max(nj)}" if min(ni) != max(ni) or min(nj) != max(nj) \
            else f"{ni[0]} × {nj[0]}"
        style(ax, "x", "y" if P == 8 else "", f"P = {P}: {px}×{py}, отношение ≤ {r:.2f}\nблок {size} узлов")
    fig.tight_layout()
    fig.savefig(OUT / "decomposition.png", bbox_inches="tight")


def runs_by_label(path):
    serial, rows, label = None, {}, None
    for line in Path(path).read_text().splitlines():
        if line.startswith("== "):
            label = line[3:]
        elif line.startswith("RESULT"):
            f = dict(kv.split("=", 1) for kv in line.split()[1:])
            if f["impl"] == "serial":
                serial = float(f["time"])
            else:
                rows[label] = float(f["time"])
    return serial, rows


def binding():
    serial, rows = runs_by_label(HERE / "runs" / "a5" / "mpi.1611886.out")
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    ax.plot([1, 32], [1, 32], linestyle=(0, (4, 3)), color=MUTED, linewidth=1.2, label="идеальное")
    procs = [2, 4, 8, 16, 32]
    for mode, label, color, marker, dy in [("default", "раскладка по умолчанию", "#eb6834", "s", -12),
                                           ("bind-to core", "процесс на ядро", "#2a78d6", "o", 2)]:
        sp = [serial / rows[f"P={p} {mode}"] for p in procs]
        ax.plot(procs, sp, color=color, linewidth=2, marker=marker, markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
        ax.annotate(f"{sp[-1]:.1f}", (procs[-1], sp[-1]), textcoords="offset points",
                    xytext=(8, dy), color=INK, fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ticks = [2, 4, 8, 16, 32]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.set_xlim(1.6, 44)
    ax.set_ylim(1.6, 44)
    ax.grid(True, color=GRID, linewidth=0.8)
    style(ax, "Число MPI-процессов", "Ускорение относительно serial",
          "Влияние привязки процессов к ядрам, сетка 400×600")
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(OUT / "binding_mpi.png")


def load(dump):
    raw = Path(dump).read_bytes()
    M, N = np.frombuffer(raw[:8], dtype=np.int32)
    w = np.frombuffer(raw[8:]).reshape(M + 1, N + 1)
    X, Y = np.meshgrid(np.linspace(-1, 1, M + 1), np.linspace(-1, 1, N + 1), indexing="ij")
    return int(M), int(N), X, Y, w, (X - 1) ** 2 + (Y - 1) ** 2 < 1


def field(ax, X, Y, w, mask, title):
    img = ax.pcolormesh(X, Y, np.ma.masked_where(mask, w), cmap=DIVERGING, vmin=-1, vmax=1,
                        shading="nearest", rasterized=True)
    ax.contour(X, Y, np.ma.masked_where(mask, w), levels=np.arange(-0.8, 0.81, 0.2), colors=INK,
               linewidths=0.6, alpha=0.55)
    frame(ax)
    style(ax, "x", "y", title)
    return img


def bar(fig, img, ax, ticks=None):
    b = fig.colorbar(img, ax=ax, fraction=0.046, pad=0.04)
    b.outline.set_visible(False)
    b.ax.tick_params(colors=MUTED, length=0)
    if ticks:
        b.set_ticks(ticks)


def check80(serial_dump, mpi_dump, P):
    M, N, X, Y, ws, mask = load(serial_dump)
    _, _, _, _, wm, _ = load(mpi_dump)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), dpi=150)
    bar(fig, field(axes[0], X, Y, ws, mask, "Последовательная программа"), axes[0], [-1, 0, 1])
    img = field(axes[1], X, Y, wm, mask, f"MPI, {P} процесса, границы блоков")
    draw_blocks(axes[1], M, N, P)
    bar(fig, img, axes[1], [-1, 0, 1])
    diff = np.abs(wm - ws)
    top = 10.0 ** np.ceil(np.log10(max(diff.max(), 1e-16)))
    img = axes[2].pcolormesh(X, Y, np.ma.masked_where(mask, diff + 1e-18), cmap="Greys",
                             norm=LogNorm(vmin=top * 1e-3, vmax=top), shading="nearest", rasterized=True)
    draw_blocks(axes[2], M, N, P, color=BLOCK)
    frame(axes[2])
    style(axes[2], "x", "y", f"|w_MPI − w_serial|, максимум {diff.max():.1e}")
    bar(fig, img, axes[2])
    fig.tight_layout()
    fig.savefig(OUT / "check80.png", bbox_inches="tight")


def solution(dump, P):
    M, N, X, Y, w, mask = load(dump)
    fig, ax = plt.subplots(figsize=(6.0, 5.2), dpi=150)
    img = field(ax, X, Y, w, mask, f"Решение на сетке {M}×{N}, MPI, {P} процессов")
    draw_blocks(ax, M, N, P)
    bar(fig, img, ax, [-1, -0.5, 0, 0.5, 1])
    fig.savefig(OUT / "solution_mpi.png", bbox_inches="tight")


def main():
    OUT.mkdir(exist_ok=True)
    decomposition()
    binding()
    dumps = HERE / "dumps"
    if (dumps / "serial_80x80.bin").exists() and (dumps / "mpi_80x80_p4.bin").exists():
        check80(dumps / "serial_80x80.bin", dumps / "mpi_80x80_p4.bin", 4)
    if len(sys.argv) > 1:
        solution(sys.argv[1], 16)


if __name__ == "__main__":
    main()
