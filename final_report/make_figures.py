import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROOT = HERE.parent
OUT = HERE / "figs"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {"omp": "#1baf7a", "mpi": "#2a78d6", "hybrid": "#eb6834"}


def style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    for side in ax.spines.values():
        side.set_visible(False)


def log2_axes(ax, top=32):
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ticks = [t for t in [1, 2, 4, 8, 16, 32] if t <= top]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.set_xlim(0.85, top * 1.25)
    ax.set_ylim(0.85, top * 1.25)


def rows(path):
    return list(csv.DictReader(path.open()))


def speedup_all():
    omp = rows(ROOT / "02_openmp" / "results" / "table1.csv")
    mpi = rows(ROOT / "03_mpi" / "results" / "table2.csv")
    hyb = rows(ROOT / "04_hybrid" / "results" / "table3.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    for ax, (M, N) in zip(axes, [(400, 600), (800, 1200)]):
        ax.plot([1, 32], [1, 32], linestyle=(0, (4, 3)), color=MUTED, linewidth=1.1, label="идеальное")
        series = [
            ("omp", "OpenMP, нити (табл. 1)",
             [(int(r["threads"]), float(r["speedup"])) for r in omp if (int(r["M"]), int(r["N"])) == (M, N)], "^"),
            ("mpi", "MPI, процессы (табл. 2)",
             [(int(r["procs"]), float(r["speedup"])) for r in mpi if (int(r["M"]), int(r["N"])) == (M, N)], "o"),
            ("hybrid", "MPI + OpenMP, процессы × нити (табл. 3)",
             [(int(r["procs"]) * int(r["threads"]), float(r["speedup"])) for r in hyb
              if (int(r["M"]), int(r["N"])) == (M, N)], "s"),
        ]
        for key, label, pts, marker in series:
            if not pts:
                continue
            xs, ys = zip(*sorted(pts))
            ax.plot(xs, ys, color=COLORS[key], linewidth=2, marker=marker, markersize=6.5,
                    markeredgecolor="white", markeredgewidth=1.3, label=label)
        log2_axes(ax)
        style(ax, "Число ядер", "Ускорение относительно serial", f"Сетка {M}×{N}")
        ax.legend(frameon=False, loc="upper left", labelcolor=INK, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "speedup_all.png")


def results(path):
    out, label = [], None
    for line in path.read_text().splitlines():
        if line.startswith("== "):
            label = line[3:].strip()
        elif line.startswith("RESULT"):
            f = dict(kv.split("=", 1) for kv in line.split()[1:])
            out.append((f, label))
    return out


def binding_hybrid():
    runs = ROOT / "04_hybrid" / "runs"
    curves = []
    for folder, label, want in [("a1", "попытка 1: процесс на одном ядре", None),
                                ("a2", "попытка 2: T ядер, нити не привязаны", None),
                                ("a3", "попытка 3: T ядер, нить на ядро", "pinned")]:
        data = {}
        for f, tag in results(next((runs / folder).glob("hybrid.*.out"))):
            if f["impl"] != "hybrid" or f["M"] != "400":
                continue
            if want and (tag or "").split()[-1:] != [want]:
                continue
            data[int(f["T"])] = float(f["time"])
        ts = sorted(data)
        curves.append((label, ts, [data[1] / data[t] for t in ts]))
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    ax.plot([1, 8], [1, 8], linestyle=(0, (4, 3)), color=MUTED, linewidth=1.1, label="идеальное")
    for (label, ts, sp), color, marker, dy in zip(curves, ["#eb6834", "#1baf7a", "#2a78d6"], ["s", "^", "o"],
                                                  [-4, -13, 3]):
        ax.plot(ts, sp, color=color, linewidth=2, marker=marker, markersize=6.5, markeredgecolor="white",
                markeredgewidth=1.3, label=label)
        ax.annotate(f"{sp[-1]:.2f}", (ts[-1], sp[-1]), textcoords="offset points", xytext=(7, dy),
                    color=INK, fontsize=9)
    log2_axes(ax, top=8)
    style(ax, "Нитей на процесс", "Ускорение к 1 нити", "Гибрид, 2 процесса, сетка 400×600")
    ax.legend(frameon=False, loc="upper left", labelcolor=INK, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "binding_hybrid.png")


def main():
    OUT.mkdir(exist_ok=True)
    speedup_all()
    binding_hybrid()


if __name__ == "__main__":
    main()
