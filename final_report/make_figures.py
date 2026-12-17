import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROOT = HERE.parent
OUT = HERE / "figs"
TABLES = HERE / "tables"
MPI_RUN = ROOT / "03_mpi" / "runs" / "table2_dec" / "table2.1647726.out"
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


def parse(path):
    runs = defaultdict(list)
    for line in path.read_text().splitlines():
        if line.startswith("RESULT"):
            f = dict(kv.split("=", 1) for kv in line.split()[1:])
            key = (f["impl"], int(f["M"]), int(f["N"]), int(f["P"]))
            runs[key].append((float(f["time"]), int(f["iters"]), float(f["w00"]), f.get("decomp", "")))
    return {k: min(v) for k, v in runs.items()}


def mpi_rows():
    runs = parse(MPI_RUN)
    rows, tex, t80, serial = [], [], [], []
    for M, N in [(400, 600), (800, 1200)]:
        base = runs[("serial", M, N, 1)]
        if tex:
            tex.append(r"\midrule")
        for p in [1, 2, 4, 8, 16, 32]:
            r = runs[("mpi", M, N, p)]
            sp = base[0] / r[0]
            rows.append({"procs": p, "M": M, "N": N, "speedup": sp})
            tex.append(f"{p} & {r[3].replace('x', r'$\times$')} & ${M}\\times{N}$ & {r[1]} & {r[0]:.4f} & {sp:.2f} \\\\")
    s80 = runs[("serial", 80, 80, 1)]
    for p in [1, 2, 4]:
        r = runs[("mpi", 80, 80, p)]
        d = abs(r[2] - s80[2])
        t80.append(f"{p} & {r[3].replace('x', r'$\times$')} & {r[1]} & {r[0]:.4f} & {s80[0] / r[0]:.2f} & "
                   f"{r[2]:.12f} & {f'{d:.0e}' if d else '0'} \\\\")
    TABLES.mkdir(exist_ok=True)
    (TABLES / "table2_rows.tex").write_text("\n".join(tex) + "\n")
    (TABLES / "mpi_t80_rows.tex").write_text("\n".join(t80) + "\n")
    return rows


def speedup_lines(ax, pts_by_grid, label_fmt, dashed=False, markers=("o", "s")):
    for ((M, N), pts), color, marker in zip(sorted(pts_by_grid.items()), ["#2a78d6", "#eb6834"], markers):
        xs, ys = zip(*sorted(pts))
        kw = dict(linestyle=(0, (2, 2)), linewidth=1.2, markerfacecolor="white", markeredgecolor=color,
                  markersize=5) if dashed else dict(linewidth=2, markeredgecolor="white", markeredgewidth=1.3,
                                                     markersize=6.5)
        ax.plot(xs, ys, color=color, marker=marker, label=label_fmt.format(f"{M}×{N}"), **kw)
        if not dashed:
            ax.annotate(f"{ys[-1]:.1f}", (xs[-1], ys[-1]), textcoords="offset points",
                        xytext=(7, -12 if (M, N) == (400, 600) else 3), color=INK, fontsize=9)


def speedup_mpi(mpi):
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    ax.plot([1, 32], [1, 32], linestyle=(0, (4, 3)), color=MUTED, linewidth=1.1, label="идеальное")
    pts = defaultdict(list)
    for r in mpi:
        pts[(r["M"], r["N"])].append((r["procs"], r["speedup"]))
    speedup_lines(ax, pts, "{}")
    ax.axvspan(22, 40, color=GRID, alpha=0.6, linewidth=0)
    ax.text(23, 1.2, "2 узла", color=MUTED, fontsize=9)
    log2_axes(ax)
    style(ax, "Число MPI-процессов", "Ускорение относительно serial", "Ускорение MPI-программы на IBM Polus")
    ax.legend(frameon=False, loc="upper left", labelcolor=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "speedup_mpi.png")


def speedup_hybrid(mpi):
    hyb = rows(ROOT / "04_hybrid" / "results" / "table3.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    ax.plot([1, 32], [1, 32], linestyle=(0, (4, 3)), color=MUTED, linewidth=1.1, label="идеальное")
    pts = defaultdict(list)
    for r in hyb:
        pts[(int(r["M"]), int(r["N"]))].append((int(r["procs"]) * int(r["threads"]), float(r["speedup"])))
    speedup_lines(ax, pts, "{}: MPI + OpenMP (2 или 4 процесса × 1…8 нитей)")
    mp = defaultdict(list)
    for r in mpi:
        mp[(r["M"], r["N"])].append((r["procs"], r["speedup"]))
    speedup_lines(ax, mp, "{}: только MPI", dashed=True)
    log2_axes(ax)
    style(ax, "Число ядер (процессы × нити)", "Ускорение относительно serial",
          "Ускорение гибридной программы на IBM Polus")
    ax.legend(frameon=False, loc="upper left", labelcolor=INK, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "speedup_hybrid.png")


def speedup_all(mpi):
    omp = rows(ROOT / "02_openmp" / "results" / "table1.csv")
    hyb = rows(ROOT / "04_hybrid" / "results" / "table3.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    for ax, (M, N) in zip(axes, [(400, 600), (800, 1200)]):
        ax.plot([1, 32], [1, 32], linestyle=(0, (4, 3)), color=MUTED, linewidth=1.1, label="идеальное")
        series = [
            ("omp", "OpenMP, нити (табл. 1)",
             [(int(r["threads"]), float(r["speedup"])) for r in omp if (int(r["M"]), int(r["N"])) == (M, N)], "^"),
            ("mpi", "MPI, процессы (табл. 2)",
             [(r["procs"], r["speedup"]) for r in mpi if (r["M"], r["N"]) == (M, N)], "o"),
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


def efficiency_all(mpi):
    omp = rows(ROOT / "02_openmp" / "results" / "table1.csv")
    hyb = rows(ROOT / "04_hybrid" / "results" / "table3.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for ax, (M, N) in zip(axes, [(400, 600), (800, 1200)]):
        ax.axhline(1, linestyle=(0, (4, 3)), color=MUTED, linewidth=1.1, label="идеальная")
        series = [
            ("omp", "OpenMP (табл. 1)", [(int(r["threads"]), float(r["speedup"]) / int(r["threads"])) for r in omp
                                          if (int(r["M"]), int(r["N"])) == (M, N)], "^"),
            ("mpi", "MPI (табл. 2)", [(r["procs"], r["speedup"] / r["procs"]) for r in mpi
                                       if (r["M"], r["N"]) == (M, N)], "o"),
            ("hybrid", "MPI + OpenMP (табл. 3)",
             [(int(r["procs"]) * int(r["threads"]), float(r["speedup"]) / (int(r["procs"]) * int(r["threads"])))
              for r in hyb if (int(r["M"]), int(r["N"])) == (M, N)], "s"),
        ]
        for key, label, pts, marker in series:
            if pts:
                xs, ys = zip(*sorted(pts))
                ax.plot(xs, ys, color=COLORS[key], linewidth=2, marker=marker, markersize=6.5,
                        markeredgecolor="white", markeredgewidth=1.3, label=label)
        ax.set_xscale("log", base=2)
        ticks = [1, 2, 4, 8, 16, 32]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.set_xlim(0.85, 40)
        ax.set_ylim(0, 1.25)
        style(ax, "Число ядер", "Эффективность = ускорение / число ядер", f"Сетка {M}×{N}")
        ax.legend(frameon=False, loc="lower left", labelcolor=INK, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "efficiency_all.png")


def main():
    OUT.mkdir(exist_ok=True)
    mpi = mpi_rows()
    speedup_all(mpi)
    efficiency_all(mpi)
    speedup_mpi(mpi)
    speedup_hybrid(mpi)
    binding_hybrid()


if __name__ == "__main__":
    main()
