import csv as csvlib
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
ROWS = [((400, 600), 2), ((800, 1200), 4)]
THREADS = [1, 2, 4, 8]
SERIES = {(400, 600): ("#2a78d6", "o", -12), (800, 1200): ("#eb6834", "s", 4)}
HERE = Path(__file__).parent


def parse(paths):
    runs = defaultdict(list)
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.startswith("RESULT"):
                continue
            f = dict(kv.split("=", 1) for kv in line.split()[1:])
            key = (f["impl"], int(f["M"]), int(f["N"]), int(f["P"]), int(f["T"]))
            runs[key].append((float(f["time"]), int(f["iters"]), float(f["w00"]), f.get("decomp", "")))
    return runs


def best(runs, key):
    return min(runs[key]) if key in runs else None


def mpi_points():
    path = HERE.parent / "03_mpi" / "results" / "table2.csv"
    points = defaultdict(list)
    if path.exists():
        for row in csvlib.DictReader(path.open()):
            points[(int(row["M"]), int(row["N"]))].append((int(row["procs"]), float(row["speedup"])))
    return points


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python3 make_table.py table3.*.out")
    runs = parse(sys.argv[1:])
    out = HERE / "results"
    out.mkdir(exist_ok=True)

    md = ["# Таблица 3. MPI + OpenMP, IBM Polus", "",
          "Время — минимум из двух запусков. Ускорение = время serial / время гибрида на той же сетке.",
          "2 процесса — один узел, по процессу на сокет; 4 процесса — два узла, по процессу на сокет.", "",
          "| Процессы | Нити | Сетка M×N | Итерации | Время, с | Ускорение |", "|---|---|---|---|---|---|"]
    csv = ["procs,threads,M,N,iters,time,speedup"]
    tex, tex_serial, tex80 = [], [], []
    points = defaultdict(list)
    for (M, N), P in ROWS:
        base = best(runs, ("serial", M, N, 1, 1))
        if tex:
            tex.append(r"\midrule")
        for T in THREADS:
            r = best(runs, ("hybrid", M, N, P, T))
            if not r or not base:
                continue
            sp = base[0] / r[0]
            points[(M, N)].append((P * T, sp))
            md.append(f"| {P} | {T} | {M}×{N} | {r[1]} | {r[0]:.4f} | {sp:.2f} |")
            csv.append(f"{P},{T},{M},{N},{r[1]},{r[0]:.6f},{sp:.3f}")
            tex.append(f"{P} & {T} & ${M}\\times{N}$ & {r[1]} & {r[0]:.4f} & {sp:.2f} \\\\")

    md += ["", "Последовательная версия (база ускорения):", "",
           "| Сетка M×N | Итерации | Время, с | w(0,0) |", "|---|---|---|---|"]
    for M, N in [(80, 80), (400, 600), (800, 1200)]:
        r = best(runs, ("serial", M, N, 1, 1))
        if r:
            md.append(f"| {M}×{N} | {r[1]} | {r[0]:.4f} | {r[2]:.12f} |")
            tex_serial.append(f"${M}\\times{N}$ & {r[1]} & {r[0]:.4f} & {r[2]:.12f} \\\\")

    md += ["", "## 80×80: гибрид против serial", "",
           "| Процессы | Нити | Итерации | Время, с | Ускорение | w(0,0) | Отличие от serial |",
           "|---|---|---|---|---|---|---|"]
    s80 = best(runs, ("serial", 80, 80, 1, 1))
    for P in [1, 2]:
        r = best(runs, ("hybrid", 80, 80, P, 4))
        if r and s80:
            d = abs(r[2] - s80[2])
            md.append(f"| {P} | 4 | {r[1]} | {r[0]:.4f} | {s80[0] / r[0]:.2f} | {r[2]:.12f} | {d:.1e} |")
            tex80.append(f"{P} & 4 & {r[1]} & {r[0]:.4f} & {s80[0] / r[0]:.2f} & {r[2]:.12f} & "
                         f"{f'{d:.0e}' if d else '0'} \\\\")

    (out / "table3.md").write_text("\n".join(md) + "\n")
    (out / "table3.csv").write_text("\n".join(csv) + "\n")
    (out / "table3_rows.tex").write_text("\n".join(tex) + "\n")
    (out / "serial_rows.tex").write_text("\n".join(tex_serial) + "\n")
    (out / "t80_rows.tex").write_text("\n".join(tex80) + "\n")

    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    ax.plot([1, 32], [1, 32], linestyle=(0, (4, 3)), color=MUTED, linewidth=1.2, label="идеальное")
    mpi = mpi_points()
    for (M, N), P in ROWS:
        color, marker, dy = SERIES[(M, N)]
        pts = points.get((M, N))
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=color, linewidth=2, marker=marker, markersize=7, markeredgecolor="white",
                    markeredgewidth=1.5, label=f"{M}×{N}: {P} процесса × 1…8 нитей")
            ax.annotate(f"{ys[-1]:.1f}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(8, dy),
                        color=INK, fontsize=9)
        if mpi.get((M, N)):
            xs, ys = zip(*sorted(mpi[(M, N)]))
            ax.plot(xs, ys, color=color, linewidth=1.2, linestyle=(0, (2, 2)), marker=marker, markersize=5,
                    markerfacecolor="white", markeredgecolor=color, label=f"{M}×{N}: только MPI (табл. 2)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ticks = [1, 2, 4, 8, 16, 32]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.set_xlim(0.85, 40)
    ax.set_ylim(0.85, 40)
    ax.set_xlabel("Число ядер (процессы × нити)", color=MUTED)
    ax.set_ylabel("Ускорение относительно serial", color=MUTED)
    ax.set_title("Ускорение гибридной программы на IBM Polus", color=INK, fontsize=12, loc="left")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "speedup_hybrid.png")
    print((out / "table3.md").read_text())


if __name__ == "__main__":
    main()
