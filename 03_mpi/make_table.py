import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = [("400x600", "#2a78d6", "o", -12), ("800x1200", "#eb6834", "s", 4)]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
PROCS = [1, 2, 4, 8, 16, 32]


def parse(paths):
    runs = defaultdict(list)
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.startswith("RESULT"):
                continue
            f = dict(kv.split("=", 1) for kv in line.split()[1:])
            key = (f["impl"], int(f["M"]), int(f["N"]), int(f["P"]))
            runs[key].append((float(f["time"]), int(f["iters"]), float(f["w00"]), f.get("decomp", "")))
    return runs


def best(runs, key):
    return min(runs[key]) if key in runs else None


def main():
    args = sys.argv[1:]
    slow_paths = []
    if "--slow" in args:
        i = args.index("--slow")
        slow_paths = args[i + 1:]
        args = args[:i]
    if not args:
        sys.exit("usage: python3 make_table.py table2.*.out [--slow table2b.*.out]")
    runs = parse(args)
    slow = parse(slow_paths)
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)

    md = ["# Таблица 2. MPI, IBM Polus", "",
          "Время — минимум из двух запусков. Ускорение = время serial / время MPI на той же сетке.",
          "P ≤ 16 — один узел, P = 32 — два узла по 16 процессов, процесс на ядро.", "",
          "| Процессы | Разбиение | Сетка M×N | Итерации | Время, с | Ускорение |", "|---|---|---|---|---|---|"]
    csv = ["procs,decomp,M,N,iters,time,speedup"]
    tex, tex_serial, tex80, tex_slow = [], [], [], []
    points = defaultdict(list)
    for M, N in [(400, 600), (800, 1200)]:
        base = best(runs, ("serial", M, N, 1))
        if tex:
            tex.append(r"\midrule")
        for p in PROCS:
            r = best(runs, ("mpi", M, N, p))
            if not r or not base:
                continue
            sp = base[0] / r[0]
            points[f"{M}x{N}"].append((p, sp))
            md.append(f"| {p} | {r[3]} | {M}×{N} | {r[1]} | {r[0]:.4f} | {sp:.2f} |")
            csv.append(f"{p},{r[3]},{M},{N},{r[1]},{r[0]:.6f},{sp:.3f}")
            tex.append(f"{p} & {r[3].replace('x', r'$\times$')} & ${M}\\times{N}$ & {r[1]} & {r[0]:.4f} & {sp:.2f} \\\\")

    md += ["", "Последовательная версия (база ускорения):", "",
           "| Сетка M×N | Итерации | Время, с | w(0,0) |", "|---|---|---|---|"]
    for M, N in [(80, 80), (400, 600), (800, 1200)]:
        r = best(runs, ("serial", M, N, 1))
        if r:
            md.append(f"| {M}×{N} | {r[1]} | {r[0]:.4f} | {r[2]:.12f} |")
            tex_serial.append(f"${M}\\times{N}$ & {r[1]} & {r[0]:.4f} & {r[2]:.12f} \\\\")

    md += ["", "## 80×80: MPI против serial", "",
           "| Процессы | Разбиение | Итерации | Время, с | Ускорение | w(0,0) | Отличие от serial |",
           "|---|---|---|---|---|---|---|"]
    s80 = best(runs, ("serial", 80, 80, 1))
    for p in [1, 2, 4]:
        r = best(runs, ("mpi", 80, 80, p))
        if r and s80:
            md.append(f"| {p} | {r[3]} | {r[1]} | {r[0]:.4f} | {s80[0] / r[0]:.2f} | {r[2]:.12f} | {abs(r[2] - s80[2]):.1e} |")
            d = abs(r[2] - s80[2])
            tex80.append(f"{p} & {r[3].replace('x', r'$\times$')} & {r[1]} & {r[0]:.4f} & {s80[0] / r[0]:.2f} & "
                         f"{r[2]:.12f} & {f'{d:.0e}' if d else '0'} \\\\")

    slow_points = defaultdict(list)
    if slow:
        md += ["", "## Ускорение относительно serial на более медленном узле (c3, второй узел — c2)", "",
               "| Процессы | Сетка M×N | Время serial, с | Время MPI, с | Ускорение |", "|---|---|---|---|---|"]
        for M, N in [(400, 600), (800, 1200)]:
            base = best(slow, ("serial", M, N, 1))
            for p in [16, 32]:
                r = best(slow, ("mpi", M, N, p))
                if r and base:
                    slow_points[f"{M}x{N}"].append((p, base[0] / r[0]))
                    md.append(f"| {p} | {M}×{N} | {base[0]:.4f} | {r[0]:.4f} | {base[0] / r[0]:.2f} |")
                    tex_slow.append(f"{p} & ${M}\\times{N}$ & {base[0]:.3f} & {r[0]:.4f} & {base[0] / r[0]:.2f} \\\\")

    (out / "table2.md").write_text("\n".join(md) + "\n")
    (out / "table2.csv").write_text("\n".join(csv) + "\n")
    (out / "table2_rows.tex").write_text("\n".join(tex) + "\n")
    (out / "serial_rows.tex").write_text("\n".join(tex_serial) + "\n")
    (out / "t80_rows.tex").write_text("\n".join(tex80) + "\n")
    (out / "slow_rows.tex").write_text("\n".join(tex_slow) + "\n")

    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    ax.plot([1, 32], [1, 32], linestyle=(0, (4, 3)), color=MUTED, linewidth=1.2, label="идеальное")
    for name, color, marker, label_dy in SERIES:
        pts = points.get(name)
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=color, linewidth=2, marker=marker, markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label=name.replace("x", "×"))
        ax.annotate(f"{ys[-1]:.1f}", (xs[-1], ys[-1]), textcoords="offset points",
                    xytext=(8, label_dy), color=INK, fontsize=9)
        sp = slow_points.get(name)
        if sp:
            xs, ys = zip(*sp)
            ax.plot(xs, ys, color=color, linewidth=1.5, linestyle=(0, (2, 2)), marker=marker, markersize=7,
                    markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.5)
            ax.annotate(f"{ys[-1]:.1f}", (xs[-1], ys[-1]), textcoords="offset points",
                        xytext=(8, label_dy), color=INK, fontsize=9)
    if slow_points:
        ax.plot([], [], color=MUTED, linewidth=1.5, linestyle=(0, (2, 2)), marker="o",
                markerfacecolor="white", markeredgecolor=MUTED, label="база — более медленный узел")
    ax.axvspan(22, 40, color=GRID, alpha=0.6, linewidth=0)
    ax.text(23, 1.2, "2 узла", color=MUTED, fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ticks = [1, 2, 4, 8, 16, 32]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.set_xlim(0.85, 40)
    ax.set_ylim(0.85, 40)
    ax.set_xlabel("Число MPI-процессов", color=MUTED)
    ax.set_ylabel("Ускорение относительно serial", color=MUTED)
    ax.set_title("Ускорение MPI-программы на IBM Polus", color=INK, fontsize=12, loc="left")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out / "speedup_mpi.png")
    print((out / "table2.md").read_text())


if __name__ == "__main__":
    main()
