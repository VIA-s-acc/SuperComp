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
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def fields(line):
    return dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv)


def parse(path):
    results, times, label = [], [], None
    for line in Path(path).read_text().splitlines():
        if line.startswith("== "):
            label = line[3:].strip()
        elif line.startswith("RESULT"):
            f = fields(line)
            f["label"] = label
            results.append(f)
        elif line.startswith("TIMES"):
            f = fields(line)
            f["label"] = label
            times.append(f)
    return results, times


def fmt(x, digits=3):
    return f"{x:.{digits}f}"


def small_tables(path):
    results, _ = parse(path)
    serial = {(r["M"], r["N"]): float(r["time"]) for r in results if r["impl"] == "serial"}
    w_serial = {(r["M"], r["N"]): float(r["w00"]) for r in results if r["impl"] == "serial"}
    rows = []
    for r in results:
        if r["impl"] != "cuda" or int(r["M"]) > 1000:
            continue
        key = (r["M"], r["N"])
        sp = serial[key] / float(r["time"])
        d = abs(float(r["w00"]) - w_serial[key])
        rows.append(f"{r['P']} & ${r['M']}\\times{r['N']}$ & {r['iters']} & {fmt(float(r['time']), 4)} & {sp:.2f} & "
                    f"{float(r['w00']):.12f} & {f'{d:.0e}' if d else '0'} \\\\")
    TABLES.mkdir(exist_ok=True)
    (TABLES / "cuda_small_rows.tex").write_text("\n".join(rows) + "\n")
    return rows


CONFIGS = [
    ("serial", "последовательная", 1, "1 ядро"),
    ("openmp 1 x 20", "OpenMP, 20 нитей", 20, "20 ядер"),
    ("mpi 20 processes", "MPI, 20 процессов", 20, "20 ядер"),
    ("hybrid 2 x 10", "MPI + OpenMP, 2 × 10", 20, "20 ядер"),
    ("hybrid 20 x 8", "MPI + OpenMP, 20 × 8", 20, "20 ядер, 8 нитей на ядро"),
    ("cuda 1 gpu", "MPI + CUDA, 1 GPU", 1, "1 GPU"),
    ("cuda 2 gpu", "MPI + CUDA, 2 GPU", 2, "2 GPU"),
]

CPU_PARTS = [("setup", "заполнение коэффициентов"), ("start", "старт метода"), ("ap", "цикл $Ap$"),
             ("update", "цикл обновления $w$, $r$"), ("direction", "цикл направления $p$"),
             ("mpi_halo", "обмен гало (\\texttt{MPI\\_Sendrecv})"),
             ("mpi_allreduce", "\\texttt{MPI\\_Allreduce}")]
GPU_PARTS = [("host_alloc", "память на хосте"), ("alloc", "выделение памяти GPU"),
             ("k_setup", "ядро коэффициентов"), ("k_start", "ядро старта"), ("k_ap", "ядро $Ap$"),
             ("k_update", "ядро обновления"), ("k_direction", "ядро направления"),
             ("k_reduce", "сложение частичных сумм"), ("k_halo", "ядра сборки и раскладки гало"),
             ("h2d", "копирование хост $\\to$ GPU"), ("d2h", "копирование GPU $\\to$ хост"),
             ("mpi_halo", "обмен гало (\\texttt{MPI\\_Sendrecv})"),
             ("mpi_allreduce", "\\texttt{MPI\\_Allreduce}"), ("free", "освобождение памяти GPU")]


def transposed(columns, parts):
    lines = []
    for key, name in parts:
        lines.append(f"{name} & " + " & ".join(fmt(float(t.get(key, 0))) for t in columns) + " \\\\")
    lines.append("\\midrule")
    lines.append("всего & " + " & ".join(fmt(float(t["total"])) for t in columns) + " \\\\")
    return "\n".join(lines) + "\n"


def gpu_breakdown(path, big=None):
    _, times = parse(path)
    cols = [t for t in times if t["impl"] == "cuda" and int(t["M"]) >= 400 and (big is None or int(t["M"]) <= 1200)]
    if big:
        cols += [t for t in parse(big)[1] if t["impl"] == "cuda"]
    TABLES.mkdir(exist_ok=True)
    (TABLES / "cuda_gpu_times.tex").write_text(transposed(cols, GPU_PARTS))
    grids = []
    for t in cols:
        g = f"${t['M']}\\times{t['N']}$"
        if not grids or grids[-1][0] != g:
            grids.append([g, 0])
        grids[-1][1] += 1
    first = " & ".join(f"\\multicolumn{{{n}}}{{c}}{{{g}}}" for g, n in grids)
    second = " & ".join(f"{t['P']} GPU" for t in cols)
    (TABLES / "cuda_gpu_head.tex").write_text(f"Статья & {first} \\\\\n & {second} \\\\\n")


def bench(path):
    results, times = parse(path)
    res = {r["label"]: r for r in results}
    tim = {t["label"]: t for t in times}
    serial = float(res["serial"]["time"])
    w_ref = float(res["serial"]["w00"])
    M, N, iters = res["serial"]["M"], res["serial"]["N"], res["serial"]["iters"]
    rows, plot = [], []
    for label, name, units, resource in CONFIGS:
        if label not in res:
            continue
        r = res[label]
        t = float(r["time"])
        sp = serial / t
        eff = sp / units if not label.startswith("cuda") else None
        d = abs(float(r["w00"]) - w_ref)
        rows.append(f"{name} & {resource} & {fmt(t, 2)} & {sp:.1f} & {'—' if eff is None else f'{eff:.2f}'} & "
                    f"{f'{d:.0e}' if d else '0'} \\\\")
        plot.append((name, sp, eff))

    cpu_cols = [tim[label] for label, *_ in CONFIGS if label in tim and not label.startswith("cuda")]
    TABLES.mkdir(exist_ok=True)
    (TABLES / "bench_rows.tex").write_text("\n".join(rows) + "\n")
    (TABLES / "bench_cpu_times.tex").write_text(transposed(cpu_cols, CPU_PARTS))
    (TABLES / "bench_size.tex").write_text(f"${M}\\times{N}$, {iters} итераций\n")

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    names = [p[0] for p in plot]
    colors = ["#9b9a96" if n.startswith("послед") else "#1baf7a" if "OpenMP," in n and "MPI" not in n
              else "#2a78d6" if n.startswith("MPI,") else "#eb6834" if "OpenMP" in n else "#7c3aed" for n in names]
    y = range(len(plot))
    left.barh(list(y), [p[1] for p in plot], color=colors)
    for i, p in enumerate(plot):
        left.text(p[1], i, f" {p[1]:.1f}", va="center", color=INK, fontsize=9)
    left.set_yticks(list(y), names)
    left.invert_yaxis()
    left.set_xscale("log")
    style(left, "Ускорение относительно последовательной программы", "", f"Сетка {M}×{N}, {iters} итераций")
    eff = [(n, e, c) for (n, _, e), c in zip(plot, colors) if e is not None]
    right.barh(range(len(eff)), [e[1] for e in eff], color=[e[2] for e in eff])
    for i, e in enumerate(eff):
        right.text(e[1], i, f" {e[1]:.2f}", va="center", color=INK, fontsize=9)
    right.set_yticks(range(len(eff)), [e[0] for e in eff])
    right.invert_yaxis()
    right.set_xlim(0, 1.25)
    style(right, "Эффективность = ускорение / число ядер", "", "Эффективность на ядро (CPU)")
    fig.tight_layout()
    fig.savefig(OUT / "bench_speedup.png")
    return rows


def style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    for side in ax.spines.values():
        side.set_visible(False)


def main():
    OUT.mkdir(exist_ok=True)
    small = sys.argv[1]
    print("\n".join(small_tables(small)))
    big = sys.argv[2] if len(sys.argv) > 2 else None
    gpu_breakdown(small, big)
    if big:
        print("\n".join(bench(sys.argv[2])))


if __name__ == "__main__":
    main()
