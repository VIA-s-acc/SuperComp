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
    ("hybrid 20 x 8", "MPI + OpenMP, 20 × 8", 20, "20 ядер, 160 потоков"),
    ("cuda 1 gpu", "MPI + CUDA, 1 GPU", 1, "1 GPU"),
    ("cuda 2 gpu", "MPI + CUDA, 2 GPU", 2, "2 GPU"),
]

CPU_PARTS = ["setup", "start", "ap", "update", "direction", "mpi_halo", "mpi_allreduce"]
GPU_PARTS = ["setup", "alloc", "h2d", "k_start", "k_ap", "k_update", "k_direction", "k_reduce", "k_halo", "d2h",
             "mpi_halo", "mpi_allreduce", "free_gpu"]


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

    cpu_rows, gpu_rows = [], []
    for label, name, _, _ in CONFIGS:
        if label not in tim:
            continue
        t = tim[label]
        if label.startswith("cuda"):
            loops = sum(float(t[k]) for k in ["k_start", "k_ap", "k_update", "k_direction", "k_reduce"])
            gpu_rows.append(f"{name} & " + " & ".join(fmt(float(t[k])) for k in GPU_PARTS) +
                            f" & {fmt(float(t['total']))} \\\\")
        else:
            vals = [float(t.get(k, 0)) for k in CPU_PARTS]
            cpu_rows.append(f"{name} & " + " & ".join(fmt(v) for v in vals) + f" & {fmt(float(t['total']))} \\\\")
    TABLES.mkdir(exist_ok=True)
    (TABLES / "bench_rows.tex").write_text("\n".join(rows) + "\n")
    (TABLES / "bench_cpu_times.tex").write_text("\n".join(cpu_rows) + "\n")
    (TABLES / "bench_gpu_times.tex").write_text("\n".join(gpu_rows) + "\n")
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
    small, big = sys.argv[1], sys.argv[2]
    print("\n".join(small_tables(small)))
    print("\n".join(bench(big)))


if __name__ == "__main__":
    main()
