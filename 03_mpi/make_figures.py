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


BLOCKS = 16


SERIES3 = [("80x80", "#2a78d6", "o"), ("400x600", "#eb6834", "s"), ("800x1200", "#1baf7a", "^")]


ZONES = [("in", "внутри D", "#2a78d6"), ("cut", "клетки на дуге γ", "#eb6834"), ("fict", "фиктивная область", "#1baf7a")]


def history_table(name):
    path = OUT / "history" / f"real_{name}.txt"
    head = path.read_text().splitlines()[0].split()
    data = np.loadtxt(path, skiprows=1)
    return {key: data[:, i] for i, key in enumerate(head)}


def snapshot_iters(name):
    folder = HERE / "dumps" / f"snap_{name}"
    return sorted(int(f.stem.split("_")[1]) for f in folder.glob("dw_*.bin")), folder


def raw(path):
    data = Path(path).read_bytes()
    M, N = np.frombuffer(data[:8], dtype=np.int32)
    return np.frombuffer(data[8:]).reshape(M + 1, N + 1)


def arc(ax):
    t = np.linspace(np.pi, 1.5 * np.pi, 200)
    ax.plot(1 + np.cos(t), 1 + np.sin(t), color=INK, linewidth=1.0)
    ax.set_aspect("equal")
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])


def convergence_maps(name="800x1200", picks=(300, 900, 1500)):
    iters, folder = snapshot_iters(name)
    picks = [k for k in picks if k in iters] + [iters[-1]]
    ref = raw(HERE / "dumps" / f"ref_{name}.bin")
    M, N = ref.shape[0] - 1, ref.shape[1] - 1
    X, Y = np.meshgrid(np.linspace(-1, 1, M + 1), np.linspace(-1, 1, N + 1), indexing="ij")
    fig, axes = plt.subplots(2, len(picks), figsize=(3.2 * len(picks) + 1, 7.2), dpi=150,
                             gridspec_kw={"hspace": 0.38})
    rows = [("dw", "|w(k) − w(k−1)|"), ("err", "|w(k) − w*|")]
    for r, (kind, label) in enumerate(rows):
        for c, k in enumerate(picks):
            ax = axes[r, c]
            if kind == "dw":
                f = np.abs(raw(folder / f"dw_{k}.bin"))
            else:
                f = np.abs(raw(folder / f"w_{k}.bin") - ref)
            top = f.max()
            img = ax.pcolormesh(X, Y, np.maximum(f / top, 1e-6), cmap="magma_r", norm=LogNorm(1e-4, 1),
                                shading="nearest", rasterized=True)
            arc(ax)
            draw_blocks(ax, M, N, BLOCKS, color="#2a78d6", width=0.8)
            style(ax, "x" if r == 1 else "", "y" if c == 0 else "", f"k = {k}: {label}\nмаксимум {top:.1e}")
            ax.title.set_fontsize(9.5)
        bar = fig.colorbar(img, ax=list(axes[r]), fraction=0.02, pad=0.02)
        bar.outline.set_visible(False)
        bar.ax.tick_params(colors=MUTED, length=0)
        bar.set_label("доля от максимума на снимке", color=MUTED)
    fig.savefig(OUT / "convergence_maps.png", bbox_inches="tight")


def zone_shares(name="800x1200"):
    h = history_table(name)
    k = h["k"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    total = h["dw"] ** 2
    for key, label, color in ZONES:
        left.plot(k, h[f"dw_{key}"] ** 2 / total, color=color, linewidth=1.8, label=label)
        right.plot(k, h[f"err_{key}"], color=color, linewidth=1.8, label=label)
    left.set_yscale("log")
    left.set_ylim(1e-12, 2)
    left.grid(True, color=GRID, linewidth=0.8)
    style(left, "Номер итерации k", "доля ‖w(k) − w(k−1)‖²",
          f"Вклад зон в критерий остановки, {name.replace('x', '×')}")
    left.legend(frameon=False, loc="center right", labelcolor=INK)
    right.set_yscale("log")
    right.grid(True, color=GRID, linewidth=0.8)
    style(right, "Номер итерации k", "max |w(k) − w*| в зоне", "Ошибка по зонам (норма C)")
    right.legend(frameon=False, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(OUT / "zone_shares.png")


def zone_rows():
    rows = []
    for name in ["80x80", "400x600", "800x1200"]:
        h = history_table(name)
        last = {key: v[-1] for key, v in h.items()}
        share = [last[f"dw_{z}"] ** 2 / last["dw"] ** 2 for z, _, _ in ZONES]
        M, N = name.split("x")
        rows.append(f"${M}\\times{N}$ & {int(last['k'])} & {last['dw']:.2e} & "
                    + f"{100 * share[0]:.4f} & " + " & ".join(f"{100 * v:.1e}" for v in share[1:]) + " & "
                    + " & ".join(f"{last[f'err_{z}']:.1e}" for z, _, _ in ZONES) + r" \\")
    (OUT / "zone_rows.tex").write_text("\n".join(rows) + "\n")


def error_ratio():
    fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=150)
    for (name, color, _) in SERIES3:
        h = history_table(name)
        k = h["k"]
        ax.plot(k, h["err_c"] / h["dw"], color=color, linewidth=1.8, label=name.replace("x", "×"))
        ax.plot(k, h["err_e"] / h["dw"], color=color, linewidth=1.2, linestyle=(0, (3, 2)))
        ax.annotate(f"{h['err_c'][-1] / h['dw'][-1]:.0f}", (k[-1], h["err_c"][-1] / h["dw"][-1]),
                    textcoords="offset points", xytext=(6, -3), color=INK, fontsize=9)
    ax.plot([], [], color=MUTED, linewidth=1.8, label="max|w(k) − w*| / ‖w(k) − w(k−1)‖")
    ax.plot([], [], color=MUTED, linewidth=1.2, linestyle=(0, (3, 2)), label="‖w(k) − w*‖ / ‖w(k) − w(k−1)‖")
    ax.set_yscale("log")
    ax.grid(True, color=GRID, linewidth=0.8)
    style(ax, "Номер итерации k", "отношение", "Во сколько раз ошибка больше критерия остановки")
    ax.legend(frameon=False, loc="lower right", labelcolor=INK, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "error_ratio.png")


def distance_to_boundary(M, N):
    X, Y = np.meshgrid(np.linspace(-1, 1, M + 1), np.linspace(-1, 1, N + 1), indexing="ij")
    to_arc = np.hypot(X - 1, Y - 1) - 1
    to_square = np.minimum.reduce([X + 1, 1 - X, Y + 1, 1 - Y])
    return np.minimum(to_arc, to_square), to_arc > 0


def error_by_distance(name="800x1200", picks=(300, 900, 1500)):
    iters, folder = snapshot_iters(name)
    picks = [k for k in picks if k in iters] + [iters[-1]]
    ref = raw(HERE / "dumps" / f"ref_{name}.bin")
    M, N = ref.shape[0] - 1, ref.shape[1] - 1
    dist, inside = distance_to_boundary(M, N)
    edges = np.linspace(0, dist[inside].max(), 31)
    band = np.digitize(dist[inside], edges) - 1
    mid = (edges[:-1] + edges[1:]) / 2
    colors = ["#eb6834", "#1baf7a", "#2a78d6", INK]
    fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=150)
    for k, color in zip(picks, colors):
        err = np.abs(raw(folder / f"w_{k}.bin") - ref)[inside]
        mean = np.array([err[band == b].mean() for b in range(len(mid))])
        top = np.array([err[band == b].max() for b in range(len(mid))])
        ax.plot(mid, mean, color=color, linewidth=1.8, label=f"k = {k}")
        ax.plot(mid, top, color=color, linewidth=1.0, linestyle=(0, (3, 2)))
    ax.plot([], [], color=MUTED, linewidth=1.8, label="среднее в полосе")
    ax.plot([], [], color=MUTED, linewidth=1.0, linestyle=(0, (3, 2)), label="максимум в полосе")
    ax.set_yscale("log")
    ax.grid(True, color=GRID, linewidth=0.8)
    style(ax, "Расстояние до границы ∂D", "|w(k) − w*|",
          f"Ошибка по расстоянию до границы, {name.replace('x', '×')}")
    ax.legend(frameon=False, loc="lower right", labelcolor=INK, fontsize=8.5, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "error_by_distance.png")


def error_diagonal(name="800x1200", picks=(300, 900, 1500)):
    iters, folder = snapshot_iters(name)
    picks = [k for k in picks if k in iters] + [iters[-1]]
    ref = raw(HERE / "dumps" / f"ref_{name}.bin")
    M, N = ref.shape[0] - 1, ref.shape[1] - 1
    corner = 1 - 1 / np.sqrt(2)
    pts = [(i, i * N // M) for i in range(M + 1) if (i * N) % M == 0 and -1 + 2 * i / M <= corner]
    ii, jj = np.array(pts).T
    x = -1 + 2 * ii / M
    t = np.hypot(x + 1, x + 1)
    colors = ["#eb6834", "#1baf7a", "#2a78d6", INK]
    fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=150)
    for k, color in zip(picks, colors):
        e = (raw(folder / f"w_{k}.bin") - ref)[ii, jj]
        ax.plot(t, e / np.abs(e).max(), color=color, linewidth=1.8,
                label=f"k = {k}, максимум на диагонали {np.abs(e).max():.1e}")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xlim(0, t[-1])
    ax.grid(True, color=GRID, linewidth=0.8)
    style(ax, "Расстояние вдоль диагонали от (−1, −1) до дуги γ", "(w(k) − w*) / max|w(k) − w*|",
          f"Ошибка вдоль диагонали x = y, {name.replace('x', '×')}")
    ax.legend(frameon=False, loc="lower left", labelcolor=INK, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "error_diagonal.png")


def block_shares(name="800x1200", picks=(300, 900, 1500)):
    iters, folder = snapshot_iters(name)
    picks = [k for k in picks if k in iters] + [iters[-1]]
    ref = raw(HERE / "dumps" / f"ref_{name}.bin")
    M, N = ref.shape[0] - 1, ref.shape[1] - 1
    px, py, _ = choose_decomp(M, N, BLOCKS)
    fig, axes = plt.subplots(2, len(picks), figsize=(3.0 * len(picks) + 1, 6.4), dpi=150,
                             gridspec_kw={"hspace": 0.45})
    for c, k in enumerate(picks):
        dw = raw(folder / f"dw_{k}.bin")
        err = np.abs(raw(folder / f"w_{k}.bin") - ref)
        share = np.zeros((px, py))
        emax = np.zeros((px, py))
        for a in range(px):
            i0, ni = split(M - 1, px, a)
            for b in range(py):
                j0, nj = split(N - 1, py, b)
                share[a, b] = (dw[i0:i0 + ni, j0:j0 + nj] ** 2).sum()
                emax[a, b] = err[i0:i0 + ni, j0:j0 + nj].max()
        share /= share.sum()
        for r, (data, fmt, title) in enumerate([(100 * share, "{:.0f}", "доля в критерии, %"),
                                                (emax / emax.max(), "{:.2f}", "ошибка / максимум")]):
            ax = axes[r, c]
            ax.imshow(data.T, origin="lower", cmap="Blues", extent=(-1, 1, -1, 1), vmin=0, vmax=data.max())
            for a in range(px):
                for b in range(py):
                    x = -1 + (a + 0.5) * 2 / px
                    y = -1 + (b + 0.5) * 2 / py
                    v = data[a, b]
                    ax.text(x, y, fmt.format(v), ha="center", va="center", fontsize=8,
                            color="white" if v > 0.6 * data.max() else INK)
            arc(ax)
            style(ax, "x" if r == 1 else "", "y" if c == 0 else "", f"k = {k}\n{title}")
            ax.title.set_fontsize(9.5)
    fig.savefig(OUT / "block_shares.png", bbox_inches="tight")


def main():
    OUT.mkdir(exist_ok=True)
    decomposition()
    binding()
    if (HERE / "results" / "history" / "real_800x1200.txt").exists() and (HERE / "dumps" / "snap_800x1200").exists():
        zone_shares()
        zone_rows()
        convergence_maps()
        error_ratio()
        error_by_distance()
        error_diagonal()
        block_shares()
    dumps = HERE / "dumps"
    if (dumps / "serial_80x80.bin").exists() and (dumps / "mpi_80x80_p4.bin").exists():
        check80(dumps / "serial_80x80.bin", dumps / "mpi_80x80_p4.bin", 4)
    if len(sys.argv) > 1:
        solution(sys.argv[1], 16)


if __name__ == "__main__":
    main()
