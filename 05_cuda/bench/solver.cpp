#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mpi.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdint.h>
#include <vector>
#include "decomp.h"
#include "solver.h"

const int ATTEMPT = 3;
#ifdef _OPENMP
const char *const IMPL = "hybrid";
static int threads() { return omp_get_max_threads(); }
#else
const char *const IMPL = "mpi";
static int threads() { return 1; }
#endif

#if defined(__ibmxl__) || defined(__xlC__)
const char *const COMPILER = "xl";
#elif defined(__clang__)
const char *const COMPILER = "clang";
#elif defined(__GNUC__)
const char *const COMPILER = "gcc";
#else
const char *const COMPILER = "other";
#endif

static bool write_full(const char *path, const Grid &g, const std::vector<double> &w)
{
    FILE *out = std::fopen(path, "wb");
    int32_t mn[2] = {g.M, g.N};
    bool ok = out && std::fwrite(mn, sizeof mn, 1, out) == 1 && std::fwrite(&w[0], sizeof(double), w.size(), out) == w.size();
    if (out)
        ok = std::fclose(out) == 0 && ok;
    return ok;
}

static bool read_ref(const char *path, const Grid &g, std::vector<double> &ref)
{
    FILE *in = std::fopen(path, "rb");
    int32_t mn[2] = {0, 0};
    std::vector<double> full(size_t(g.M + 1) * (g.N + 1));
    bool ok = in && std::fread(mn, sizeof mn, 1, in) == 1 && mn[0] == g.M && mn[1] == g.N
              && std::fread(&full[0], sizeof(double), full.size(), in) == full.size();
    if (in)
        std::fclose(in);
    ref.assign(g.n, 0);
    for (int li = 0; ok && li <= g.ni + 1; li++)
        for (int lj = 0; lj <= g.nj + 1; lj++)
            ref[li * g.s + lj] = full[size_t(g.i0 - 1 + li) * (g.N + 1) + g.j0 - 1 + lj];
    return ok;
}

struct Snapshots {
    int every;
    const char *dir;
    std::vector<double> dw;
    int ok;
};

static void snapshot(const Grid &g, MPI_Comm cart, int it, double alpha, bool last, void *ctx)
{
    Snapshots &snap = *static_cast<Snapshots *>(ctx);
    if (it % snap.every != 0 && !last)
        return;
    int rank;
    MPI_Comm_rank(cart, &rank);
    snap.dw.assign(g.n, 0);
    for (size_t k = 0; k < g.n; k++)
        snap.dw[k] = alpha * g.p[k];
    std::vector<double> w = gather(g, cart), dw = gather_field(g, &snap.dw[0], false, cart);
    if (rank != 0)
        return;
    char path[1024];
    std::snprintf(path, sizeof path, "%s/w_%d.bin", snap.dir, it);
    snap.ok = write_full(path, g, w) && snap.ok;
    std::snprintf(path, sizeof path, "%s/dw_%d.bin", snap.dir, it);
    snap.ok = write_full(path, g, dw) && snap.ok;
}

static bool gather_dump(const char *path, const Grid &g, MPI_Comm cart, int rank)
{
    std::vector<double> w = gather(g, cart);
    int ok = 1;
    if (rank == 0) {
        FILE *out = std::fopen(path, "wb");
        int32_t mn[2] = {g.M, g.N};
        ok = out && std::fwrite(mn, sizeof mn, 1, out) == 1 && std::fwrite(&w[0], sizeof(double), w.size(), out) == w.size();
        if (out)
            ok = std::fclose(out) == 0 && ok;
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, cart);
    return ok;
}

static int run(int argc, char **argv)
{
    int size, world_rank;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    const char *dump = 0, *history = 0, *ref_path = 0;
    Snapshots snap = {0, 0, std::vector<double>(), 1};
    int limit = 0;
    std::vector<const char *> pos;
    for (int a = 1; a < argc; a++) {
        if (std::strcmp(argv[a], "--dump") == 0 && a + 1 < argc)
            dump = argv[++a];
        else if (std::strcmp(argv[a], "--history") == 0 && a + 1 < argc)
            history = argv[++a];
        else if (std::strcmp(argv[a], "--ref") == 0 && a + 1 < argc)
            ref_path = argv[++a];
        else if (std::strcmp(argv[a], "--max-iter") == 0 && a + 1 < argc)
            limit = std::atoi(argv[++a]);
        else if (std::strcmp(argv[a], "--snap-every") == 0 && a + 2 < argc) {
            snap.every = std::atoi(argv[++a]);
            snap.dir = argv[++a];
        }
        else
            pos.push_back(argv[a]);
    }
    if (pos.size() < 2) {
        if (world_rank == 0)
            std::fprintf(stderr, "usage: %s M N [delta] [--dump file] [--history file] [--ref file] [--snap-every K dir] [--max-iter K]\n", argv[0]);
        return 2;
    }
    const int M = std::atoi(pos[0]), N = std::atoi(pos[1]);
    const double delta = pos.size() > 2 ? std::atof(pos[2]) : 1e-6;

    Decomp d = choose_decomp(M, N, size);
    if (d.px == 0) {
        if (world_rank == 0)
            std::fprintf(stderr, "cannot split %dx%d grid between %d processes\n", M, N, size);
        return 2;
    }
    if (world_rank == 0 && d.worst_ratio > 2)
        std::fprintf(stderr, "WARNING: %dx%d blocks have node ratio %.3f outside [1/2, 2]\n", d.px, d.py, d.worst_ratio);

    int dims[2] = {d.px, d.py}, periods[2] = {0, 0}, coords[2], rank;
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart);
    MPI_Comm_rank(cart, &rank);
    MPI_Cart_coords(cart, rank, 2, coords);

    int i0, ni, j0, nj;
    split(M - 1, d.px, coords[0], i0, ni);
    split(N - 1, d.py, coords[1], j0, nj);

    MPI_Barrier(cart);
    double t0 = MPI_Wtime();
    Grid g(M, N, i0, ni, j0, nj);
    setup(g, fictitious_coeffs);
    double t_setup = MPI_Wtime() - t0;
    std::vector<IterLog> log;
    std::vector<double> ref;
    int ref_ok = !ref_path || read_ref(ref_path, g, ref);
    MPI_Allreduce(MPI_IN_PLACE, &ref_ok, 1, MPI_INT, MPI_MIN, cart);
    if (!ref_ok) {
        if (rank == 0)
            std::fprintf(stderr, "cannot read reference %s for grid %dx%d\n", ref_path, M, N);
        MPI_Comm_free(&cart);
        return 1;
    }
    int iters;
    double lt[LT_COUNT];
    {
        Halo halo(cart, ni, nj);
        iters = cg(g, halo, delta, history ? &log : 0, ref.empty() ? 0 : &ref[0],
                   snap.every > 0 ? snapshot : 0, &snap, limit, lt);
    }
    double local[LT_COUNT + 2], times[LT_COUNT + 2];
    local[0] = MPI_Wtime() - t0;
    local[1] = t_setup;
    for (int i = 0; i < LT_COUNT; i++)
        local[2 + i] = lt[i];
    MPI_Reduce(local, times, LT_COUNT + 2, MPI_DOUBLE, MPI_MAX, 0, cart);
    double time = times[0];

    int ic = M / 2 - i0 + 1, jc = N / 2 - j0 + 1;
    double local_w00 = ic >= 1 && ic <= ni && jc >= 1 && jc <= nj ? g.w[ic * g.s + jc] : 0, w00;
    MPI_Reduce(&local_w00, &w00, 1, MPI_DOUBLE, MPI_SUM, 0, cart);

    if (rank == 0) {
        if (iters == (M - 1) * (N - 1) && limit == 0)
            std::fprintf(stderr, "WARNING: iteration limit %d reached\n", iters);
        std::printf("RESULT impl=%s attempt=%d M=%d N=%d P=%d T=%d iters=%d time=%.6f w00=%.12f decomp=%dx%d cc=%s bin=%s\n",
                    IMPL, ATTEMPT, M, N, size, threads(), iters, time, w00, d.px, d.py, COMPILER, argv[0]);
        std::printf("TIMES impl=%s M=%d N=%d P=%d T=%d iters=%d total=%.6f setup=%.6f start=%.6f ap=%.6f update=%.6f "
                    "direction=%.6f mpi_halo=%.6f mpi_allreduce=%.6f\n", IMPL, M, N, size, threads(), iters, times[0],
                    times[1], times[2 + LT_START], times[2 + LT_AP], times[2 + LT_UPDATE], times[2 + LT_DIR],
                    times[2 + LT_HALO], times[2 + LT_ALLREDUCE]);
    }

    int status = 0;
    if (snap.every > 0 && rank == 0 && !snap.ok) {
        std::fprintf(stderr, "cannot write snapshots to %s\n", snap.dir);
        status = 1;
    }
    if (dump && !gather_dump(dump, g, cart, rank)) {
        if (rank == 0)
            std::fprintf(stderr, "cannot write %s\n", dump);
        status = 1;
    }
    if (history && rank == 0) {
        FILE *out = std::fopen(history, "w");
        if (out) {
            std::fprintf(out, "k dw res err_c err_e dw_in dw_cut dw_fict err_in err_cut err_fict\n");
            for (size_t i = 0; i < log.size(); i++) {
                const IterLog &e = log[i];
                std::fprintf(out, "%d %.6e %.6e %.6e %.6e %.6e %.6e %.6e %.6e %.6e %.6e\n", e.k, e.dw, e.res, e.err_c,
                             e.err_e, e.dw_zone[0], e.dw_zone[1], e.dw_zone[2], e.err_zone[0], e.err_zone[1],
                             e.err_zone[2]);
            }
            std::fclose(out);
        } else {
            std::fprintf(stderr, "cannot write %s\n", history);
            status = 1;
        }
    }
    MPI_Comm_free(&cart);
    return status;
}

int main(int argc, char **argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int status = provided < MPI_THREAD_FUNNELED ? 3 : run(argc, argv);
    if (status == 3)
        std::fprintf(stderr, "MPI_THREAD_FUNNELED is not supported\n");
    MPI_Finalize();
    return status;
}
