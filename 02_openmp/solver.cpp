#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <stdint.h>
#include <vector>
#include "solver.h"

const int ATTEMPT = 4;

static double wtime()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static bool write_field(const char *path, const Grid &g, const double *field)
{
    FILE *out = std::fopen(path, "wb");
    int32_t mn[2] = {g.M, g.N};
    bool ok = out && std::fwrite(mn, sizeof mn, 1, out) == 1 && std::fwrite(field, sizeof(double), g.n, out) == g.n;
    if (out)
        ok = std::fclose(out) == 0 && ok;
    return ok;
}

static bool write_dump(const char *path, const Grid &g)
{
    return write_field(path, g, g.w);
}

struct Snapshots {
    int every;
    const char *dir;
    std::vector<double> dw;
    bool ok;
};

static void snapshot(const Grid &g, int it, double alpha, bool last, void *ctx)
{
    Snapshots &snap = *static_cast<Snapshots *>(ctx);
    if (it % snap.every != 0 && !last)
        return;
    snap.dw.assign(g.n, 0);
    for (size_t k = 0; k < g.n; k++)
        snap.dw[k] = alpha * g.p[k];
    char path[1024];
    std::snprintf(path, sizeof path, "%s/w_%d.bin", snap.dir, it);
    snap.ok = write_field(path, g, g.w) && snap.ok;
    std::snprintf(path, sizeof path, "%s/dw_%d.bin", snap.dir, it);
    snap.ok = write_field(path, g, &snap.dw[0]) && snap.ok;
}

static bool read_dump(const char *path, const Grid &g, std::vector<double> &ref)
{
    FILE *in = std::fopen(path, "rb");
    int32_t mn[2] = {0, 0};
    ref.assign(g.n, 0);
    bool ok = in && std::fread(mn, sizeof mn, 1, in) == 1 && mn[0] == g.M && mn[1] == g.N
              && std::fread(&ref[0], sizeof(double), g.n, in) == g.n;
    if (in)
        std::fclose(in);
    return ok;
}

int main(int argc, char **argv)
{
    const char *dump = 0, *history = 0, *ref_path = 0;
    bool exact = false;
    Snapshots snap = {0, 0, std::vector<double>(), true};
    std::vector<const char *> pos;
    for (int a = 1; a < argc; a++) {
        if (std::strcmp(argv[a], "--dump") == 0 && a + 1 < argc)
            dump = argv[++a];
        else if (std::strcmp(argv[a], "--history") == 0 && a + 1 < argc)
            history = argv[++a];
        else if (std::strcmp(argv[a], "--ref") == 0 && a + 1 < argc)
            ref_path = argv[++a];
        else if (std::strcmp(argv[a], "--exact") == 0)
            exact = true;
        else if (std::strcmp(argv[a], "--snap-every") == 0 && a + 2 < argc) {
            snap.every = std::atoi(argv[++a]);
            snap.dir = argv[++a];
        }
        else
            pos.push_back(argv[a]);
    }
    if (pos.size() < 2) {
        std::fprintf(stderr, "usage: %s M N [delta] [--dump file] [--history file] [--ref file] [--exact] [--snap-every K dir]\n", argv[0]);
        return 2;
    }
    const int M = std::atoi(pos[0]), N = std::atoi(pos[1]);
    const double delta = pos.size() > 2 ? std::atof(pos[2]) : 1e-6;

    double t0 = wtime();
    Grid g(M, N);
    setup(g, exact ? exact_coeffs : fictitious_coeffs);

    std::vector<double> ref;
    if (ref_path && !read_dump(ref_path, g, ref)) {
        std::fprintf(stderr, "cannot read reference %s for grid %dx%d\n", ref_path, M, N);
        return 1;
    }
    if (exact && !ref_path) {
        ref.resize(g.n);
        for (int i = 0; i <= M; i++)
            for (int j = 0; j <= N; j++)
                ref[i * g.s + j] = v0(A1 + i * g.h1, A2 + j * g.h2);
    }
    std::vector<IterLog> log;
    int iters = cg(g, delta, history ? &log : 0, ref.empty() ? 0 : &ref[0],
                   snap.every > 0 ? snapshot : 0, &snap);
    double time = wtime() - t0;

    if (iters == (M - 1) * (N - 1))
        std::fprintf(stderr, "WARNING: iteration limit %d reached\n", iters);
    std::printf("RESULT impl=%s attempt=%d M=%d N=%d P=1 T=%d iters=%d time=%.6f w00=%.12f\n",
                exact ? "omp-exact" : "omp", ATTEMPT, M, N, omp_get_max_threads(), iters, time, g.at(M / 2, N / 2));

    if (snap.every > 0 && !snap.ok) {
        std::fprintf(stderr, "cannot write snapshots to %s\n", snap.dir);
        return 1;
    }
    if (dump && !write_dump(dump, g)) {
        std::fprintf(stderr, "cannot write %s\n", dump);
        return 1;
    }
    if (history) {
        FILE *out = std::fopen(history, "w");
        if (!out) {
            std::fprintf(stderr, "cannot write %s\n", history);
            return 1;
        }
        std::fprintf(out, "k dw res err_c err_e dw_in dw_cut dw_fict err_in err_cut err_fict\n");
        for (size_t i = 0; i < log.size(); i++) {
            const IterLog &e = log[i];
            std::fprintf(out, "%d %.6e %.6e %.6e %.6e %.6e %.6e %.6e %.6e %.6e %.6e\n", e.k, e.dw, e.res, e.err_c,
                         e.err_e, e.dw_zone[0], e.dw_zone[1], e.dw_zone[2], e.err_zone[0], e.err_zone[1],
                         e.err_zone[2]);
        }
        std::fclose(out);
    }
    return 0;
}
