#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mpi.h>
#include <vector>
#include "decomp.h"
#include "solver.h"

static int rank = 0, nprocs = 1, failures = 0;

static void check(bool ok, const char *name, const char *details)
{
    if (rank != 0)
        return;
    std::printf("%s  %-58s %s\n", ok ? "PASS" : "FAIL", name, details);
    if (!ok)
        failures++;
}

struct Run {
    int iters;
    std::vector<double> w;
};

static Run solve(MPI_Comm comm, int M, int N, double delta, int max_iter)
{
    int size, r, coords[2];
    MPI_Comm_size(comm, &size);
    Decomp d = choose_decomp(M, N, size);
    int dims[2] = {d.px, d.py}, periods[2] = {0, 0};
    MPI_Comm cart;
    MPI_Cart_create(comm, 2, dims, periods, 0, &cart);
    MPI_Comm_rank(cart, &r);
    MPI_Cart_coords(cart, r, 2, coords);
    int i0, ni, j0, nj;
    split(M - 1, d.px, coords[0], i0, ni);
    split(N - 1, d.py, coords[1], j0, nj);
    Grid g(M, N, i0, ni, j0, nj);
    setup(g, fictitious_coeffs);
    double gt[GT_COUNT], ct[CT_COUNT];
    Run run;
    {
        Halo halo(cart, ni, nj);
        run.iters = cg(g, halo, delta, max_iter, gt, ct);
    }
    run.w = gather(g, cart);
    MPI_Comm_free(&cart);
    return run;
}

static Run cpu_reference(int M, int N, double delta)
{
    const double h1 = (B1 - A1) / M, h2 = (B2 - A2) / N, ih1 = 1 / (h1 * h1), ih2 = 1 / (h2 * h2);
    const int s = N + 1;
    const size_t n = size_t(M + 1) * (N + 1);
    std::vector<double> D(n, 1), w(n, 0), r(n, 0), p(n, 0), Ap(n, 0);
    for (int i = 0; i <= M; i++)
        for (int j = 0; j <= N; j++) {
            double x = A1 + i * h1, y = A2 + j * h2;
            int k = i * s + j;
            if (i == 0 || i == M || j == 0 || j == N) {
                w[k] = v0(x, y);
                continue;
            }
            double Q, F;
            fictitious_coeffs(x, y, h1, h2, Q, F);
            D[k] = 2 * ih1 + 2 * ih2 + Q;
            r[k] = F + Q * v0(x, y);
        }
    double zr = 0;
    for (int i = 1; i < M; i++)
        for (int j = 1; j < N; j++) {
            int k = i * s + j;
            r[k] -= D[k] * w[k] - ih1 * (w[k - s] + w[k + s]) - ih2 * (w[k - 1] + w[k + 1]);
            p[k] = r[k] / D[k];
            zr += p[k] * r[k];
        }
    Run run;
    run.iters = 0;
    for (int it = 1; it <= (M - 1) * (N - 1); it++) {
        double pap = 0, pp = 0;
        for (int i = 1; i < M; i++)
            for (int j = 1; j < N; j++) {
                int k = i * s + j;
                Ap[k] = D[k] * p[k] - ih1 * (p[k - s] + p[k + s]) - ih2 * (p[k - 1] + p[k + 1]);
                pap += Ap[k] * p[k];
                pp += p[k] * p[k];
            }
        double alpha = zr / pap, zn = 0;
        for (int i = 1; i < M; i++)
            for (int j = 1; j < N; j++) {
                int k = i * s + j;
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
                zn += r[k] * r[k] / D[k];
            }
        run.iters = it;
        if (std::fabs(alpha) * std::sqrt(h1 * h2 * pp) < delta)
            break;
        double beta = zn / zr;
        zr = zn;
        for (int i = 1; i < M; i++)
            for (int j = 1; j < N; j++) {
                int k = i * s + j;
                p[k] = r[k] / D[k] + beta * p[k];
            }
    }
    run.w = w;
    return run;
}

static double max_diff(const std::vector<double> &a, const std::vector<double> &b)
{
    double d = 0;
    for (size_t k = 0; k < a.size(); k++)
        d = std::max(d, std::fabs(a[k] - b[k]));
    return d;
}

static void test_reference()
{
    Run run = solve(MPI_COMM_WORLD, 80, 80, 1e-6, 79 * 79);
    if (rank != 0)
        return;
    double w00 = run.w[40 * 81 + 40];
    char buf[128];
    std::snprintf(buf, sizeof buf, "iters %d, w(0,0) = %.12f", run.iters, w00);
    check(run.iters == 167 && std::fabs(w00 - 0.241097385417) < 1e-10,
          "reference: 80x80 gives 167 iterations, w(0,0) of serial", buf);
}

static void test_cpu()
{
    const int grids[3][2] = {{80, 80}, {41, 67}, {200, 300}};
    for (int t = 0; t < 3; t++) {
        const int M = grids[t][0], N = grids[t][1];
        Run gpu = solve(MPI_COMM_WORLD, M, N, 1e-6, (M - 1) * (N - 1));
        if (rank != 0)
            continue;
        Run cpu = cpu_reference(M, N, 1e-6);
        double d = max_diff(gpu.w, cpu.w);
        char name[96], buf[128];
        std::snprintf(name, sizeof name, "gpu: %dx%d on %d processes = CPU solution", M, N, nprocs);
        std::snprintf(buf, sizeof buf, "iters %d / %d, max diff over all nodes %.1e", gpu.iters, cpu.iters, d);
        check(gpu.iters == cpu.iters && d < 1e-10, name, buf);
    }
}

static void test_processes()
{
    Run all = solve(MPI_COMM_WORLD, 41, 67, 1e-6, 40 * 66);
    Run one;
    if (rank == 0)
        one = solve(MPI_COMM_SELF, 41, 67, 1e-6, 40 * 66);
    if (rank != 0)
        return;
    char name[96], buf[128];
    std::snprintf(name, sizeof name, "processes: 41x67 on %d processes = 1 process", nprocs);
    std::snprintf(buf, sizeof buf, "iters %d / %d, max diff %.1e", all.iters, one.iters, max_diff(all.w, one.w));
    check(all.iters == one.iters && max_diff(all.w, one.w) < 1e-12, name, buf);
}

static void test_max_iter()
{
    Run run = solve(MPI_COMM_WORLD, 80, 80, 1e-6, 25);
    if (rank != 0)
        return;
    char buf[64];
    std::snprintf(buf, sizeof buf, "iters %d", run.iters);
    check(run.iters == 25, "max-iter: stops after 25 iterations", buf);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    char name[128];
    if (gpu_select(rank, name, sizeof name) == 0) {
        std::fprintf(stderr, "rank %d: no CUDA device\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }
    if (rank == 0)
        std::printf("== %d processes, device %s\n", nprocs, name);
    test_reference();
    test_cpu();
    test_processes();
    test_max_iter();
    if (rank == 0)
        std::printf("%s: %d failed\n", failures ? "FAILED" : "OK", failures);
    MPI_Bcast(&failures, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return failures ? 1 : 0;
}
