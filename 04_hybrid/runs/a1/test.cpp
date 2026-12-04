#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mpi.h>
#include <omp.h>
#include <vector>
#include "decomp.h"
#include "solver.h"

static int rank = 0, nprocs = 1, failures = 0;

static void check(bool ok, const char *name, const char *details)
{
    if (rank != 0)
        return;
    std::printf("%s  %-60s %s\n", ok ? "PASS" : "FAIL", name, details);
    if (!ok)
        failures++;
}

struct Run {
    int iters;
    Decomp d;
    std::vector<double> w;
    std::vector<IterLog> log;
    int zones[ZONES];
};

static Run solve(MPI_Comm comm, int M, int N, double delta, bool history = false)
{
    int size, r, coords[2];
    MPI_Comm_size(comm, &size);
    Run run;
    run.d = choose_decomp(M, N, size);
    int dims[2] = {run.d.px, run.d.py}, periods[2] = {0, 0};
    MPI_Comm cart;
    MPI_Cart_create(comm, 2, dims, periods, 0, &cart);
    MPI_Comm_rank(cart, &r);
    MPI_Cart_coords(cart, r, 2, coords);
    int i0, ni, j0, nj;
    split(M - 1, run.d.px, coords[0], i0, ni);
    split(N - 1, run.d.py, coords[1], j0, nj);
    Grid g(M, N, i0, ni, j0, nj);
    setup(g, fictitious_coeffs);
    for (int z = 0; z < ZONES; z++)
        run.zones[z] = 0;
    for (int li = 1; li <= ni; li++)
        for (int lj = 1; lj <= nj; lj++)
            run.zones[g.zone[li * g.s + lj]]++;
    MPI_Allreduce(MPI_IN_PLACE, run.zones, ZONES, MPI_INT, MPI_SUM, cart);
    {
        Halo halo(cart, ni, nj);
        run.iters = cg(g, halo, delta, history ? &run.log : 0);
    }
    run.w = gather(g, cart);
    MPI_Comm_free(&cart);
    return run;
}

static void test_decomp()
{
    const int grids[4][2] = {{80, 80}, {400, 600}, {800, 1200}, {41, 67}};
    bool cover = true, even = true;
    for (int t = 0; t < 4; t++)
        for (int P = 1; P <= 32; P++) {
            Decomp d = choose_decomp(grids[t][0], grids[t][1], P);
            cover = cover && d.px * d.py == P;
            const int n[2] = {grids[t][0] - 1, grids[t][1] - 1}, parts[2] = {d.px, d.py};
            for (int a = 0; a < 2; a++) {
                int next = 1, lo = n[a], hi = 0;
                for (int c = 0; c < parts[a]; c++) {
                    int first, count;
                    split(n[a], parts[a], c, first, count);
                    cover = cover && first == next;
                    next = first + count;
                    lo = std::min(lo, count);
                    hi = std::max(hi, count);
                }
                cover = cover && next == n[a] + 1;
                even = even && hi - lo <= 1;
            }
        }
    check(cover, "decomp: px*py = P, blocks cover every node once", "grids 80, 400x600, 800x1200, 41x67; P = 1..32");
    check(even, "decomp: block sizes differ by at most 1 in x and in y", "");

    const int table[9][3] = {{80, 80, 4}, {400, 600, 2}, {400, 600, 4}, {400, 600, 8}, {400, 600, 16},
                             {400, 600, 32}, {800, 1200, 4}, {800, 1200, 16}, {800, 1200, 32}};
    double worst = 0;
    for (int t = 0; t < 9; t++)
        worst = std::max(worst, choose_decomp(table[t][0], table[t][1], table[t][2]).worst_ratio);
    char buf[128];
    std::snprintf(buf, sizeof buf, "worst ratio %.3f", worst);
    check(worst <= 2, "decomp: node ratio in [1/2, 2] for all table grids and P", buf);
    double r2 = choose_decomp(80, 80, 2).worst_ratio;
    std::snprintf(buf, sizeof buf, "1x2, ratio %.3f", r2);
    check(r2 > 2 && r2 < 2.03, "decomp: 80x80 on 2 processes cannot meet [1/2, 2]", buf);
}

static double label(int i, int j)
{
    return 1000.0 * i + j + 0.5;
}

static void test_halo()
{
    const int M = 41, N = 67;
    Decomp d = choose_decomp(M, N, nprocs);
    int dims[2] = {d.px, d.py}, periods[2] = {0, 0}, coords[2], r;
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    MPI_Comm_rank(cart, &r);
    MPI_Cart_coords(cart, r, 2, coords);
    int i0, ni, j0, nj;
    split(M - 1, d.px, coords[0], i0, ni);
    split(N - 1, d.py, coords[1], j0, nj);
    Grid g(M, N, i0, ni, j0, nj);
    for (int li = 1; li <= ni; li++)
        for (int lj = 1; lj <= nj; lj++)
            g.p[li * g.s + lj] = label(i0 - 1 + li, j0 - 1 + lj);

    int bad = 0, checked = 0;
    {
        Halo halo(cart, ni, nj);
        halo.exchange(g.p);
    }
    for (int li = 0; li <= ni + 1; li++)
        for (int lj = 0; lj <= nj + 1; lj++) {
            bool row = li == 0 || li == ni + 1, col = lj == 0 || lj == nj + 1;
            if (row == col)
                continue;
            int i = i0 - 1 + li, j = j0 - 1 + lj;
            if (i <= 0 || i >= M || j <= 0 || j >= N)
                continue;
            checked++;
            bad += g.p[li * g.s + lj] != label(i, j);
        }
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_SUM, cart);
    MPI_Allreduce(MPI_IN_PLACE, &checked, 1, MPI_INT, MPI_SUM, cart);
    MPI_Comm_free(&cart);
    char buf[128];
    std::snprintf(buf, sizeof buf, "%dx%d blocks, %d halo nodes, %d wrong", d.px, d.py, checked, bad);
    check(bad == 0, "halo: every halo node gets the neighbour's value", buf);
}

static void test_same_as_one_process()
{
    const int grids[2][2] = {{80, 80}, {41, 67}};
    for (int t = 0; t < 2; t++) {
        const int M = grids[t][0], N = grids[t][1];
        Run all = solve(MPI_COMM_WORLD, M, N, 1e-6);
        Run one;
        if (rank == 0)
            one = solve(MPI_COMM_SELF, M, N, 1e-6);
        if (rank != 0)
            continue;
        double diff = 0;
        for (size_t k = 0; k < all.w.size(); k++)
            diff = std::max(diff, std::fabs(all.w[k] - one.w[k]));
        char name[96], buf[128];
        std::snprintf(name, sizeof name, "processes: %dx%d on %d processes = 1 process", M, N, nprocs);
        std::snprintf(buf, sizeof buf, "%dx%d, iters %d / %d, max diff %.1e",
                      all.d.px, all.d.py, all.iters, one.iters, diff);
        check(all.iters == one.iters && diff < 1e-12, name, buf);
    }
}

static void test_reference()
{
    Run run = solve(MPI_COMM_WORLD, 80, 80, 1e-6, true);
    if (rank != 0)
        return;
    double w00 = run.w[40 * 81 + 40];
    char buf[128];
    std::snprintf(buf, sizeof buf, "iters %d, w(0,0) = %.12f", run.iters, w00);
    check(run.iters == 167 && std::fabs(w00 - 0.241097385417) < 1e-11,
          "reference: 80x80 gives 167 iterations, w(0,0) of serial", buf);

    bool ok = int(run.log.size()) == run.iters && run.log.back().dw < 1e-6;
    for (size_t k = 0; k + 1 < run.log.size(); k++)
        ok = ok && run.log[k].k == int(k) + 1 && run.log[k].dw >= 1e-6;
    std::snprintf(buf, sizeof buf, "%zu records, last dw %.2e", run.log.size(), run.log.back().dw);
    check(ok, "history: one record per iteration, stops at first dw < delta", buf);
}

static void test_zones()
{
    Run all = solve(MPI_COMM_WORLD, 80, 80, 1e-6, true);
    Run one;
    if (rank == 0)
        one = solve(MPI_COMM_SELF, 80, 80, 1e-6, true);
    if (rank != 0)
        return;
    char buf[160];
    std::snprintf(buf, sizeof buf, "%d / %d / %d nodes", all.zones[0], all.zones[1], all.zones[2]);
    check(all.zones[0] == 4985 && all.zones[1] == 79 && all.zones[2] == 1177,
          "zones: 80x80 splits into 4985 inside, 79 cut, 1177 fictitious", buf);

    double sum_err = 0, cmp_err = 0;
    bool same = all.log.size() == one.log.size();
    for (size_t i = 0; same && i < all.log.size(); i++) {
        const IterLog &a = all.log[i], &b = one.log[i];
        double sq = 0;
        for (int z = 0; z < ZONES; z++) {
            sq += a.dw_zone[z] * a.dw_zone[z];
            cmp_err = std::max(cmp_err, std::fabs(a.dw_zone[z] - b.dw_zone[z]) / b.dw_zone[z]);
        }
        sum_err = std::max(sum_err, std::fabs(std::sqrt(sq) - a.dw) / a.dw);
    }
    std::snprintf(buf, sizeof buf, "worst relative mismatch %.1e", sum_err);
    check(same && sum_err < 1e-12, "zones: parts add up to ||w(k) - w(k-1)||", buf);
    std::snprintf(buf, sizeof buf, "worst relative difference %.1e over %zu iterations", cmp_err, all.log.size());
    check(same && cmp_err < 1e-9, "zones: per-zone history on P processes = 1 process", buf);
}

static void test_threads()
{
    const int grids[2][2] = {{80, 80}, {41, 67}};
    for (int t = 0; t < 2; t++) {
        const int M = grids[t][0], N = grids[t][1];
        omp_set_num_threads(1);
        Run one = solve(MPI_COMM_WORLD, M, N, 1e-6);
        omp_set_num_threads(4);
        Run four = solve(MPI_COMM_WORLD, M, N, 1e-6);
        if (rank != 0)
            continue;
        double diff = 0;
        for (size_t k = 0; k < one.w.size(); k++)
            diff = std::max(diff, std::fabs(four.w[k] - one.w[k]));
        char name[96], buf[128];
        std::snprintf(name, sizeof name, "threads: %dx%d, 4 threads = 1 thread per process", M, N);
        std::snprintf(buf, sizeof buf, "iters %d / %d, max diff %.1e", four.iters, one.iters, diff);
        check(four.iters == one.iters && diff < 1e-12, name, buf);
    }
}

int main(int argc, char **argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    if (rank == 0)
        std::printf("== %d processes\n", nprocs);
    if (rank == 0)
        test_decomp();
    test_halo();
    test_same_as_one_process();
    test_reference();
    test_zones();
    test_threads();
    if (rank == 0)
        std::printf("%s: %d failed\n", failures ? "FAILED" : "OK", failures);
    MPI_Bcast(&failures, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return failures ? 1 : 0;
}
