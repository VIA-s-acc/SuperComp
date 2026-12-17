#ifndef SOLVER_H
#define SOLVER_H

#include <cmath>
#include <cstddef>
#include <mpi.h>
#include <vector>
#include "gpu.h"
#include "problem.h"

struct Grid {
    int M, N, i0, ni, j0, nj, s;
    double h1, h2;
    size_t n, stride;
    std::vector<double> mem;
    std::vector<unsigned char> zone;
    double *D, *w, *r, *p, *Ap;

    Grid(int M_, int N_, int i0_, int ni_, int j0_, int nj_)
        : M(M_), N(N_), i0(i0_), ni(ni_), j0(j0_), nj(nj_), s(nj_ + 2), h1((B1 - A1) / M_), h2((B2 - A2) / N_),
          n(size_t(ni_ + 2) * (nj_ + 2)), stride((n + 8191) / 8192 * 8192 + 1664), mem(5 * stride, 0), zone(n, 0),
          D(&mem[0]), w(&mem[stride]), r(&mem[2 * stride]), p(&mem[3 * stride]), Ap(&mem[4 * stride]) {}
};

enum { ZONE_INSIDE = 0, ZONE_CUT = 1, ZONE_FICTITIOUS = 2, ZONES = 3 };

typedef void (*Coeffs)(double x, double y, double h1, double h2, double &Q, double &F);

inline void setup(Grid &g, Coeffs coeffs)
{
    const double ih1 = 1 / (g.h1 * g.h1), ih2 = 1 / (g.h2 * g.h2);
    for (int li = 0; li <= g.ni + 1; li++)
        for (int lj = 0; lj <= g.nj + 1; lj++) {
            int i = g.i0 - 1 + li, j = g.j0 - 1 + lj, k = li * g.s + lj;
            double x = A1 + i * g.h1, y = A2 + j * g.h2;
            if (i == 0 || i == g.M || j == 0 || j == g.N) {
                g.w[k] = v0(x, y);
                continue;
            }
            if (li == 0 || li == g.ni + 1 || lj == 0 || lj == g.nj + 1)
                continue;
            double Q, F;
            coeffs(x, y, g.h1, g.h2, Q, F);
            g.D[k] = 2 * ih1 + 2 * ih2 + Q;
            g.r[k] = F + Q * v0(x, y);
            g.zone[k] = Q == 0 || F > 1 - 1e-9 ? ZONE_INSIDE : F < 1e-9 ? ZONE_FICTITIOUS : ZONE_CUT;
        }
}

struct Halo {
    MPI_Comm cart;
    int left, right, down, up, ni, nj, has[4], any;
    double mpi_time;
    std::vector<double> send, recv;

    Halo(MPI_Comm cart_, int ni_, int nj_)
        : cart(cart_), ni(ni_), nj(nj_), mpi_time(0), send(2 * (ni_ + nj_)), recv(2 * (ni_ + nj_))
    {
        MPI_Cart_shift(cart, 0, 1, &left, &right);
        MPI_Cart_shift(cart, 1, 1, &down, &up);
        has[0] = left != MPI_PROC_NULL;
        has[1] = right != MPI_PROC_NULL;
        has[2] = down != MPI_PROC_NULL;
        has[3] = up != MPI_PROC_NULL;
        any = has[0] || has[1] || has[2] || has[3];
    }

    void exchange(Gpu *gpu)
    {
        if (!any)
            return;
        gpu_get_edges(gpu, &send[0]);
        double *row1 = &send[0], *rown = &send[nj], *col1 = &send[2 * nj], *coln = &send[2 * nj + ni];
        double *row0 = &recv[0], *rown1 = &recv[nj], *col0 = &recv[2 * nj], *coln1 = &recv[2 * nj + ni];
        double t0 = MPI_Wtime();
        MPI_Sendrecv(row1, nj, MPI_DOUBLE, left, 0, rown1, nj, MPI_DOUBLE, right, 0, cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(rown, nj, MPI_DOUBLE, right, 1, row0, nj, MPI_DOUBLE, left, 1, cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(col1, ni, MPI_DOUBLE, down, 2, coln1, ni, MPI_DOUBLE, up, 2, cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(coln, ni, MPI_DOUBLE, up, 3, col0, ni, MPI_DOUBLE, down, 3, cart, MPI_STATUS_IGNORE);
        mpi_time += MPI_Wtime() - t0;
        gpu_set_halo(gpu, &recv[0], has);
    }
};

inline std::vector<double> gather_field(const Grid &g, const double *field, bool boundary_v0, MPI_Comm cart)
{
    int rank, size;
    MPI_Comm_rank(cart, &rank);
    MPI_Comm_size(cart, &size);

    std::vector<double> block(size_t(g.ni) * g.nj);
    for (int li = 1; li <= g.ni; li++)
        for (int lj = 1; lj <= g.nj; lj++)
            block[size_t(li - 1) * g.nj + lj - 1] = field[li * g.s + lj];

    int shape[4] = {g.i0, g.ni, g.j0, g.nj};
    std::vector<int> shapes(rank == 0 ? 4 * size : 1);
    MPI_Gather(shape, 4, MPI_INT, &shapes[0], 4, MPI_INT, 0, cart);

    std::vector<int> counts(size), displs(size);
    std::vector<double> blocks(1);
    if (rank == 0) {
        int total = 0;
        for (int q = 0; q < size; q++) {
            counts[q] = shapes[4 * q + 1] * shapes[4 * q + 3];
            displs[q] = total;
            total += counts[q];
        }
        blocks.resize(total);
    }
    MPI_Gatherv(&block[0], int(block.size()), MPI_DOUBLE, &blocks[0], &counts[0], &displs[0], MPI_DOUBLE, 0, cart);

    std::vector<double> w;
    if (rank != 0)
        return w;
    w.assign(size_t(g.M + 1) * (g.N + 1), 0);
    if (boundary_v0)
        for (int i = 0; i <= g.M; i++)
            for (int j = 0; j <= g.N; j++)
                w[size_t(i) * (g.N + 1) + j] = v0(A1 + i * g.h1, A2 + j * g.h2);
    for (int q = 0; q < size; q++) {
        const int *sh = &shapes[4 * q];
        for (int a = 0; a < sh[1]; a++)
            for (int b = 0; b < sh[3]; b++)
                w[size_t(sh[0] + a) * (g.N + 1) + sh[2] + b] = blocks[displs[q] + a * sh[3] + b];
    }
    return w;
}

inline std::vector<double> gather(const Grid &g, MPI_Comm cart)
{
    return gather_field(g, g.w, true, cart);
}

enum CommTimer { CT_HALO, CT_ALLREDUCE, CT_FREE, CT_COUNT };

inline int cg(Grid &g, Halo &halo, double delta, int max_iter, double gt[GT_COUNT], double ct[CT_COUNT])
{
    const double ih1 = 1 / (g.h1 * g.h1), ih2 = 1 / (g.h2 * g.h2), weight = g.h1 * g.h2;
    for (int i = 0; i < CT_COUNT; i++)
        ct[i] = 0;
    Gpu *gpu = gpu_create(g.ni, g.nj, g.s, g.n, g.D, g.w, g.r);

    double zr = gpu_start(gpu, ih1, ih2), t0 = MPI_Wtime();
    MPI_Allreduce(MPI_IN_PLACE, &zr, 1, MPI_DOUBLE, MPI_SUM, halo.cart);
    ct[CT_ALLREDUCE] += MPI_Wtime() - t0;

    int it, iters = max_iter;
    for (it = 1; it <= max_iter; it++) {
        halo.exchange(gpu);
        double sums[2];
        gpu_ap(gpu, ih1, ih2, sums);
        t0 = MPI_Wtime();
        MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, halo.cart);
        ct[CT_ALLREDUCE] += MPI_Wtime() - t0;
        double alpha = zr / sums[0], pp = sums[1];

        double next[2];
        gpu_update(gpu, alpha, next);
        t0 = MPI_Wtime();
        MPI_Allreduce(MPI_IN_PLACE, next, 2, MPI_DOUBLE, MPI_SUM, halo.cart);
        ct[CT_ALLREDUCE] += MPI_Wtime() - t0;

        if (std::fabs(alpha) * std::sqrt(weight * pp) < delta) {
            iters = it;
            break;
        }
        if (it == max_iter)
            break;
        double beta = next[0] / zr;
        zr = next[0];
        gpu_direction(gpu, beta);
    }
    ct[CT_HALO] = halo.mpi_time;
    gpu_get_w(gpu, g.w);
    gpu_times(gpu, gt);
    gpu_destroy(gpu, &ct[CT_FREE]);
    return iters;
}

#endif
