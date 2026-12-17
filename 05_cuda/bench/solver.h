#ifndef SOLVER_H
#define SOLVER_H

#include <cmath>
#include <algorithm>
#include <cstddef>
#include <mpi.h>
#include <vector>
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
    #pragma omp parallel for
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
    MPI_Datatype column;
    int left, right, down, up, ni, nj, s;

    Halo(MPI_Comm cart_, int ni_, int nj_) : cart(cart_), ni(ni_), nj(nj_), s(nj_ + 2)
    {
        MPI_Cart_shift(cart, 0, 1, &left, &right);
        MPI_Cart_shift(cart, 1, 1, &down, &up);
        MPI_Type_vector(ni, 1, s, MPI_DOUBLE, &column);
        MPI_Type_commit(&column);
    }
    ~Halo() { MPI_Type_free(&column); }

    void exchange(double *a) const
    {
        MPI_Sendrecv(a + s + 1, nj, MPI_DOUBLE, left, 0,
                     a + (ni + 1) * s + 1, nj, MPI_DOUBLE, right, 0, cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(a + ni * s + 1, nj, MPI_DOUBLE, right, 1,
                     a + 1, nj, MPI_DOUBLE, left, 1, cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(a + s + 1, 1, column, down, 2,
                     a + s + nj + 1, 1, column, up, 2, cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(a + s + nj, 1, column, up, 3,
                     a + s, 1, column, down, 3, cart, MPI_STATUS_IGNORE);
    }

private:
    Halo(const Halo &);
    Halo &operator=(const Halo &);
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

struct IterLog {
    int k;
    double dw, res, err_c, err_e;
    double dw_zone[ZONES], err_zone[ZONES];
};

typedef void (*IterHook)(const Grid &g, MPI_Comm cart, int it, double alpha, bool last, void *ctx);

enum LoopTimer { LT_START, LT_AP, LT_UPDATE, LT_DIR, LT_HALO, LT_ALLREDUCE, LT_COUNT };

inline int cg(Grid &g, const Halo &halo, double delta, std::vector<IterLog> *log = 0, const double *ref = 0,
              IterHook hook = 0, void *ctx = 0, int limit = 0, double *lt = 0)
{
    double lt_local[LT_COUNT];
    if (!lt)
        lt = lt_local;
    for (int i = 0; i < LT_COUNT; i++)
        lt[i] = 0;
    double t1 = MPI_Wtime();
    const int ni = g.ni, nj = g.nj, s = g.s;
    const double ih1 = 1 / (g.h1 * g.h1), ih2 = 1 / (g.h2 * g.h2), weight = g.h1 * g.h2;
    double *D = g.D, *w = g.w, *r = g.r, *p = g.p, *Ap = g.Ap;

    double zr0 = 0;
    #pragma omp parallel for reduction(+:zr0)
    for (int li = 1; li <= ni; li++)
        for (int lj = 1; lj <= nj; lj++) {
            int k = li * s + lj;
            double aw = D[k] * w[k] - ih1 * (w[k - s] + w[k + s]) - ih2 * (w[k - 1] + w[k + 1]);
            r[k] -= aw;
            p[k] = r[k] / D[k];
            zr0 += p[k] * r[k];
        }
    lt[LT_START] += MPI_Wtime() - t1;
    double zr = zr0;
    t1 = MPI_Wtime();
    MPI_Allreduce(MPI_IN_PLACE, &zr, 1, MPI_DOUBLE, MPI_SUM, halo.cart);
    lt[LT_ALLREDUCE] += MPI_Wtime() - t1;

    const int max_iter = limit > 0 && limit < (g.M - 1) * (g.N - 1) ? limit : (g.M - 1) * (g.N - 1);
    for (int it = 1; it <= max_iter; it++) {
        t1 = MPI_Wtime();
        halo.exchange(p);
        lt[LT_HALO] += MPI_Wtime() - t1;
        t1 = MPI_Wtime();
        double pAp = 0, pp = 0;
        #pragma omp parallel for reduction(+:pAp, pp)
        for (int li = 1; li <= ni; li++)
            for (int lj = 1; lj <= nj; lj++) {
                int k = li * s + lj;
                Ap[k] = D[k] * p[k] - ih1 * (p[k - s] + p[k + s]) - ih2 * (p[k - 1] + p[k + 1]);
                pAp += Ap[k] * p[k];
                pp += p[k] * p[k];
            }
        lt[LT_AP] += MPI_Wtime() - t1;
        double sums[2] = {pAp, pp};
        t1 = MPI_Wtime();
        MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, halo.cart);
        lt[LT_ALLREDUCE] += MPI_Wtime() - t1;
        double alpha = zr / sums[0];
        pp = sums[1];

        t1 = MPI_Wtime();
        double zr_new = 0, rr = 0;
        #pragma omp parallel for reduction(+:zr_new, rr)
        for (int li = 1; li <= ni; li++)
            for (int lj = 1; lj <= nj; lj++) {
                int k = li * s + lj;
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
                zr_new += r[k] * r[k] / D[k];
                rr += r[k] * r[k];
            }
        lt[LT_UPDATE] += MPI_Wtime() - t1;
        double next[2] = {zr_new, rr};
        t1 = MPI_Wtime();
        MPI_Allreduce(MPI_IN_PLACE, next, 2, MPI_DOUBLE, MPI_SUM, halo.cart);
        lt[LT_ALLREDUCE] += MPI_Wtime() - t1;

        double dw = std::fabs(alpha) * std::sqrt(weight * pp);
        if (log) {
            IterLog e = {it, dw, std::sqrt(weight * next[1]), 0, 0, {0, 0, 0}, {0, 0, 0}};
            const unsigned char *zone = &g.zone[0];
            double sq[ZONES + 1] = {0, 0, 0, 0}, emax[ZONES] = {0, 0, 0};
            for (int li = 1; li <= ni; li++)
                for (int lj = 1; lj <= nj; lj++) {
                    int k = li * s + lj;
                    sq[zone[k]] += alpha * alpha * p[k] * p[k];
                    if (ref) {
                        double d = std::fabs(w[k] - ref[k]);
                        emax[zone[k]] = std::max(emax[zone[k]], d);
                        sq[ZONES] += d * d;
                    }
                }
            MPI_Allreduce(MPI_IN_PLACE, sq, ZONES + 1, MPI_DOUBLE, MPI_SUM, halo.cart);
            MPI_Allreduce(MPI_IN_PLACE, emax, ZONES, MPI_DOUBLE, MPI_MAX, halo.cart);
            for (int z = 0; z < ZONES; z++) {
                e.dw_zone[z] = std::sqrt(weight * sq[z]);
                e.err_zone[z] = emax[z];
                e.err_c = std::max(e.err_c, emax[z]);
            }
            e.err_e = std::sqrt(weight * sq[ZONES]);
            log->push_back(e);
        }
        if (hook)
            hook(g, halo.cart, it, alpha, dw < delta || it == max_iter, ctx);
        if (dw < delta || it == max_iter)
            return it;

        t1 = MPI_Wtime();
        double beta = next[0] / zr;
        zr = next[0];
        #pragma omp parallel for
        for (int li = 1; li <= ni; li++)
            for (int lj = 1; lj <= nj; lj++) {
                int k = li * s + lj;
                p[k] = r[k] / D[k] + beta * p[k];
            }
        lt[LT_DIR] += MPI_Wtime() - t1;
    }
    return max_iter;
}

#endif
