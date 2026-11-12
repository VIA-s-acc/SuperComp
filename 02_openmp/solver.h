#ifndef SOLVER_H
#define SOLVER_H

#include <cmath>
#include <cstddef>
#include <vector>
#include "problem.h"

struct Grid {
    int M, N, s;
    double h1, h2;
    size_t n, stride;
    std::vector<double> mem;
    std::vector<unsigned char> zone;
    double *D, *w, *r, *p, *Ap;

    Grid(int M_, int N_)
        : M(M_), N(N_), s(N_ + 1), h1((B1 - A1) / M_), h2((B2 - A2) / N_),
          n(size_t(M_ + 1) * (N_ + 1)), stride((n + 8191) / 8192 * 8192 + 1664), mem(5 * stride, 0), zone(n, 0),
          D(&mem[0]), w(&mem[stride]), r(&mem[2 * stride]), p(&mem[3 * stride]), Ap(&mem[4 * stride]) {}

    double at(int i, int j) const { return w[i * s + j]; }
};

enum { ZONE_INSIDE = 0, ZONE_CUT = 1, ZONE_FICTITIOUS = 2, ZONES = 3 };

typedef void (*Coeffs)(double x, double y, double h1, double h2, double &Q, double &F);

inline void setup(Grid &g, Coeffs coeffs)
{
    const double ih1 = 1 / (g.h1 * g.h1), ih2 = 1 / (g.h2 * g.h2);
    const int M = g.M, N = g.N, s = g.s;
    #pragma omp parallel for
    for (int i = 0; i <= M; i++)
        for (int j = 0; j <= N; j++) {
            double x = A1 + i * g.h1, y = A2 + j * g.h2;
            int k = i * s + j;
            if (i == 0 || i == M || j == 0 || j == N) {
                g.w[k] = v0(x, y);
                continue;
            }
            double Q, F;
            coeffs(x, y, g.h1, g.h2, Q, F);
            g.D[k] = 2 * ih1 + 2 * ih2 + Q;
            g.r[k] = F + Q * v0(x, y);
            g.zone[k] = Q == 0 || F > 1 - 1e-9 ? ZONE_INSIDE : F < 1e-9 ? ZONE_FICTITIOUS : ZONE_CUT;
        }
}

struct IterLog {
    int k;
    double dw, res, err_c, err_e;
    double dw_zone[ZONES], err_zone[ZONES];
};

typedef void (*IterHook)(const Grid &g, int it, double alpha, bool last, void *ctx);

inline int cg(Grid &g, double delta, std::vector<IterLog> *log = 0, const double *ref = 0,
              IterHook hook = 0, void *ctx = 0)
{
    const int M = g.M, N = g.N, s = g.s;
    const double ih1 = 1 / (g.h1 * g.h1), ih2 = 1 / (g.h2 * g.h2), weight = g.h1 * g.h2;
    double *D = g.D, *w = g.w, *r = g.r, *p = g.p, *Ap = g.Ap;

    double zr = 0;
    #pragma omp parallel for reduction(+:zr)
    for (int i = 1; i < M; i++)
        for (int j = 1; j < N; j++) {
            int k = i * s + j;
            double aw = D[k] * w[k] - ih1 * (w[k - s] + w[k + s]) - ih2 * (w[k - 1] + w[k + 1]);
            r[k] -= aw;
            p[k] = r[k] / D[k];
            zr += p[k] * r[k];
        }

    const int max_iter = (M - 1) * (N - 1);
    int it;
    for (it = 1; it <= max_iter; it++) {
        double pAp = 0, pp = 0;
        #pragma omp parallel for reduction(+:pAp, pp)
        for (int i = 1; i < M; i++)
            for (int j = 1; j < N; j++) {
                int k = i * s + j;
                Ap[k] = D[k] * p[k] - ih1 * (p[k - s] + p[k + s]) - ih2 * (p[k - 1] + p[k + 1]);
                pAp += Ap[k] * p[k];
                pp += p[k] * p[k];
            }
        double alpha = zr / pAp;

        double zr_new = 0, rr = 0;
        #pragma omp parallel for reduction(+:zr_new, rr)
        for (int i = 1; i < M; i++)
            for (int j = 1; j < N; j++) {
                int k = i * s + j;
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
                zr_new += r[k] * r[k] / D[k];
                rr += r[k] * r[k];
            }

        double dw = std::fabs(alpha) * std::sqrt(weight * pp);
        if (log) {
            IterLog e = {it, dw, std::sqrt(weight * rr), 0, 0, {0, 0, 0}, {0, 0, 0}};
            const unsigned char *zone = &g.zone[0];
            double d2[ZONES] = {0, 0, 0}, emax[ZONES] = {0, 0, 0}, e2 = 0;
            for (int i = 1; i < M; i++)
                for (int j = 1; j < N; j++) {
                    int k = i * s + j;
                    d2[zone[k]] += alpha * alpha * p[k] * p[k];
                    if (ref) {
                        double d = std::fabs(w[k] - ref[k]);
                        emax[zone[k]] = std::max(emax[zone[k]], d);
                        e2 += d * d;
                    }
                }
            for (int z = 0; z < ZONES; z++) {
                e.dw_zone[z] = std::sqrt(weight * d2[z]);
                e.err_zone[z] = emax[z];
                e.err_c = std::max(e.err_c, emax[z]);
            }
            e.err_e = std::sqrt(weight * e2);
            log->push_back(e);
        }
        if (hook)
            hook(g, it, alpha, dw < delta || it == max_iter, ctx);
        if (dw < delta)
            return it;

        double beta = zr_new / zr;
        zr = zr_new;
        #pragma omp parallel for
        for (int i = 1; i < M; i++)
            for (int j = 1; j < N; j++) {
                int k = i * s + j;
                p[k] = r[k] / D[k] + beta * p[k];
            }
    }
    return max_iter;
}

#endif
