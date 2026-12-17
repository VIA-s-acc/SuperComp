#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include "gpu.h"

struct Gpu {
    int ni, nj, s;
    size_t n;
    std::vector<double> D, w, r, p, Ap;
    double t[GT_COUNT];
};

static double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int gpu_select(int, char *name, size_t len)
{
    std::snprintf(name, len, "cpu-stub");
    return 1;
}

Gpu *gpu_create(int ni, int nj, int s, size_t n, const double *D, const double *w, const double *r)
{
    Gpu *g = new Gpu;
    for (int i = 0; i < GT_COUNT; i++)
        g->t[i] = 0;
    g->ni = ni;
    g->nj = nj;
    g->s = s;
    g->n = n;
    g->D.assign(D, D + n);
    g->w.assign(w, w + n);
    g->r.assign(r, r + n);
    g->p.assign(n, 0);
    g->Ap.assign(n, 0);
    return g;
}

void gpu_destroy(Gpu *g, double *seconds)
{
    *seconds = 0;
    delete g;
}

void gpu_times(const Gpu *g, double t[GT_COUNT])
{
    for (int i = 0; i < GT_COUNT; i++)
        t[i] = g->t[i];
}

double gpu_start(Gpu *g, double ih1, double ih2)
{
    double t0 = now();
    const int s = g->s;
    double zr = 0;
    for (int li = 1; li <= g->ni; li++)
        for (int lj = 1; lj <= g->nj; lj++) {
            int k = li * s + lj;
            double aw = g->D[k] * g->w[k] - ih1 * (g->w[k - s] + g->w[k + s]) - ih2 * (g->w[k - 1] + g->w[k + 1]);
            double rk = g->r[k] - aw, z = rk / g->D[k];
            g->r[k] = rk;
            g->p[k] = z;
            zr += z * rk;
        }
    g->t[GT_START] += now() - t0;
    return zr;
}

void gpu_ap(Gpu *g, double ih1, double ih2, double sums[2])
{
    double t0 = now();
    const int s = g->s;
    double pap = 0, pp = 0;
    for (int li = 1; li <= g->ni; li++)
        for (int lj = 1; lj <= g->nj; lj++) {
            int k = li * s + lj;
            double pk = g->p[k], a = g->D[k] * pk - ih1 * (g->p[k - s] + g->p[k + s]) - ih2 * (g->p[k - 1] + g->p[k + 1]);
            g->Ap[k] = a;
            pap += a * pk;
            pp += pk * pk;
        }
    sums[0] = pap;
    sums[1] = pp;
    g->t[GT_AP] += now() - t0;
}

void gpu_update(Gpu *g, double alpha, double sums[2])
{
    double t0 = now();
    const int s = g->s;
    double zr = 0, rr = 0;
    for (int li = 1; li <= g->ni; li++)
        for (int lj = 1; lj <= g->nj; lj++) {
            int k = li * s + lj;
            g->w[k] += alpha * g->p[k];
            double rk = g->r[k] - alpha * g->Ap[k];
            g->r[k] = rk;
            zr += rk * rk / g->D[k];
            rr += rk * rk;
        }
    sums[0] = zr;
    sums[1] = rr;
    g->t[GT_UPDATE] += now() - t0;
}

void gpu_direction(Gpu *g, double beta)
{
    double t0 = now();
    const int s = g->s;
    for (int li = 1; li <= g->ni; li++)
        for (int lj = 1; lj <= g->nj; lj++) {
            int k = li * s + lj;
            g->p[k] = g->r[k] / g->D[k] + beta * g->p[k];
        }
    g->t[GT_DIR] += now() - t0;
}

void gpu_get_edges(Gpu *g, double *e)
{
    const int ni = g->ni, nj = g->nj, s = g->s;
    for (int t = 0; t < nj; t++) {
        e[t] = g->p[s + 1 + t];
        e[nj + t] = g->p[ni * s + 1 + t];
    }
    for (int t = 0; t < ni; t++) {
        e[2 * nj + t] = g->p[(t + 1) * s + 1];
        e[2 * nj + ni + t] = g->p[(t + 1) * s + nj];
    }
}

void gpu_set_halo(Gpu *g, const double *h, const int has[4])
{
    const int ni = g->ni, nj = g->nj, s = g->s;
    for (int t = 0; t < nj; t++) {
        if (has[0])
            g->p[1 + t] = h[t];
        if (has[1])
            g->p[(ni + 1) * s + 1 + t] = h[nj + t];
    }
    for (int t = 0; t < ni; t++) {
        if (has[2])
            g->p[(t + 1) * s] = h[2 * nj + t];
        if (has[3])
            g->p[(t + 1) * s + nj + 1] = h[2 * nj + ni + t];
    }
}

void gpu_get_w(Gpu *g, double *w)
{
    std::memcpy(w, &g->w[0], g->n * sizeof(double));
}
