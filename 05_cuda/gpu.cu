#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include "gpu.h"
#include "problem.h"

#define CHECK(call)                                                                                     \
    do {                                                                                                \
        cudaError_t e = (call);                                                                         \
        if (e != cudaSuccess) {                                                                         \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
            std::exit(4);                                                                               \
        }                                                                                               \
    } while (0)

#if CUDART_VERSION >= 9000
#define SHFL_DOWN(v, o) __shfl_down_sync(0xffffffffu, (v), (o))
#else
#define SHFL_DOWN(v, o) __shfl_down((v), (o))
#endif

const int BX = 32, BY = 8, WARP = 32, MID = 512;

struct Gpu {
    int M, N, i0, ni, j0, nj, s, warps, mid;
    size_t n;
    double h1, h2, ih1, ih2;
    dim3 grid, block, grid_all;
    double *D, *w, *r, *p, *Ap, *part, *part2, *out, *edges, *halo;
    cudaEvent_t a, b;
    double t[GT_COUNT];
};

static double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

__device__ double warp_sum(double v)
{
    for (int o = WARP / 2; o > 0; o /= 2)
        v += SHFL_DOWN(v, o);
    return v;
}

__device__ void warp_store(double a, double b, double *part)
{
    a = warp_sum(a);
    b = warp_sum(b);
    if (threadIdx.x == 0) {
        int warp = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.y + threadIdx.y;
        part[2 * warp] = a;
        part[2 * warp + 1] = b;
    }
}

__global__ void k_setup(int M, int N, int i0, int ni, int j0, int nj, int s, double h1, double h2, double *D,
                        double *w, double *r)
{
    int lj = blockIdx.x * blockDim.x + threadIdx.x, li = blockIdx.y * blockDim.y + threadIdx.y;
    if (li <= ni + 1 && lj <= nj + 1) {
        int k = li * s + lj;
        node_coeffs(M, N, i0, j0, ni, nj, h1, h2, li, lj, D[k], w[k], r[k]);
    }
}

__global__ void k_start(int ni, int nj, int s, double ih1, double ih2, const double *D, const double *w, double *r,
                        double *p, double *part)
{
    int lj = blockIdx.x * blockDim.x + threadIdx.x + 1, li = blockIdx.y * blockDim.y + threadIdx.y + 1;
    double zr = 0;
    if (li <= ni && lj <= nj) {
        int k = li * s + lj;
        double aw = D[k] * w[k] - ih1 * (w[k - s] + w[k + s]) - ih2 * (w[k - 1] + w[k + 1]);
        double rk = r[k] - aw, z = rk / D[k];
        r[k] = rk;
        p[k] = z;
        zr = z * rk;
    }
    warp_store(zr, 0, part);
}

__global__ void k_ap(int ni, int nj, int s, double ih1, double ih2, const double *D, const double *p, double *Ap,
                     double *part)
{
    int lj = blockIdx.x * blockDim.x + threadIdx.x + 1, li = blockIdx.y * blockDim.y + threadIdx.y + 1;
    double pap = 0, pp = 0;
    if (li <= ni && lj <= nj) {
        int k = li * s + lj;
        double pk = p[k], a = D[k] * pk - ih1 * (p[k - s] + p[k + s]) - ih2 * (p[k - 1] + p[k + 1]);
        Ap[k] = a;
        pap = a * pk;
        pp = pk * pk;
    }
    warp_store(pap, pp, part);
}

__global__ void k_update(int ni, int nj, int s, double alpha, const double *D, const double *p, const double *Ap,
                         double *w, double *r, double *part)
{
    int lj = blockIdx.x * blockDim.x + threadIdx.x + 1, li = blockIdx.y * blockDim.y + threadIdx.y + 1;
    double zr = 0, rr = 0;
    if (li <= ni && lj <= nj) {
        int k = li * s + lj;
        w[k] += alpha * p[k];
        double rk = r[k] - alpha * Ap[k];
        r[k] = rk;
        zr = rk * rk / D[k];
        rr = rk * rk;
    }
    warp_store(zr, rr, part);
}

__global__ void k_direction(int ni, int nj, int s, double beta, const double *D, const double *r, double *p)
{
    int lj = blockIdx.x * blockDim.x + threadIdx.x + 1, li = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (li <= ni && lj <= nj) {
        int k = li * s + lj;
        p[k] = r[k] / D[k] + beta * p[k];
    }
}

__global__ void k_partial(const double *part, int count, double *out)
{
    double a = 0, b = 0;
    for (int i = blockIdx.x * WARP + threadIdx.x; i < count; i += gridDim.x * WARP) {
        a += part[2 * i];
        b += part[2 * i + 1];
    }
    a = warp_sum(a);
    b = warp_sum(b);
    if (threadIdx.x == 0) {
        out[2 * blockIdx.x] = a;
        out[2 * blockIdx.x + 1] = b;
    }
}

__global__ void k_edges(int ni, int nj, int s, const double *p, double *e)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < nj) {
        e[t] = p[s + 1 + t];
        e[nj + t] = p[ni * s + 1 + t];
    }
    if (t < ni) {
        e[2 * nj + t] = p[(t + 1) * s + 1];
        e[2 * nj + ni + t] = p[(t + 1) * s + nj];
    }
}

__global__ void k_halo(int ni, int nj, int s, const double *h, int left, int right, int down, int up, double *p)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < nj) {
        if (left)
            p[1 + t] = h[t];
        if (right)
            p[(ni + 1) * s + 1 + t] = h[nj + t];
    }
    if (t < ni) {
        if (down)
            p[(t + 1) * s] = h[2 * nj + t];
        if (up)
            p[(t + 1) * s + nj + 1] = h[2 * nj + ni + t];
    }
}

static void begin(Gpu *g)
{
    CHECK(cudaEventRecord(g->a));
}

static void end(Gpu *g, int timer)
{
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(g->b));
    CHECK(cudaEventSynchronize(g->b));
    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, g->a, g->b));
    g->t[timer] += ms * 1e-3;
}

static void total(Gpu *g, double sums[2])
{
    begin(g);
    k_partial<<<g->mid, WARP>>>(g->part, g->warps, g->part2);
    k_partial<<<1, WARP>>>(g->part2, g->mid, g->out);
    end(g, GT_REDUCE);
    double t0 = now();
    CHECK(cudaMemcpy(sums, g->out, 2 * sizeof(double), cudaMemcpyDeviceToHost));
    g->t[GT_D2H] += now() - t0;
}

int gpu_select(int rank, char *name, size_t len)
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        return 0;
    int dev = rank % count;
    CHECK(cudaSetDevice(dev));
    CHECK(cudaFree(0));
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, dev));
    std::snprintf(name, len, "%s", prop.name);
    for (char *c = name; *c; c++)
        if (*c == ' ')
            *c = '_';
    return count;
}

Gpu *gpu_create(int M, int N, int i0, int ni, int j0, int nj)
{
    Gpu *g = new Gpu;
    for (int i = 0; i < GT_COUNT; i++)
        g->t[i] = 0;
    g->M = M;
    g->N = N;
    g->i0 = i0;
    g->ni = ni;
    g->j0 = j0;
    g->nj = nj;
    g->s = nj + 2;
    g->n = size_t(ni + 2) * (nj + 2);
    g->h1 = (B1 - A1) / M;
    g->h2 = (B2 - A2) / N;
    g->ih1 = 1 / (g->h1 * g->h1);
    g->ih2 = 1 / (g->h2 * g->h2);
    g->block = dim3(BX, BY);
    g->grid = dim3((nj + BX - 1) / BX, (ni + BY - 1) / BY);
    g->grid_all = dim3((nj + 2 + BX - 1) / BX, (ni + 2 + BY - 1) / BY);
    g->warps = g->grid.x * g->grid.y * BY;
    g->mid = (g->warps + WARP - 1) / WARP < MID ? (g->warps + WARP - 1) / WARP : MID;
    size_t bytes = g->n * sizeof(double), edge = size_t(2 * (ni + nj)) * sizeof(double);
    double t0 = now();
    CHECK(cudaEventCreate(&g->a));
    CHECK(cudaEventCreate(&g->b));
    CHECK(cudaMalloc(&g->D, bytes));
    CHECK(cudaMalloc(&g->w, bytes));
    CHECK(cudaMalloc(&g->r, bytes));
    CHECK(cudaMalloc(&g->p, bytes));
    CHECK(cudaMalloc(&g->Ap, bytes));
    CHECK(cudaMalloc(&g->part, 2 * size_t(g->warps) * sizeof(double)));
    CHECK(cudaMalloc(&g->part2, 2 * size_t(g->mid) * sizeof(double)));
    CHECK(cudaMalloc(&g->out, 2 * sizeof(double)));
    CHECK(cudaMalloc(&g->edges, edge));
    CHECK(cudaMalloc(&g->halo, edge));
    CHECK(cudaMemset(g->p, 0, bytes));
    CHECK(cudaMemset(g->Ap, 0, bytes));
    CHECK(cudaDeviceSynchronize());
    g->t[GT_ALLOC] += now() - t0;
    begin(g);
    k_setup<<<g->grid_all, g->block>>>(M, N, i0, ni, j0, nj, g->s, g->h1, g->h2, g->D, g->w, g->r);
    end(g, GT_SETUP);
    return g;
}

void gpu_destroy(Gpu *g, double t[GT_COUNT])
{
    double t0 = now();
    cudaFree(g->D);
    cudaFree(g->w);
    cudaFree(g->r);
    cudaFree(g->p);
    cudaFree(g->Ap);
    cudaFree(g->part);
    cudaFree(g->part2);
    cudaFree(g->out);
    cudaFree(g->edges);
    cudaFree(g->halo);
    cudaEventDestroy(g->a);
    cudaEventDestroy(g->b);
    g->t[GT_FREE] += now() - t0;
    for (int i = 0; i < GT_COUNT; i++)
        t[i] = g->t[i];
    delete g;
}

double gpu_start(Gpu *g)
{
    begin(g);
    k_start<<<g->grid, g->block>>>(g->ni, g->nj, g->s, g->ih1, g->ih2, g->D, g->w, g->r, g->p, g->part);
    end(g, GT_START);
    double sums[2];
    total(g, sums);
    return sums[0];
}

void gpu_ap(Gpu *g, double sums[2])
{
    begin(g);
    k_ap<<<g->grid, g->block>>>(g->ni, g->nj, g->s, g->ih1, g->ih2, g->D, g->p, g->Ap, g->part);
    end(g, GT_AP);
    total(g, sums);
}

void gpu_update(Gpu *g, double alpha, double sums[2])
{
    begin(g);
    k_update<<<g->grid, g->block>>>(g->ni, g->nj, g->s, alpha, g->D, g->p, g->Ap, g->w, g->r, g->part);
    end(g, GT_UPDATE);
    total(g, sums);
}

void gpu_direction(Gpu *g, double beta)
{
    begin(g);
    k_direction<<<g->grid, g->block>>>(g->ni, g->nj, g->s, beta, g->D, g->r, g->p);
    end(g, GT_DIR);
}

void gpu_get_edges(Gpu *g, double *edges)
{
    int m = g->ni > g->nj ? g->ni : g->nj;
    begin(g);
    k_edges<<<(m + 255) / 256, 256>>>(g->ni, g->nj, g->s, g->p, g->edges);
    end(g, GT_HALO);
    double t0 = now();
    CHECK(cudaMemcpy(edges, g->edges, size_t(2 * (g->ni + g->nj)) * sizeof(double), cudaMemcpyDeviceToHost));
    g->t[GT_D2H] += now() - t0;
}

void gpu_set_halo(Gpu *g, const double *halo, const int has[4])
{
    int m = g->ni > g->nj ? g->ni : g->nj;
    double t0 = now();
    CHECK(cudaMemcpy(g->halo, halo, size_t(2 * (g->ni + g->nj)) * sizeof(double), cudaMemcpyHostToDevice));
    g->t[GT_H2D] += now() - t0;
    begin(g);
    k_halo<<<(m + 255) / 256, 256>>>(g->ni, g->nj, g->s, g->halo, has[0], has[1], has[2], has[3], g->p);
    end(g, GT_HALO);
}

void gpu_get_w(Gpu *g, double *w)
{
    double t0 = now();
    CHECK(cudaMemcpy(w, g->w, g->n * sizeof(double), cudaMemcpyDeviceToHost));
    g->t[GT_D2H] += now() - t0;
}
