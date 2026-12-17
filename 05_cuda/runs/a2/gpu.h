#ifndef GPU_H
#define GPU_H

#include <cstddef>

enum GpuTimer {
    GT_ALLOC, GT_SETUP, GT_START, GT_AP, GT_UPDATE, GT_DIR, GT_REDUCE, GT_HALO, GT_H2D, GT_D2H, GT_FREE, GT_COUNT
};

struct Gpu;

int gpu_select(int rank, char *name, size_t len);
Gpu *gpu_create(int M, int N, int i0, int ni, int j0, int nj);
void gpu_destroy(Gpu *g, double t[GT_COUNT]);
double gpu_start(Gpu *g);
void gpu_ap(Gpu *g, double sums[2]);
void gpu_update(Gpu *g, double alpha, double sums[2]);
void gpu_direction(Gpu *g, double beta);
void gpu_get_edges(Gpu *g, double *edges);
void gpu_set_halo(Gpu *g, const double *halo, const int has[4]);
void gpu_get_w(Gpu *g, double *w);

#endif
