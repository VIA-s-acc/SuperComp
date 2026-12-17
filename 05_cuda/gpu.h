#ifndef GPU_H
#define GPU_H

#include <cstddef>

enum GpuTimer { GT_ALLOC, GT_H2D, GT_START, GT_AP, GT_UPDATE, GT_DIR, GT_REDUCE, GT_HALO, GT_D2H, GT_FREE, GT_COUNT };

struct Gpu;

int gpu_select(int rank, char *name, size_t len);
Gpu *gpu_create(int ni, int nj, int s, size_t n, const double *D, const double *w, const double *r);
void gpu_destroy(Gpu *g, double *seconds);
double gpu_start(Gpu *g, double ih1, double ih2);
void gpu_ap(Gpu *g, double ih1, double ih2, double sums[2]);
void gpu_update(Gpu *g, double alpha, double sums[2]);
void gpu_direction(Gpu *g, double beta);
void gpu_get_edges(Gpu *g, double *edges);
void gpu_set_halo(Gpu *g, const double *halo, const int has[4]);
void gpu_get_w(Gpu *g, double *w);
void gpu_times(const Gpu *g, double t[GT_COUNT]);

#endif
