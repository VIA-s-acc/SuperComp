#ifndef DECOMP_H
#define DECOMP_H

#include <algorithm>

struct Decomp {
    int px, py;
    double worst_ratio;
};

inline void split(int n, int parts, int c, int &first, int &count)
{
    int base = n / parts, extra = n % parts;
    count = base + (c < extra);
    first = 1 + c * base + std::min(c, extra);
}

inline double worst_ratio(int nx, int ny, int px, int py)
{
    int nx_max = (nx + px - 1) / px, nx_min = nx / px;
    int ny_max = (ny + py - 1) / py, ny_min = ny / py;
    return std::max(double(nx_max) / ny_min, double(ny_max) / nx_min);
}

inline Decomp choose_decomp(int M, int N, int P)
{
    int nx = M - 1, ny = N - 1;
    Decomp best = {0, 0, 0};
    for (int px = 1; px <= P; px++) {
        if (P % px || px > nx || P / px > ny)
            continue;
        double r = worst_ratio(nx, ny, px, P / px);
        if (best.px == 0 || r < best.worst_ratio) {
            best.px = px;
            best.py = P / px;
            best.worst_ratio = r;
        }
    }
    return best;
}

#endif
