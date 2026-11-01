#ifndef DECOMP_H
#define DECOMP_H

#include <algorithm>

// Разбиение px x py внутренних узлов (M-1) x (N-1) на блоки.
struct Decomp {
    int px, py;
    double worst_ratio;
};

// Делит n узлов на parts частей, размеры отличаются не больше чем на 1.
// Часть c начинается с глобального индекса first (внутренние узлы нумеруются с 1).
inline void split(int n, int parts, int c, int &first, int &count)
{
    int base = n / parts, extra = n % parts;
    count = base + (c < extra);
    first = 1 + c * base + std::min(c, extra);
}

// Худшее по всем блокам отношение числа узлов по x и по y (или обратное, если оно больше).
inline double worst_ratio(int nx, int ny, int px, int py)
{
    int nx_max = (nx + px - 1) / px, nx_min = nx / px;
    int ny_max = (ny + py - 1) / py, ny_min = ny / py;
    return std::max(double(nx_max) / ny_min, double(ny_max) / nx_min);
}

// Перебор всех px * py = P; выбирается разбиение с наименьшим худшим отношением.
// Требование задания — отношение в [1/2, 2]; если оно невыполнимо, берётся минимальное нарушение.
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
