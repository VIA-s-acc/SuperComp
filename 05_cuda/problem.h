#ifndef PROBLEM_H
#define PROBLEM_H

#include <cmath>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

constexpr double A1 = -1, B1 = 1, A2 = -1, B2 = 1;
constexpr double CX = 1, CY = 1, R = 1;

HD inline double v0(double x, double y) { return sin(x + y); }

HD inline double quadrant_area(double a, double b)
{
    a = fmin(a, R);
    b = fmin(b, R);
    if (a * a + b * b <= R * R)
        return a * b;
    double x0 = sqrt(R * R - b * b);
    double fa = a * sqrt(R * R - a * a) + R * R * asin(a / R);
    double fx0 = x0 * b + R * R * asin(x0 / R);
    return x0 * b + 0.5 * (fa - fx0);
}

HD inline double signed_quadrant_area(double a, double b)
{
    double sign = (a < 0) == (b < 0) ? 1 : -1;
    return sign * quadrant_area(fabs(a), fabs(b));
}

HD inline double disk_area(double x1, double x2, double y1, double y2)
{
    x1 -= CX; x2 -= CX;
    y1 -= CY; y2 -= CY;
    return signed_quadrant_area(x2, y2) - signed_quadrant_area(x1, y2)
         - signed_quadrant_area(x2, y1) + signed_quadrant_area(x1, y1);
}

HD inline double area_D(double x1, double x2, double y1, double y2)
{
    double full = (x2 - x1) * (y2 - y1);
    double nx = fmax(x1 - CX, fmax(0.0, CX - x2));
    double ny = fmax(y1 - CY, fmax(0.0, CY - y2));
    if (nx * nx + ny * ny >= R * R)
        return full;
    double fx = fmax(fabs(x1 - CX), fabs(x2 - CX));
    double fy = fmax(fabs(y1 - CY), fabs(y2 - CY));
    if (fx * fx + fy * fy <= R * R)
        return 0;
    return fmin(full, fmax(0.0, full - disk_area(x1, x2, y1, y2)));
}

HD inline void fictitious_coeffs(double x, double y, double h1, double h2, double &Q, double &F)
{
    double h = fmax(h1, h2), eps = h * h;
    double frac = area_D(x - 0.5 * h1, x + 0.5 * h1, y - 0.5 * h2, y + 0.5 * h2) / (h1 * h2);
    Q = (1 - frac) / (eps * eps);
    F = frac;
}

HD inline void node_coeffs(int M, int N, int i0, int j0, int ni, int nj, double h1, double h2, int li, int lj,
                           double &D, double &w, double &r)
{
    int i = i0 - 1 + li, j = j0 - 1 + lj;
    double x = A1 + i * h1, y = A2 + j * h2;
    D = 0;
    w = 0;
    r = 0;
    if (i == 0 || i == M || j == 0 || j == N) {
        w = v0(x, y);
        return;
    }
    if (li == 0 || li == ni + 1 || lj == 0 || lj == nj + 1)
        return;
    double Q, F;
    fictitious_coeffs(x, y, h1, h2, Q, F);
    D = 2 / (h1 * h1) + 2 / (h2 * h2) + Q;
    r = F + Q * v0(x, y);
}

#endif
