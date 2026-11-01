#ifndef SOLVER_H
#define SOLVER_H

#include <cmath>
#include <cstddef>
#include <mpi.h>
#include <vector>
#include "problem.h"

// Блок процесса: внутренние узлы i0..i0+ni-1, j0..j0+nj-1 и слой фиктивных узлов (гало) шириной 1.
// Локальный узел (li, lj), li = 0..ni+1, lj = 0..nj+1, соответствует глобальному (i0-1+li, j0-1+lj).
struct Grid {
    int M, N, i0, ni, j0, nj, s;
    double h1, h2;
    size_t n, stride;
    std::vector<double> mem;
    double *D, *w, *r, *p, *Ap;

    // Все массивы в одном блоке со сдвигом, как в OpenMP-версии.
    Grid(int M_, int N_, int i0_, int ni_, int j0_, int nj_)
        : M(M_), N(N_), i0(i0_), ni(ni_), j0(j0_), nj(nj_), s(nj_ + 2), h1((B1 - A1) / M_), h2((B2 - A2) / N_),
          n(size_t(ni_ + 2) * (nj_ + 2)), stride((n + 8191) / 8192 * 8192 + 1664), mem(5 * stride, 0),
          D(&mem[0]), w(&mem[stride]), r(&mem[2 * stride]), p(&mem[3 * stride]), Ap(&mem[4 * stride]) {}
};

typedef void (*Coeffs)(double x, double y, double h1, double h2, double &Q, double &F);

// Узлы на границе квадрата: w = v0 (13). Гало внутри квадрата: нули, их заполняет обмен.
// Свои внутренние узлы: D = 2/h1^2 + 2/h2^2 + Q, в r — правая часть B = F + Q*v0.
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
        }
}

// Соседи по декартовой решётке процессов: по i (left/right) и по j (down/up).
// Строка блока (li фиксирован) лежит в памяти подряд, столбец (lj фиксирован) — с шагом s,
// для него тип column: ni чисел через s.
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

    // Строка li = 1 уходит левому соседу, от правого приходит в li = ni+1; и наоборот.
    // Столбцы lj = 1 и lj = nj так же — соседям снизу и сверху.
    // Угловые узлы гало не нужны: пятиточечный шаблон их не читает.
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

// Собирает решение со всех процессов на процесс 0: (M+1)(N+1) значений, узел (i,j) под индексом
// i*(N+1)+j, на границе квадрата — v0. На остальных процессах возвращает пустой вектор.
inline std::vector<double> gather(const Grid &g, MPI_Comm cart)
{
    int rank, size;
    MPI_Comm_rank(cart, &rank);
    MPI_Comm_size(cart, &size);

    std::vector<double> block(size_t(g.ni) * g.nj);
    for (int li = 1; li <= g.ni; li++)
        for (int lj = 1; lj <= g.nj; lj++)
            block[size_t(li - 1) * g.nj + lj - 1] = g.w[li * g.s + lj];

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
    w.resize(size_t(g.M + 1) * (g.N + 1));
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

struct IterLog {
    int k;
    double dw, res;
};

// Метод сопряжённых градиентов (раздел 5) на блоке процесса. Скалярные произведения — сумма
// по своим узлам и MPI_Allreduce. Возвращает число итераций.
//
// Суммы копятся в отдельных локальных переменных, и только после цикла кладутся в буфер
// для MPI_Allreduce. Если копить прямо в буфере, адрес которого уходит в MPI, компилятор
// считает, что запись в Ap[k] или r[k] может его изменить, и на каждом узле читает и
// пишет суммы в память. Это замедляло итерацию в 1.8 раза (попытка 3).
inline int cg(Grid &g, const Halo &halo, double delta, std::vector<IterLog> *log = 0)
{
    const int ni = g.ni, nj = g.nj, s = g.s;
    const double ih1 = 1 / (g.h1 * g.h1), ih2 = 1 / (g.h2 * g.h2), weight = g.h1 * g.h2;
    double *D = g.D, *w = g.w, *r = g.r, *p = g.p, *Ap = g.Ap;

    // Старт CG: w0 = 0 внутри, r0 = B - A*w0, z0 = r0 / D, p1 = z0.
    double zr0 = 0;
    for (int li = 1; li <= ni; li++)
        for (int lj = 1; lj <= nj; lj++) {
            int k = li * s + lj;
            double aw = D[k] * w[k] - ih1 * (w[k - s] + w[k + s]) - ih2 * (w[k - 1] + w[k + 1]);
            r[k] -= aw;
            p[k] = r[k] / D[k];
            zr0 += p[k] * r[k];
        }
    double zr = zr0;
    MPI_Allreduce(MPI_IN_PLACE, &zr, 1, MPI_DOUBLE, MPI_SUM, halo.cart);

    const int max_iter = (g.M - 1) * (g.N - 1);
    for (int it = 1; it <= max_iter; it++) {
        // Перед A*p нужны значения p у соседних процессов.
        halo.exchange(p);
        double pAp = 0, pp = 0;
        for (int li = 1; li <= ni; li++)
            for (int lj = 1; lj <= nj; lj++) {
                int k = li * s + lj;
                Ap[k] = D[k] * p[k] - ih1 * (p[k - s] + p[k + s]) - ih2 * (p[k - 1] + p[k + 1]);
                pAp += Ap[k] * p[k];
                pp += p[k] * p[k];
            }
        double sums[2] = {pAp, pp};
        MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, halo.cart);
        double alpha = zr / sums[0];
        pp = sums[1];

        // w += alpha*p (15), r -= alpha*Ap, новое (z, r) и (r, r).
        double zr_new = 0, rr = 0;
        for (int li = 1; li <= ni; li++)
            for (int lj = 1; lj <= nj; lj++) {
                int k = li * s + lj;
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
                zr_new += r[k] * r[k] / D[k];
                rr += r[k] * r[k];
            }
        double next[2] = {zr_new, rr};
        MPI_Allreduce(MPI_IN_PLACE, next, 2, MPI_DOUBLE, MPI_SUM, halo.cart);

        // Остановка (16): ||w(k+1) - w(k)|| = |alpha| * ||p||.
        double dw = std::fabs(alpha) * std::sqrt(weight * pp);
        if (log) {
            IterLog e = {it, dw, std::sqrt(weight * next[1])};
            log->push_back(e);
        }
        if (dw < delta)
            return it;

        double beta = next[0] / zr;
        zr = next[0];
        for (int li = 1; li <= ni; li++)
            for (int lj = 1; lj <= nj; lj++) {
                int k = li * s + lj;
                p[k] = r[k] / D[k] + beta * p[k];
            }
    }
    return max_iter;
}

#endif
