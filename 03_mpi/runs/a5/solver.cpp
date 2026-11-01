#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mpi.h>
#include <stdint.h>
#include <vector>
#include "decomp.h"
#include "solver.h"

const int ATTEMPT = 5;

// Какой компилятор стоит под mpicxx: на Polus это IBM XL, если не подменить через OMPI_CXX.
// Clang-версия XL тоже определяет __GNUC__, поэтому XL проверяется первым.
#if defined(__ibmxl__) || defined(__xlC__)
const char *const COMPILER = "xl";
#elif defined(__clang__)
const char *const COMPILER = "clang";
#elif defined(__GNUC__)
const char *const COMPILER = "gcc";
#else
const char *const COMPILER = "other";
#endif

// Собирает решение со всех процессов на процесс 0 и пишет дамп: int32 M, int32 N,
// затем (M+1)(N+1) double, узел (i,j) под индексом i*(N+1)+j.
static bool gather_dump(const char *path, const Grid &g, MPI_Comm cart, int rank, int size)
{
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

    int ok = 1;
    if (rank == 0) {
        std::vector<double> w(size_t(g.M + 1) * (g.N + 1));
        for (int i = 0; i <= g.M; i++)
            for (int j = 0; j <= g.N; j++)
                w[size_t(i) * (g.N + 1) + j] = v0(A1 + i * g.h1, A2 + j * g.h2);
        for (int q = 0; q < size; q++) {
            const int *sh = &shapes[4 * q];
            for (int a = 0; a < sh[1]; a++)
                for (int b = 0; b < sh[3]; b++)
                    w[size_t(sh[0] + a) * (g.N + 1) + sh[2] + b] = blocks[displs[q] + a * sh[3] + b];
        }
        FILE *out = std::fopen(path, "wb");
        int32_t mn[2] = {g.M, g.N};
        ok = out && std::fwrite(mn, sizeof mn, 1, out) == 1 && std::fwrite(&w[0], sizeof(double), w.size(), out) == w.size();
        if (out)
            ok = std::fclose(out) == 0 && ok;
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, cart);
    return ok;
}

static int run(int argc, char **argv)
{
    int size, world_rank;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    const char *dump = 0, *history = 0;
    std::vector<const char *> pos;
    for (int a = 1; a < argc; a++) {
        if (std::strcmp(argv[a], "--dump") == 0 && a + 1 < argc)
            dump = argv[++a];
        else if (std::strcmp(argv[a], "--history") == 0 && a + 1 < argc)
            history = argv[++a];
        else
            pos.push_back(argv[a]);
    }
    if (pos.size() < 2) {
        if (world_rank == 0)
            std::fprintf(stderr, "usage: %s M N [delta] [--dump file] [--history file]\n", argv[0]);
        return 2;
    }
    const int M = std::atoi(pos[0]), N = std::atoi(pos[1]);
    const double delta = pos.size() > 2 ? std::atof(pos[2]) : 1e-6;

    Decomp d = choose_decomp(M, N, size);
    if (d.px == 0) {
        if (world_rank == 0)
            std::fprintf(stderr, "cannot split %dx%d grid between %d processes\n", M, N, size);
        return 2;
    }
    if (world_rank == 0 && d.worst_ratio > 2)
        std::fprintf(stderr, "WARNING: %dx%d blocks have node ratio %.3f outside [1/2, 2]\n", d.px, d.py, d.worst_ratio);

    int dims[2] = {d.px, d.py}, periods[2] = {0, 0}, coords[2], rank;
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart);
    MPI_Comm_rank(cart, &rank);
    MPI_Cart_coords(cart, rank, 2, coords);

    int i0, ni, j0, nj;
    split(M - 1, d.px, coords[0], i0, ni);
    split(N - 1, d.py, coords[1], j0, nj);

    MPI_Barrier(cart);
    double t0 = MPI_Wtime();
    Grid g(M, N, i0, ni, j0, nj);
    setup(g, fictitious_coeffs);
    std::vector<IterLog> log;
    int iters;
    {
        Halo halo(cart, ni, nj);
        iters = cg(g, halo, delta, history ? &log : 0);
    }
    double local_time = MPI_Wtime() - t0, time;
    MPI_Reduce(&local_time, &time, 1, MPI_DOUBLE, MPI_MAX, 0, cart);

    int ic = M / 2 - i0 + 1, jc = N / 2 - j0 + 1;
    double local_w00 = ic >= 1 && ic <= ni && jc >= 1 && jc <= nj ? g.w[ic * g.s + jc] : 0, w00;
    MPI_Reduce(&local_w00, &w00, 1, MPI_DOUBLE, MPI_SUM, 0, cart);

    if (rank == 0) {
        if (iters == (M - 1) * (N - 1))
            std::fprintf(stderr, "WARNING: iteration limit %d reached\n", iters);
        std::printf("RESULT impl=mpi attempt=%d M=%d N=%d P=%d T=1 iters=%d time=%.6f w00=%.12f decomp=%dx%d cc=%s bin=%s\n",
                    ATTEMPT, M, N, size, iters, time, w00, d.px, d.py, COMPILER, argv[0]);
    }

    int status = 0;
    if (dump && !gather_dump(dump, g, cart, rank, size)) {
        if (rank == 0)
            std::fprintf(stderr, "cannot write %s\n", dump);
        status = 1;
    }
    if (history && rank == 0) {
        FILE *out = std::fopen(history, "w");
        if (out) {
            std::fprintf(out, "k dw res\n");
            for (size_t i = 0; i < log.size(); i++)
                std::fprintf(out, "%d %.6e %.6e\n", log[i].k, log[i].dw, log[i].res);
            std::fclose(out);
        } else {
            std::fprintf(stderr, "cannot write %s\n", history);
            status = 1;
        }
    }
    MPI_Comm_free(&cart);
    return status;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int status = run(argc, argv);
    MPI_Finalize();
    return status;
}
