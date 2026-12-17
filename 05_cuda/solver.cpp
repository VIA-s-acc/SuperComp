#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mpi.h>
#include <stdint.h>
#include <vector>
#include "decomp.h"
#include "solver.h"

const int ATTEMPT = 1;
const char *const GT_NAMES[GT_COUNT] = {"alloc", "h2d", "k_start", "k_ap", "k_update", "k_direction", "k_reduce",
                                        "k_halo", "d2h", "free_gpu"};
const char *const CT_NAMES[CT_COUNT] = {"mpi_halo", "mpi_allreduce", "free"};

static bool gather_dump(const char *path, const Grid &g, MPI_Comm cart, int rank)
{
    std::vector<double> w = gather(g, cart);
    int ok = 1;
    if (rank == 0) {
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

    const char *dump = 0;
    int max_iter = 0;
    std::vector<const char *> pos;
    for (int a = 1; a < argc; a++) {
        if (std::strcmp(argv[a], "--dump") == 0 && a + 1 < argc)
            dump = argv[++a];
        else if (std::strcmp(argv[a], "--max-iter") == 0 && a + 1 < argc)
            max_iter = std::atoi(argv[++a]);
        else
            pos.push_back(argv[a]);
    }
    if (pos.size() < 2) {
        if (world_rank == 0)
            std::fprintf(stderr, "usage: %s M N [delta] [--max-iter K] [--dump file]\n", argv[0]);
        return 2;
    }
    const int M = std::atoi(pos[0]), N = std::atoi(pos[1]);
    const double delta = pos.size() > 2 ? std::atof(pos[2]) : 1e-6;
    if (max_iter <= 0 || max_iter > (M - 1) * (N - 1))
        max_iter = (M - 1) * (N - 1);

    char gpu_name[128];
    int gpus = gpu_select(world_rank, gpu_name, sizeof gpu_name);
    if (gpus == 0) {
        std::fprintf(stderr, "rank %d: no CUDA device\n", world_rank);
        return 3;
    }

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
    double t_setup = MPI_Wtime() - t0;
    double gt[GT_COUNT], ct[CT_COUNT];
    int iters;
    {
        Halo halo(cart, ni, nj);
        iters = cg(g, halo, delta, max_iter, gt, ct);
    }
    double local[GT_COUNT + CT_COUNT + 2];
    local[0] = MPI_Wtime() - t0;
    local[1] = t_setup;
    for (int i = 0; i < GT_COUNT; i++)
        local[2 + i] = gt[i];
    for (int i = 0; i < CT_COUNT; i++)
        local[2 + GT_COUNT + i] = ct[i];
    double times[GT_COUNT + CT_COUNT + 2];
    MPI_Reduce(local, times, GT_COUNT + CT_COUNT + 2, MPI_DOUBLE, MPI_MAX, 0, cart);

    int ic = M / 2 - i0 + 1, jc = N / 2 - j0 + 1;
    double local_w00 = ic >= 1 && ic <= ni && jc >= 1 && jc <= nj ? g.w[ic * g.s + jc] : 0, w00;
    MPI_Reduce(&local_w00, &w00, 1, MPI_DOUBLE, MPI_SUM, 0, cart);

    if (rank == 0) {
        std::printf("RESULT impl=cuda attempt=%d M=%d N=%d P=%d T=1 iters=%d time=%.6f w00=%.12f decomp=%dx%d gpu=%s gpus_per_node=%d\n",
                    ATTEMPT, M, N, size, iters, times[0], w00, d.px, d.py, gpu_name, gpus);
        std::printf("TIMES M=%d N=%d P=%d iters=%d total=%.6f setup=%.6f", M, N, size, iters, times[0], times[1]);
        for (int i = 0; i < GT_COUNT; i++)
            std::printf(" %s=%.6f", GT_NAMES[i], times[2 + i]);
        for (int i = 0; i < CT_COUNT; i++)
            std::printf(" %s=%.6f", CT_NAMES[i], times[2 + GT_COUNT + i]);
        std::printf("\n");
    }

    int status = 0;
    if (dump && !gather_dump(dump, g, cart, rank)) {
        if (rank == 0)
            std::fprintf(stderr, "cannot write %s\n", dump);
        status = 1;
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
