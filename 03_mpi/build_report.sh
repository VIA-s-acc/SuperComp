#!/bin/sh
set -e
cd "$(dirname "$0")"
make solver
mkdir -p dumps
[ -f dumps/serial_80x80.bin ] || (cd ../02_openmp && make solver && OMP_NUM_THREADS=1 ./solver 80 80 --dump ../03_mpi/dumps/serial_80x80.bin)
[ -f dumps/mpi_80x80_p4.bin ] || ${MPIEXEC:-/opt/homebrew/bin/mpiexec} -np 4 ./solver 80 80 --dump dumps/mpi_80x80_p4.bin
python3 make_table.py runs/table2/table2.*.out --slow runs/table2_c2c3/table2b.*.out > /dev/null
if [ -f dumps/sol_800x1200.bin ]; then
    python3 make_figures.py dumps/sol_800x1200.bin
else
    python3 make_figures.py
fi
cd report
xelatex -interaction=nonstopmode -halt-on-error report.tex > build.log
xelatex -interaction=nonstopmode -halt-on-error report.tex > build.log
echo "report: $(pwd)/report.pdf"
