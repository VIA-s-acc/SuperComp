ifdef POLUS
MPICXX = OMPI_CXX=g++ mpicxx
MPIEXEC = mpiexec
ARCH = -mcpu=power8
else
MPICXX = OMPI_CXX=/opt/homebrew/bin/g++-16 /opt/homebrew/bin/mpicxx
MPIEXEC = /opt/homebrew/bin/mpiexec
endif
CXXFLAGS = -O3 -std=c++11 -Wall -Wextra -fopenmp $(ARCH)
HDR = solver.h problem.h decomp.h

.PHONY: test all clean

solver: solver.cpp $(HDR)
	$(MPICXX) $(CXXFLAGS) solver.cpp -o $@

run_tests: test.cpp $(HDR)
	$(MPICXX) $(CXXFLAGS) test.cpp -o $@

test: run_tests
	for p in 1 2 4; do OMP_NUM_THREADS=2 $(MPIEXEC) -np $$p ./run_tests || exit 1; done

all: solver run_tests

clean:
	rm -f solver run_tests
