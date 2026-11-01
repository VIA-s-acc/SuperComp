ifdef POLUS
# mpicxx на Polus по умолчанию вызывает IBM XL; OMPI_CXX подменяет его на GCC,
# которым собраны serial и OpenMP.
MPICXX = OMPI_CXX=g++ mpicxx
XLCXX = mpicxx
MPIEXEC = mpiexec
ARCH = -mcpu=power8
else
MPICXX = /opt/homebrew/bin/mpicxx
XLCXX = $(MPICXX)
MPIEXEC = /opt/homebrew/bin/mpiexec
endif
CXXFLAGS = -O3 -std=c++11 -Wall -Wextra $(ARCH)
HDR = solver.h problem.h decomp.h

.PHONY: test all clean

solver: solver.cpp $(HDR)
	$(MPICXX) $(CXXFLAGS) solver.cpp -o $@

solver_xl: solver.cpp $(HDR)
	$(XLCXX) $(CXXFLAGS) solver.cpp -o $@

run_tests: test.cpp $(HDR)
	$(MPICXX) $(CXXFLAGS) test.cpp -o $@

test: run_tests
	for p in 1 2 3 4 6; do $(MPIEXEC) -np $$p ./run_tests || exit 1; done

all: solver solver_xl

clean:
	rm -f solver solver_xl run_tests
