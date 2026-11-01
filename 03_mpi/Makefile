ifdef POLUS
MPICXX = mpicxx
ARCH = -mcpu=power8
else
MPICXX = /opt/homebrew/bin/mpicxx
endif
CXXFLAGS = -O3 -std=c++11 -Wall -Wextra $(ARCH)
SRC = solver.cpp solver.h problem.h decomp.h

solver: $(SRC)
	$(MPICXX) $(CXXFLAGS) solver.cpp -o $@

# mpicxx на Polus вызывает IBM XL; OMPI_CXX подменяет компилятор под обёрткой на GCC.
solver_gcc: $(SRC)
	OMPI_CXX=g++ $(MPICXX) $(CXXFLAGS) solver.cpp -o $@

# XL с его собственными флагами под POWER8 вместо gcc-шного -mcpu.
solver_xlopt: $(SRC)
	$(MPICXX) -O3 -std=c++11 -qarch=pwr8 -qtune=pwr8 solver.cpp -o $@

all: solver solver_gcc solver_xlopt

clean:
	rm -f solver solver_gcc solver_xlopt
