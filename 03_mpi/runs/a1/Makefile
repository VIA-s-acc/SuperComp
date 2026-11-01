ifdef POLUS
MPICXX = mpicxx
ARCH = -mcpu=power8
else
MPICXX = /opt/homebrew/bin/mpicxx
endif
CXXFLAGS = -O3 -std=c++11 -Wall -Wextra $(ARCH)

solver: solver.cpp solver.h problem.h decomp.h
	$(MPICXX) $(CXXFLAGS) solver.cpp -o $@

clean:
	rm -f solver
