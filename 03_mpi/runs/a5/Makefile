ifdef POLUS
# mpicxx на Polus по умолчанию вызывает IBM XL; OMPI_CXX подменяет его на GCC,
# которым собраны serial и OpenMP.
MPICXX = OMPI_CXX=g++ mpicxx
XLCXX = mpicxx
ARCH = -mcpu=power8
else
MPICXX = /opt/homebrew/bin/mpicxx
XLCXX = $(MPICXX)
endif
CXXFLAGS = -O3 -std=c++11 -Wall -Wextra $(ARCH)
SRC = solver.cpp solver.h problem.h decomp.h

solver: $(SRC)
	$(MPICXX) $(CXXFLAGS) solver.cpp -o $@

solver_xl: $(SRC)
	$(XLCXX) $(CXXFLAGS) solver.cpp -o $@

all: solver solver_xl

clean:
	rm -f solver solver_xl
