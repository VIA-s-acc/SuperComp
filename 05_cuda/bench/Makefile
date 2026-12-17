ifdef POLUS
CXX = g++
MPICXX = OMPI_CXX=g++ mpicxx
ARCHF = -mcpu=power8
else
CXX = /opt/homebrew/bin/g++-16
MPICXX = OMPI_CXX=/opt/homebrew/bin/g++-16 /opt/homebrew/bin/mpicxx
endif
FLAGS = -O3 -std=c++11 $(ARCHF)
HDR = solver.h problem.h decomp.h

all: serial mpi hybrid

serial: serial.cpp
	$(CXX) $(FLAGS) serial.cpp -o $@

mpi: solver.cpp $(HDR)
	$(MPICXX) $(FLAGS) -Wno-unknown-pragmas solver.cpp -o $@

hybrid: solver.cpp $(HDR)
	$(MPICXX) $(FLAGS) -fopenmp solver.cpp -o $@

clean:
	rm -f serial mpi hybrid
