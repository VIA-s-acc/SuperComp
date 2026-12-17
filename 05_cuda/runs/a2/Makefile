ARCH = sm_60
HOST_COMP = mpicc
NVCC = /usr/local/cuda/bin/nvcc
export OMPI_CC = gcc
NVFLAGS = -O3 -std=c++11 -arch=$(ARCH) -ccbin $(HOST_COMP) -Xcompiler -O3
LIBS = -lstdc++ -lm
HDR = solver.h problem.h decomp.h gpu.h
MAC_MPICXX = /opt/homebrew/bin/mpicxx
MAC_MPIEXEC = /opt/homebrew/bin/mpiexec

.PHONY: all test mac mac_test clean

all: solver run_tests

solver: solver.cpp gpu.cu $(HDR)
	$(NVCC) $(NVFLAGS) -x cu solver.cpp gpu.cu -o $@ $(LIBS)

run_tests: test.cpp gpu.cu $(HDR)
	$(NVCC) $(NVFLAGS) -x cu test.cpp gpu.cu -o $@ $(LIBS)

mac: solver.cpp gpu_stub.cpp $(HDR)
	$(MAC_MPICXX) -O3 -std=c++11 -Wall -Wextra solver.cpp gpu_stub.cpp -o solver_stub

mac_test: test.cpp gpu_stub.cpp $(HDR)
	$(MAC_MPICXX) -O3 -std=c++11 -Wall -Wextra test.cpp gpu_stub.cpp -o run_tests_stub
	for p in 1 2 4; do $(MAC_MPIEXEC) -np $$p ./run_tests_stub || exit 1; done

clean:
	rm -f solver run_tests solver_stub run_tests_stub
