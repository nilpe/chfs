CFLAGS=$(shell pkg-config --cflags chfs)
LIBS=$(shell pkg-config --libs chfs)

# CUDA configuration (optional)
# Filter out -pthread from CFLAGS/LIBS for nvcc, use -Xcompiler instead
NVCC = nvcc
NVCC_CFLAGS = $(filter-out -pthread,$(CFLAGS))
NVCC_LFLAGS = $(filter-out -pthread,$(LIBS))
NVCC_FLAGS = -O2 $(NVCC_CFLAGS) -Xcompiler -pthread
NVCC_LIBS = $(NVCC_LFLAGS) -lcudart

all: test test_gpu

# Build with CUDA support for test_gpu_io
cuda: test_gpu_io_cuda cuda_chfs_test

test: test.c
	cc -O -Wall test.c -o test $(CFLAGS) $(LIBS)

test_gpu: test_gpu.c
	cc -O -Wall test_gpu.c -o test_gpu $(CFLAGS) $(LIBS)

# GPU I/O integration test (can build with or without CUDA)
test_gpu_io: test_gpu_io.c
	cc -O -Wall test_gpu_io.c -o test_gpu_io $(CFLAGS) $(LIBS)

# GPU I/O integration test with CUDA support
test_gpu_io_cuda: test_gpu_io.c
	$(NVCC) $(NVCC_FLAGS) -DCHFS_HAVE_CUDA -o test_gpu_io $< $(NVCC_LIBS)

# CUDA native test (requires nvcc)
cuda_chfs_test: cuda_chfs_test.cu
	$(NVCC) $(NVCC_FLAGS) -o $@ $< $(NVCC_LIBS)

clean:
	rm -f test test_gpu test_gpu_io cuda_chfs_test

.PHONY: all cuda clean
