/*
 * GPU I/O Example for CHFS
 *
 * This example demonstrates GPU Direct Storage (GDS) style I/O with CHFS.
 * It writes data from a GPU buffer to CHFS and reads it back for validation.
 *
 * The example works in three modes:
 * 1. With CUDA: Uses actual GPU memory via cudaMalloc
 * 2. Without CUDA: Simulates GPU buffers using host memory (bounce-only mode)
 * 3. Explicitly bounce: Forces bounce buffer path via CHFS_GPU_IO_POLICY=bounce
 *
 * Build without CUDA:
 *   cc -O -Wall gpu_io_example.c -o gpu_io_example \
 *      $(pkg-config --cflags --libs chfs)
 *
 * Build with CUDA:
 *   nvcc -O2 gpu_io_example.c -o gpu_io_example \
 *      $(pkg-config --cflags --libs chfs) -lcudart
 *
 * Run:
 *   export CHFS_SERVER=<server_address>
 *   ./gpu_io_example [size_in_bytes]
 *
 * Environment variables:
 *   CHFS_GPU_IO=1            - Enable GPU I/O (required for GPU paths)
 *   CHFS_GPU_IO_POLICY=auto  - auto|gds|rdma|bounce
 *   CHFS_GPU_STATS=1         - Enable statistics collection
 *
 * Example with bounce mode (no GPU needed):
 *   export CHFS_GPU_IO=1
 *   export CHFS_GPU_IO_POLICY=bounce
 *   ./gpu_io_example 4096
 */

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <chfs.h>
#include <chfs_gpu.h>

#ifdef CHFS_HAVE_CUDA
#include <cuda_runtime.h>
#define CUDA_CHECK(call)                                                \
	do {                                                            \
		cudaError_t err = call;                                 \
		if (err != cudaSuccess) {                               \
			fprintf(stderr, "CUDA error at %s:%d: %s\n",    \
			    __FILE__, __LINE__,                         \
			    cudaGetErrorString(err));                   \
			exit(1);                                        \
		}                                                       \
	} while (0)
#endif

#define DEFAULT_SIZE	4096
#define TEST_FILE	"gpu_io_test.dat"

/*
 * Allocate a buffer. If CUDA is available, allocates GPU memory.
 * Otherwise, allocates host memory to simulate GPU buffer for testing.
 */
static void *
alloc_gpu_buffer(size_t size, int *is_real_gpu)
{
	void *ptr;

#ifdef CHFS_HAVE_CUDA
	CUDA_CHECK(cudaMalloc(&ptr, size));
	*is_real_gpu = 1;
	printf("Allocated %zu bytes of GPU memory\n", size);
#else
	ptr = malloc(size);
	if (ptr == NULL) {
		perror("malloc");
		exit(1);
	}
	*is_real_gpu = 0;
	printf("Allocated %zu bytes of simulated GPU memory (host buffer)\n",
	    size);
#endif
	return (ptr);
}

/*
 * Free a buffer.
 */
static void
free_gpu_buffer(void *ptr, int is_real_gpu)
{
#ifdef CHFS_HAVE_CUDA
	if (is_real_gpu)
		CUDA_CHECK(cudaFree(ptr));
	else
#else
	(void)is_real_gpu;
#endif
		free(ptr);
}

/*
 * Initialize buffer with pattern. For real GPU memory, uses cudaMemcpy.
 */
static void
init_buffer(void *gpu_ptr, size_t size, int is_real_gpu, unsigned char pattern)
{
	unsigned char *host_buf;
	size_t i;

	host_buf = malloc(size);
	if (host_buf == NULL) {
		perror("malloc");
		exit(1);
	}

	/* Fill with pattern */
	for (i = 0; i < size; i++)
		host_buf[i] = (unsigned char)((pattern + i) & 0xFF);

#ifdef CHFS_HAVE_CUDA
	if (is_real_gpu) {
		CUDA_CHECK(cudaMemcpy(gpu_ptr, host_buf, size,
		    cudaMemcpyHostToDevice));
	} else
#else
	(void)is_real_gpu;
#endif
	{
		memcpy(gpu_ptr, host_buf, size);
	}

	free(host_buf);
}

/*
 * Verify buffer contents. For real GPU memory, uses cudaMemcpy.
 */
static int
verify_buffer(void *gpu_ptr, size_t size, int is_real_gpu, unsigned char pattern)
{
	unsigned char *host_buf;
	size_t i;
	int errors = 0;

	host_buf = malloc(size);
	if (host_buf == NULL) {
		perror("malloc");
		exit(1);
	}

#ifdef CHFS_HAVE_CUDA
	if (is_real_gpu) {
		CUDA_CHECK(cudaMemcpy(host_buf, gpu_ptr, size,
		    cudaMemcpyDeviceToHost));
	} else
#else
	(void)is_real_gpu;
#endif
	{
		memcpy(host_buf, gpu_ptr, size);
	}

	/* Verify pattern */
	for (i = 0; i < size; i++) {
		unsigned char expected = (unsigned char)((pattern + i) & 0xFF);
		if (host_buf[i] != expected) {
			if (errors < 10) {
				fprintf(stderr,
				    "Mismatch at offset %zu: "
				    "expected 0x%02x, got 0x%02x\n",
				    i, expected, host_buf[i]);
			}
			errors++;
		}
	}

	free(host_buf);
	return (errors);
}

/*
 * Clear buffer contents (set to zero).
 */
static void
clear_buffer(void *gpu_ptr, size_t size, int is_real_gpu)
{
#ifdef CHFS_HAVE_CUDA
	if (is_real_gpu) {
		CUDA_CHECK(cudaMemset(gpu_ptr, 0, size));
	} else
#else
	(void)is_real_gpu;
#endif
	{
		memset(gpu_ptr, 0, size);
	}
}

static void
print_stats(void)
{
	chfs_gpu_stats_t stats;

	if (chfs_gpu_get_stats(&stats) != 0)
		return;

	printf("\nGPU I/O Statistics:\n");
	printf("  Bytes via local GDS:        %lu\n",
	    (unsigned long)stats.bytes_local_gds);
	printf("  Bytes via remote RDMA:      %lu\n",
	    (unsigned long)stats.bytes_remote_rdma);
	printf("  Bytes via local pmem:       %lu\n",
	    (unsigned long)stats.bytes_local_pmem_memcpy);
	printf("  Bytes via bounce buffer:    %lu\n",
	    (unsigned long)stats.bytes_bounce);

	if (stats.fallback_no_cuda || stats.fallback_no_cufile ||
	    stats.fallback_not_local || stats.fallback_align) {
		printf("Fallback counts:\n");
		if (stats.fallback_no_cuda)
			printf("  No CUDA:        %lu\n",
			    (unsigned long)stats.fallback_no_cuda);
		if (stats.fallback_no_cufile)
			printf("  No cuFile:      %lu\n",
			    (unsigned long)stats.fallback_no_cufile);
		if (stats.fallback_not_local)
			printf("  Not local:      %lu\n",
			    (unsigned long)stats.fallback_not_local);
		if (stats.fallback_align)
			printf("  Alignment:      %lu\n",
			    (unsigned long)stats.fallback_align);
	}
}

int
main(int argc, char *argv[])
{
	size_t size = DEFAULT_SIZE;
	void *write_buf, *read_buf;
	int is_real_gpu;
	chfs_buf_t buf;
	chfs_gpu_caps_t caps;
	chfs_gpu_io_opts_t opts;
	int fd;
	ssize_t ret;
	int errors;
	unsigned char pattern = 0x42;

	/* Parse command line */
	if (argc > 1)
		size = (size_t)atol(argv[1]);
	if (size == 0) {
		fprintf(stderr, "Usage: %s [size_in_bytes]\n", argv[0]);
		return (1);
	}

	printf("=== CHFS GPU I/O Example ===\n\n");
	printf("I/O size: %zu bytes\n", size);

	/* Initialize GPU I/O subsystem */
	chfs_gpu_init();

	/* Check capabilities */
	if (chfs_gpu_get_caps(&caps) != 0) {
		perror("chfs_gpu_get_caps");
		return (1);
	}

	printf("GPU Capabilities:\n");
	printf("  CUDA:      %s\n", caps.have_cuda ? "yes" : "no");
	printf("  cuFile:    %s\n", caps.have_cufile ? "yes" : "no");
	printf("  GPU RDMA:  %s\n", caps.have_gpu_rdma ? "yes" : "no");

	if (!caps.have_cuda) {
		printf("\nNote: Running in bounce-only mode (no CUDA)\n");
	}

	/* Initialize CHFS */
	if (chfs_init(NULL) != 0) {
		fprintf(stderr, "chfs_init failed: %s\n", strerror(errno));
		fprintf(stderr, "Make sure CHFS_SERVER is set\n");
		return (1);
	}

	printf("Connected to CHFS (%d servers)\n", chfs_size());
	printf("\n");

	/* Allocate buffers */
	write_buf = alloc_gpu_buffer(size, &is_real_gpu);
	read_buf = alloc_gpu_buffer(size, &is_real_gpu);

	/* Initialize write buffer with pattern */
	init_buffer(write_buf, size, is_real_gpu, pattern);

	/* Set up I/O options */
	memset(&opts, 0, sizeof(opts));
	opts.policy = CHFS_GPU_IO_POLICY_AUTO;
	opts.allow_fallback = 1;
	opts.enable_stats = 1;

	/* Create file */
	fd = chfs_create(TEST_FILE, O_RDWR, 0644);
	if (fd < 0) {
		fprintf(stderr, "chfs_create failed: %s\n", strerror(errno));
		goto cleanup;
	}
	printf("Created file: %s\n", TEST_FILE);

	/* Write from GPU buffer */
	printf("Writing %zu bytes from GPU buffer...\n", size);

	buf.ptr = write_buf;
	buf.mem_type = is_real_gpu ? CHFS_MEM_CUDA_DEVICE : CHFS_MEM_HOST;

	ret = chfs_pwrite_buf(fd, buf, size, 0, &opts);
	if (ret < 0) {
		fprintf(stderr, "chfs_pwrite_buf failed: %s\n", strerror(errno));
		chfs_close(fd);
		goto cleanup;
	}
	if ((size_t)ret != size) {
		fprintf(stderr, "Short write: %zd of %zu bytes\n", ret, size);
		chfs_close(fd);
		goto cleanup;
	}
	printf("Write complete: %zd bytes\n", ret);

	/* Sync to ensure data is persisted */
	chfs_fsync(fd);

	/* Clear read buffer */
	clear_buffer(read_buf, size, is_real_gpu);

	/* Read back into GPU buffer */
	printf("Reading %zu bytes into GPU buffer...\n", size);

	buf.ptr = read_buf;
	buf.mem_type = is_real_gpu ? CHFS_MEM_CUDA_DEVICE : CHFS_MEM_HOST;

	ret = chfs_pread_buf(fd, buf, size, 0, &opts);
	if (ret < 0) {
		fprintf(stderr, "chfs_pread_buf failed: %s\n", strerror(errno));
		chfs_close(fd);
		goto cleanup;
	}
	if ((size_t)ret != size) {
		fprintf(stderr, "Short read: %zd of %zu bytes\n", ret, size);
		chfs_close(fd);
		goto cleanup;
	}
	printf("Read complete: %zd bytes\n", ret);

	/* Close file */
	chfs_close(fd);

	/* Verify data */
	printf("Verifying data...\n");
	errors = verify_buffer(read_buf, size, is_real_gpu, pattern);
	if (errors == 0) {
		printf("Verification PASSED!\n");
	} else {
		printf("Verification FAILED: %d errors\n", errors);
	}

	/* Print statistics */
	print_stats();

	/* Cleanup */
	printf("\nCleaning up...\n");
	chfs_unlink(TEST_FILE);

cleanup:
	free_gpu_buffer(write_buf, is_real_gpu);
	free_gpu_buffer(read_buf, is_real_gpu);
	chfs_term();

	printf("Done.\n");
	return (errors > 0 ? 1 : 0);
}
