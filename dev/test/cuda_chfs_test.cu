/*
 * cuda_chfs_test.cu - Simple CUDA + CHFS GPU I/O Test
 *
 * This test demonstrates:
 * 1. Generating data on GPU using a CUDA kernel
 * 2. Writing GPU memory directly to CHFS (using cuFile/GDS if available)
 * 3. Reading from CHFS directly to GPU memory
 * 4. Verifying data on GPU using a CUDA kernel
 *
 * Build:
 *   nvcc -O2 cuda_chfs_test.cu -o cuda_chfs_test \
 *       $(pkg-config --cflags --libs chfs) -lcudart
 *
 * Run:
 *   export CHFS_SERVER=<server_address>
 *   export CHFS_GPU_IO=1
 *   ./cuda_chfs_test [size_in_mb]
 *
 * Example with GDS (requires cuFile and local XFS):
 *   export CHFS_GPU_IO=1
 *   export CHFS_GPU_IO_POLICY=gds
 *   ./cuda_chfs_test 64
 *
 * Example with bounce buffer (works everywhere):
 *   export CHFS_GPU_IO=1
 *   export CHFS_GPU_IO_POLICY=bounce
 *   ./cuda_chfs_test 64
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <cuda_runtime.h>

extern "C" {
#include <chfs.h>
#include <chfs_gpu.h>
}

#define CUDA_CHECK(call)                                                    \
    do {                                                                    \
        cudaError_t err = call;                                             \
        if (err != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error at %s:%d: %s\n",                    \
                __FILE__, __LINE__, cudaGetErrorString(err));               \
            exit(1);                                                        \
        }                                                                   \
    } while (0)

#define DEFAULT_SIZE_MB     16
#define BLOCK_SIZE          256
#define TEST_FILE           "/gpu_test_data.bin"

/* CUDA kernel: Generate test pattern on GPU */
__global__ void
generate_pattern(unsigned char *data, size_t size, unsigned int seed)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    for (size_t i = idx; i < size; i += stride) {
        /* Simple reproducible pattern based on index and seed */
        data[i] = (unsigned char)((i ^ seed) & 0xFF);
    }
}

/* CUDA kernel: Verify test pattern on GPU, count mismatches */
__global__ void
verify_pattern(unsigned char *data, size_t size, unsigned int seed,
               unsigned int *error_count)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    for (size_t i = idx; i < size; i += stride) {
        unsigned char expected = (unsigned char)((i ^ seed) & 0xFF);
        if (data[i] != expected) {
            atomicAdd(error_count, 1);
        }
    }
}

/* Print GPU I/O statistics */
static void
print_stats(void)
{
    chfs_gpu_stats_t stats;

    if (chfs_gpu_get_stats(&stats) != 0)
        return;

    printf("\n--- GPU I/O Statistics ---\n");
    printf("  Local GDS (cuFile):     %lu bytes\n",
        (unsigned long)stats.bytes_local_gds);
    printf("  Remote RDMA:            %lu bytes\n",
        (unsigned long)stats.bytes_remote_rdma);
    printf("  Local Pmem:             %lu bytes\n",
        (unsigned long)stats.bytes_local_pmem_memcpy);
    printf("  Bounce buffer:          %lu bytes\n",
        (unsigned long)stats.bytes_bounce);

    if (stats.fallback_no_cuda || stats.fallback_no_cufile ||
        stats.fallback_not_local || stats.fallback_align) {
        printf("Fallbacks:\n");
        if (stats.fallback_no_cuda)
            printf("  No CUDA:      %lu\n", (unsigned long)stats.fallback_no_cuda);
        if (stats.fallback_no_cufile)
            printf("  No cuFile:    %lu\n", (unsigned long)stats.fallback_no_cufile);
        if (stats.fallback_not_local)
            printf("  Not local:    %lu\n", (unsigned long)stats.fallback_not_local);
        if (stats.fallback_align)
            printf("  Alignment:    %lu\n", (unsigned long)stats.fallback_align);
    }
}

/* Print elapsed time and throughput */
static void
print_throughput(const char *op, size_t bytes, double elapsed_ms)
{
    double mb = bytes / (1024.0 * 1024.0);
    double sec = elapsed_ms / 1000.0;
    double mbps = mb / sec;
    printf("  %s: %.2f MB in %.2f ms = %.2f MB/s\n", op, mb, elapsed_ms, mbps);
}

int
main(int argc, char *argv[])
{
    size_t size_mb = DEFAULT_SIZE_MB;
    size_t size;
    unsigned char *d_write_buf = NULL;
    unsigned char *d_read_buf = NULL;
    unsigned int *d_error_count = NULL;
    unsigned int h_error_count;
    unsigned int seed = 0xDEADBEEF;
    int fd = -1;
    ssize_t ret;
    chfs_gpu_caps_t caps;
    chfs_gpu_io_opts_t opts;
    cudaEvent_t start, stop;
    float elapsed_ms;
    int cuda_device = 0;
    int num_blocks;
    int result = 0;

    /* Parse arguments */
    if (argc > 1) {
        char *endptr;
        size_mb = strtoul(argv[1], &endptr, 10);
        if (*endptr != '\0' || size_mb == 0) {
            fprintf(stderr, "Usage: %s [size_in_mb]\n", argv[0]);
            return 1;
        }
    }
    size = size_mb * 1024UL * 1024UL;  /* Prevent integer overflow */

    printf("=== CUDA + CHFS GPU I/O Test ===\n\n");
    printf("Test size: %zu MB (%zu bytes)\n", size_mb, size);

    /* Initialize CUDA */
    CUDA_CHECK(cudaSetDevice(cuda_device));
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    /* Print CUDA device info */
    {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, cuda_device));
        printf("CUDA Device: %s\n", prop.name);
    }

    /* Initialize CHFS GPU I/O subsystem */
    chfs_gpu_init();

    /* Check capabilities */
    if (chfs_gpu_get_caps(&caps) != 0) {
        fprintf(stderr, "chfs_gpu_get_caps failed\n");
        return 1;
    }

    printf("\nGPU I/O Capabilities:\n");
    printf("  CUDA:      %s\n", caps.have_cuda ? "yes" : "no (compiled without CUDA!)");
    printf("  cuFile:    %s\n", caps.have_cufile ? "yes" : "no");
    printf("  GPU RDMA:  %s\n", caps.have_gpu_rdma ? "yes" : "no");

    if (!caps.have_cuda) {
        fprintf(stderr, "\nError: CHFS was compiled without CUDA support!\n");
        fprintf(stderr, "Rebuild CHFS with: ./configure --with-cuda\n");
        return 1;
    }

    /* Initialize CHFS */
    printf("\nConnecting to CHFS...\n");
    if (chfs_init(NULL) != 0) {
        fprintf(stderr, "chfs_init failed: %s\n", strerror(errno));
        fprintf(stderr, "Make sure CHFS_SERVER environment variable is set.\n");
        return 1;
    }
    printf("Connected to CHFS cluster (%d server(s))\n", chfs_size());

    /* Allocate GPU buffers */
    printf("\nAllocating GPU memory...\n");
    CUDA_CHECK(cudaMalloc(&d_write_buf, size));
    CUDA_CHECK(cudaMalloc(&d_read_buf, size));
    CUDA_CHECK(cudaMalloc(&d_error_count, sizeof(unsigned int)));
    printf("  Write buffer: %p\n", (void *)d_write_buf);
    printf("  Read buffer:  %p\n", (void *)d_read_buf);

    /* Generate test data on GPU */
    printf("\nGenerating test pattern on GPU...\n");
    num_blocks = (size + BLOCK_SIZE - 1) / BLOCK_SIZE;
    /* Modern GPUs support up to 2^31-1 blocks, but cap at reasonable value */
    if (num_blocks > 1048576) num_blocks = 1048576;  /* 1M blocks max */

    CUDA_CHECK(cudaEventRecord(start));
    generate_pattern<<<num_blocks, BLOCK_SIZE>>>(d_write_buf, size, seed);
    CUDA_CHECK(cudaGetLastError());  /* Check for kernel launch errors */
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    printf("  Generated %zu MB in %.2f ms\n", size_mb, elapsed_ms);

    /* Set up I/O options */
    memset(&opts, 0, sizeof(opts));
    opts.policy = CHFS_GPU_IO_POLICY_AUTO;
    opts.allow_fallback = 1;
    opts.enable_stats = 1;
    opts.cuda_device = cuda_device;

    /* Create file */
    printf("\nCreating CHFS file: %s\n", TEST_FILE);
    fd = chfs_create(TEST_FILE, O_RDWR, 0644);
    if (fd < 0) {
        fprintf(stderr, "chfs_create failed: %s\n", strerror(errno));
        result = 1;
        goto cleanup;
    }

    /* Write GPU buffer to CHFS */
    printf("\nWriting GPU buffer to CHFS...\n");
    CUDA_CHECK(cudaEventRecord(start));

    ret = chfs_pwrite_gpu(fd, d_write_buf, size, 0, &opts);

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));

    if (ret < 0) {
        fprintf(stderr, "chfs_pwrite_gpu failed: %s\n", strerror(errno));
        result = 1;
        goto cleanup;
    }
    if ((size_t)ret != size) {
        fprintf(stderr, "Short write: %zd of %zu bytes\n", ret, size);
        result = 1;
        goto cleanup;
    }
    print_throughput("Write", size, elapsed_ms);

    /* Sync to ensure data is persisted */
    if (chfs_fsync(fd) != 0) {
        fprintf(stderr, "Warning: chfs_fsync failed: %s\n", strerror(errno));
    }

    /* Clear read buffer */
    CUDA_CHECK(cudaMemset(d_read_buf, 0, size));

    /* Read from CHFS to GPU buffer */
    printf("\nReading from CHFS to GPU buffer...\n");
    CUDA_CHECK(cudaEventRecord(start));

    ret = chfs_pread_gpu(fd, d_read_buf, size, 0, &opts);

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));

    if (ret < 0) {
        fprintf(stderr, "chfs_pread_gpu failed: %s\n", strerror(errno));
        result = 1;
        goto cleanup;
    }
    if ((size_t)ret != size) {
        fprintf(stderr, "Short read: %zd of %zu bytes\n", ret, size);
        result = 1;
        goto cleanup;
    }
    print_throughput("Read", size, elapsed_ms);

    /* Close file */
    chfs_close(fd);
    fd = -1;

    /* Verify data on GPU */
    printf("\nVerifying data on GPU...\n");
    CUDA_CHECK(cudaMemset(d_error_count, 0, sizeof(unsigned int)));

    CUDA_CHECK(cudaEventRecord(start));
    verify_pattern<<<num_blocks, BLOCK_SIZE>>>(d_read_buf, size, seed, d_error_count);
    CUDA_CHECK(cudaGetLastError());  /* Check for kernel launch errors */
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));

    CUDA_CHECK(cudaMemcpy(&h_error_count, d_error_count, sizeof(unsigned int),
        cudaMemcpyDeviceToHost));

    printf("  Verification completed in %.2f ms\n", elapsed_ms);

    if (h_error_count == 0) {
        printf("\n*** VERIFICATION PASSED ***\n");
    } else {
        printf("\n*** VERIFICATION FAILED: %u mismatches ***\n", h_error_count);
        result = 1;
    }

    /* Print statistics */
    print_stats();

cleanup:
    /* Cleanup */
    printf("\nCleaning up...\n");
    if (fd >= 0)
        chfs_close(fd);
    chfs_unlink(TEST_FILE);

    if (d_write_buf)
        cudaFree(d_write_buf);
    if (d_read_buf)
        cudaFree(d_read_buf);
    if (d_error_count)
        cudaFree(d_error_count);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    chfs_term();

    printf("Done.\n");
    return result;
}
