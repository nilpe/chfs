#ifndef CHFS_GPU_H
#define CHFS_GPU_H

#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
	CHFS_MEM_HOST = 0,
	CHFS_MEM_CUDA_DEVICE = 1,
	CHFS_MEM_CUDA_MANAGED = 2
} chfs_mem_type_t;

typedef enum {
	CHFS_GPU_IO_POLICY_AUTO = 0,
	CHFS_GPU_IO_POLICY_GDS = 1,
	CHFS_GPU_IO_POLICY_RDMA = 2,
	CHFS_GPU_IO_POLICY_BOUNCE = 3
} chfs_gpu_io_policy_t;

/* I/O path selection */
typedef enum {
	CHFS_PATH_LOCAL_GDS = 0,
	CHFS_PATH_REMOTE_RDMA = 1,
	CHFS_PATH_LOCAL_PMEM_MEMCPY = 2,
	CHFS_PATH_BOUNCE = 3
} chfs_gpu_path_t;

/* Fallback reason codes */
typedef enum {
	CHFS_FALLBACK_NONE = 0,
	CHFS_FALLBACK_NO_CUDA = 1,
	CHFS_FALLBACK_NO_CUFILE = 2,
	CHFS_FALLBACK_NOT_LOCAL = 3,
	CHFS_FALLBACK_NOT_POSIX_BACKEND = 4,
	CHFS_FALLBACK_ALIGN = 5,
	CHFS_FALLBACK_GPU_RDMA_UNSUPPORTED = 6
} chfs_gpu_fallback_reason_t;

typedef struct {
	void *ptr;
	chfs_mem_type_t mem_type;
} chfs_buf_t;

typedef struct {
	chfs_gpu_io_policy_t policy;
	int allow_fallback;
	int require_odirect;
	size_t align;
	int enable_stats;
	int cuda_device;
	void *stream;
} chfs_gpu_io_opts_t;

/* Default initializer for chfs_gpu_io_opts_t */
#define CHFS_GPU_IO_OPTS_INIT { \
	.policy = CHFS_GPU_IO_POLICY_AUTO, \
	.allow_fallback = 1, \
	.require_odirect = 0, \
	.align = 0, \
	.enable_stats = 0, \
	.cuda_device = -1, \
	.stream = NULL \
}

typedef struct {
	int have_cuda;
	int have_cufile;
	int have_gpu_rdma;
} chfs_gpu_caps_t;

/* GPU I/O statistics - gated by opts->enable_stats */
typedef struct {
	uint64_t bytes_local_gds;
	uint64_t bytes_remote_rdma;
	uint64_t bytes_local_pmem_memcpy;
	uint64_t bytes_bounce;
	uint64_t fallback_no_cuda;
	uint64_t fallback_no_cufile;
	uint64_t fallback_not_local;
	uint64_t fallback_not_posix_backend;
	uint64_t fallback_align;
	uint64_t fallback_gpu_rdma_unsupported;
} chfs_gpu_stats_t;

/* Optional GPU I/O. Returns -1 with errno=ENOSYS if GPU support is absent. */
int chfs_gpu_get_caps(chfs_gpu_caps_t *caps);

/* Initialize GPU I/O subsystem from environment variables */
void chfs_gpu_init(void);

/* Get/reset GPU I/O statistics */
int chfs_gpu_get_stats(chfs_gpu_stats_t *stats);
void chfs_gpu_reset_stats(void);

ssize_t chfs_pread_buf(int fd, chfs_buf_t dst, size_t size, off_t offset,
	const chfs_gpu_io_opts_t *opts);
ssize_t chfs_pwrite_buf(int fd, chfs_buf_t src, size_t size, off_t offset,
	const chfs_gpu_io_opts_t *opts);

ssize_t chfs_pread_gpu(int fd, void *dptr, size_t size, off_t offset,
	const chfs_gpu_io_opts_t *opts);
ssize_t chfs_pwrite_gpu(int fd, const void *dptr, size_t size, off_t offset,
	const chfs_gpu_io_opts_t *opts);

#ifdef __cplusplus
}
#endif

#endif /* CHFS_GPU_H */
