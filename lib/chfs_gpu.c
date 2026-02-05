#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/types.h>
#include <margo.h>
#include "config.h"
#include "ring_types.h"
#include "kv_types.h"
#include "chfs.h"
#include "chfs_err.h"
#include "chfs_internal.h"
#include "chfs_gpu.h"
#include "fs_types.h"
#include "fs_rpc.h"
#include "kv_err.h"
#include "log.h"
#include "ring_list.h"

#ifdef CHFS_HAVE_CUDA
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <cuda.h>
#endif

/* Environment variable names */
#define CHFS_GPU_IO_ENV		"CHFS_GPU_IO"
#define CHFS_GPU_IO_POLICY_ENV	"CHFS_GPU_IO_POLICY"
#define CHFS_GPU_REQUIRE_ODIRECT_ENV	"CHFS_GPU_REQUIRE_ODIRECT"
#define CHFS_GPU_ALIGN_ENV	"CHFS_GPU_ALIGN"
#define CHFS_GPU_STATS_ENV	"CHFS_GPU_STATS"
#define CHFS_GPU_LOG_LEVEL_ENV	"CHFS_GPU_LOG_LEVEL"

/* Default alignment for GPU I/O (4KB page aligned) */
#define CHFS_GPU_DEFAULT_ALIGN	4096

/* Default bounce buffer size (64KB) */
#define CHFS_GPU_DEFAULT_BOUNCE_SIZE	(64 * 1024)

/* Maximum number of pooled bounce buffers */
#define CHFS_GPU_BOUNCE_POOL_SIZE	4

/* Global GPU I/O configuration (set via env vars or API) */
static struct {
	int enabled;
	chfs_gpu_io_policy_t policy;
	int require_odirect;
	size_t align;
	int stats_enabled;
	int log_level;
	int initialized;
} chfs_gpu_config = {
	.enabled = 0,
	.policy = CHFS_GPU_IO_POLICY_AUTO,
	.require_odirect = 0,
	.align = CHFS_GPU_DEFAULT_ALIGN,
	.stats_enabled = 0,
	.log_level = 0,
	.initialized = 0
};

/* Global statistics (gated by stats_enabled) */
static chfs_gpu_stats_t chfs_gpu_stats;

/*
 * Server capability cache
 * Caches backend type and GPU capabilities per server
 */
#define MAX_SERVER_CACHE 16
static struct {
	pthread_mutex_t mutex;
	struct {
		char *server;
		uint32_t backend_type;
		uint32_t gpu_caps;
		int valid;
	} entries[MAX_SERVER_CACHE];
	int initialized;
} server_caps_cache = {
	.mutex = PTHREAD_MUTEX_INITIALIZER,
	.initialized = 0
};

/*
 * Pinned bounce buffer pool.
 * Uses cudaHostAlloc when CUDA is available, otherwise malloc.
 * Thread-safe via mutex protection.
 */
static struct {
	pthread_mutex_t mutex;
	void *buffers[CHFS_GPU_BOUNCE_POOL_SIZE];
	int in_use[CHFS_GPU_BOUNCE_POOL_SIZE];
	size_t buf_size;
	int initialized;
} chfs_bounce_pool = {
	.mutex = PTHREAD_MUTEX_INITIALIZER,
	.buf_size = CHFS_GPU_DEFAULT_BOUNCE_SIZE,
	.initialized = 0
};

static pthread_once_t chfs_bounce_pool_once = PTHREAD_ONCE_INIT;

#define IS_NULL_STRING(str) ((str) == NULL || (str)[0] == '\0')

/* Forward declaration for GPU RDMA runtime availability check */
#ifdef CHFS_HAVE_GPU_RDMA
extern int fs_rpc_gpu_rdma_available(void);
#endif

/*
 * Allocation tracking flag: 0 = malloc, 1 = cudaHostAlloc
 * Stored at the beginning of the allocation for tracking purposes
 */
#define ALLOC_FLAG_MALLOC	0
#define ALLOC_FLAG_CUDA		1
#define ALLOC_HEADER_SIZE	sizeof(int)

/*
 * Allocate a pinned host buffer.
 * Uses cudaHostAlloc when CUDA is available for better DMA performance.
 */
static void *
chfs_bounce_alloc(size_t size)
{
#ifdef CHFS_HAVE_CUDA
	void *ptr;
	cudaError_t err;
	int *flag;

	err = cudaHostAlloc(&ptr, size + ALLOC_HEADER_SIZE, cudaHostAllocDefault);
	if (err == cudaSuccess) {
		flag = (int *)ptr;
		*flag = ALLOC_FLAG_CUDA;
		return ((char *)ptr + ALLOC_HEADER_SIZE);
	}
	log_debug("chfs_bounce_alloc: cudaHostAlloc failed (%d), "
	    "falling back to malloc", (int)err);
#endif
	{
		void *ptr = malloc(size + ALLOC_HEADER_SIZE);
		if (ptr != NULL) {
			int *flag = (int *)ptr;
			*flag = ALLOC_FLAG_MALLOC;
			return ((char *)ptr + ALLOC_HEADER_SIZE);
		}
		return (NULL);
	}
}

/*
 * Free a pinned host buffer.
 */
static void
chfs_bounce_free(void *ptr)
{
	int *flag;
	void *base;

	if (ptr == NULL)
		return;

	base = (char *)ptr - ALLOC_HEADER_SIZE;
	flag = (int *)base;

#ifdef CHFS_HAVE_CUDA
	if (*flag == ALLOC_FLAG_CUDA) {
		cudaFreeHost(base);
		return;
	}
#endif
	free(base);
}

/*
 * Internal initialization function for bounce buffer pool.
 * Called via pthread_once to ensure thread-safe initialization.
 */
static void
chfs_bounce_pool_init_internal(void)
{
	int i;

	for (i = 0; i < CHFS_GPU_BOUNCE_POOL_SIZE; i++) {
		chfs_bounce_pool.buffers[i] = NULL;
		chfs_bounce_pool.in_use[i] = 0;
	}
	chfs_bounce_pool.initialized = 1;
}

/*
 * Initialize the bounce buffer pool.
 * Called lazily on first use.
 */
static void
chfs_bounce_pool_init(void)
{
	pthread_once(&chfs_bounce_pool_once, chfs_bounce_pool_init_internal);
}

/*
 * Get a bounce buffer from the pool.
 * If no pooled buffer is available, allocate a new one.
 * Returns NULL on allocation failure.
 */
static void *
chfs_bounce_get(size_t size, int *pooled_idx)
{
	int i;
	void *buf;

	*pooled_idx = -1;

	pthread_mutex_lock(&chfs_bounce_pool.mutex);
	if (!chfs_bounce_pool.initialized)
		chfs_bounce_pool_init();

	/* Try to find a free pooled buffer of sufficient size */
	if (size <= chfs_bounce_pool.buf_size) {
		for (i = 0; i < CHFS_GPU_BOUNCE_POOL_SIZE; i++) {
			if (!chfs_bounce_pool.in_use[i]) {
				if (chfs_bounce_pool.buffers[i] == NULL) {
					chfs_bounce_pool.buffers[i] =
					    chfs_bounce_alloc(
					        chfs_bounce_pool.buf_size);
					if (chfs_bounce_pool.buffers[i] ==
					    NULL) {
						pthread_mutex_unlock(
						    &chfs_bounce_pool.mutex);
						return (NULL);
					}
				}
				chfs_bounce_pool.in_use[i] = 1;
				*pooled_idx = i;
				buf = chfs_bounce_pool.buffers[i];
				pthread_mutex_unlock(&chfs_bounce_pool.mutex);
				return (buf);
			}
		}
	}
	pthread_mutex_unlock(&chfs_bounce_pool.mutex);

	/* No pooled buffer available, allocate one directly */
	return (chfs_bounce_alloc(size));
}

/*
 * Release a bounce buffer back to the pool or free it.
 */
static void
chfs_bounce_put(void *buf, int pooled_idx)
{
	if (pooled_idx >= 0 && pooled_idx < CHFS_GPU_BOUNCE_POOL_SIZE) {
		pthread_mutex_lock(&chfs_bounce_pool.mutex);
		chfs_bounce_pool.in_use[pooled_idx] = 0;
		pthread_mutex_unlock(&chfs_bounce_pool.mutex);
	} else {
		chfs_bounce_free(buf);
	}
}

#define CHFS_PATH_INDEX_MAX_INT_SIZE 11

static char *
chfs_path_index_local(const char *path, int index, size_t *size)
{
	char *path_index;
	int path_len;

	if (path == NULL)
		return (NULL);
	path_len = strlen(path) + 1;
	path_index = malloc(path_len + CHFS_PATH_INDEX_MAX_INT_SIZE);
	if (path_index == NULL) {
		errno = ENOMEM;
		return (NULL);
	}
	strcpy(path_index, path);
	if (index == 0) {
		*size = path_len;
		return (path_index);
	}
	sprintf(path_index + path_len, "%d", index);
	*size = path_len + strlen(path_index + path_len) + 1;
	return (path_index);
}

#ifdef CHFS_HAVE_CUDA
static int
chfs_gpu_get_cuda_device(const chfs_gpu_io_opts_t *opts, const void *ptr,
	int *cuda_device_out)
{
	cudaError_t cerr;
	int dev = -1;

	if (opts != NULL && opts->cuda_device >= 0) {
		*cuda_device_out = opts->cuda_device;
		return (0);
	}

	if (ptr != NULL) {
		struct cudaPointerAttributes attr;
		cerr = cudaPointerGetAttributes(&attr, ptr);
		if (cerr == cudaSuccess) {
#if CUDART_VERSION >= 10000
			if (attr.type == cudaMemoryTypeDevice ||
			    attr.type == cudaMemoryTypeManaged) {
				*cuda_device_out = attr.device;
				return (0);
			}
#else
			if (attr.memoryType == cudaMemoryTypeDevice) {
				*cuda_device_out = attr.device;
				return (0);
			}
#endif
		}
	}

	cerr = cudaGetDevice(&dev);
	if (cerr != cudaSuccess) {
		log_error("chfs_gpu_get_cuda_device: cudaGetDevice failed (%d)",
		    (int)cerr);
		return (-1);
	}
	*cuda_device_out = dev;
	return (0);
}

static int
chfs_gpu_prepare_ipc_handle(const void *ptr, size_t size, int cuda_device,
	cudaIpcMemHandle_t *ipc_handle, size_t *ipc_offset)
{
	cudaError_t cerr;
	CUdeviceptr base = 0;
	size_t alloc_size = 0;
	int old_device = -1;
	int restore_device = 0;
	static const char diag[] = "chfs_gpu_prepare_ipc_handle";

	if (cuda_device >= 0) {
		cerr = cudaGetDevice(&old_device);
		if (cerr != cudaSuccess) {
			log_error("%s: cudaGetDevice failed (%d)", diag,
			    (int)cerr);
			return (-1);
		}
		if (old_device != cuda_device) {
			cerr = cudaSetDevice(cuda_device);
			if (cerr != cudaSuccess) {
				log_error("%s: cudaSetDevice(%d) failed (%d)",
				    diag, cuda_device, (int)cerr);
				return (-1);
			}
			restore_device = 1;
		}
	}

	{
		CUresult rc;

		rc = cuMemGetAddressRange(&base, &alloc_size, (CUdeviceptr)ptr);
		if (rc != CUDA_SUCCESS || base == 0) {
			log_debug("%s: cuMemGetAddressRange failed (%d)", diag,
			    (int)rc);
			goto restore_device;
		}
	}

	*ipc_offset = (size_t)((uintptr_t)ptr - (uintptr_t)base);
	if (*ipc_offset + size > alloc_size) {
		log_debug("%s: ipc_offset out of range (offset=%zu size=%zu "
		    "alloc=%zu)", diag, *ipc_offset, size, alloc_size);
		goto restore_device;
	}

	cerr = cudaIpcGetMemHandle(ipc_handle, (void *)(uintptr_t)base);
	if (cerr != cudaSuccess) {
		log_debug("%s: cudaIpcGetMemHandle failed (%d)", diag,
		    (int)cerr);
		goto restore_device;
	}

	if (restore_device) {
		cerr = cudaSetDevice(old_device);
		if (cerr != cudaSuccess)
			log_error("%s: cudaSetDevice(%d) restore failed (%d)",
			    diag, old_device, (int)cerr);
	}
	return (0);

restore_device:
	if (restore_device) {
		cerr = cudaSetDevice(old_device);
		if (cerr != cudaSuccess)
			log_error("%s: cudaSetDevice(%d) restore failed (%d)",
			    diag, old_device, (int)cerr);
	}
	return (-1);
}
#endif /* CHFS_HAVE_CUDA */

#ifdef CHFS_HAVE_CUDA
static chfs_gpu_path_t
chfs_path_from_server(int path_used)
{
	switch (path_used) {
	case CHFS_GPU_PATH_LOCAL_GDS:
		return (CHFS_PATH_LOCAL_GDS);
	case CHFS_GPU_PATH_LOCAL_PMEM:
		return (CHFS_PATH_LOCAL_PMEM_MEMCPY);
	case CHFS_GPU_PATH_BOUNCE:
	default:
		return (CHFS_PATH_BOUNCE);
	}
}
#endif /* CHFS_HAVE_CUDA */

/*
 * Copy data between host and GPU memory.
 * Uses async copy if stream is provided, otherwise sync.
 * Returns 0 on success, -1 on error.
 */
static int
chfs_gpu_memcpy(void *dst, const void *src, size_t size,
    int to_gpu, void *stream, int cuda_device)
{
#ifdef CHFS_HAVE_CUDA
	cudaError_t err;
	enum cudaMemcpyKind kind;
	int old_device = -1;
	int restore_device = 0;
	int ret = 0;

	/* Set the CUDA device if specified */
	if (cuda_device >= 0) {
		err = cudaGetDevice(&old_device);
		if (err != cudaSuccess) {
			log_error("chfs_gpu_memcpy: cudaGetDevice failed (%d)",
			    (int)err);
			errno = EIO;
			return (-1);
		}
		err = cudaSetDevice(cuda_device);
		if (err != cudaSuccess) {
			log_error("chfs_gpu_memcpy: cudaSetDevice(%d) "
			    "failed (%d)", cuda_device, (int)err);
			errno = EIO;
			return (-1);
		}
		restore_device = 1;
	}

	kind = to_gpu ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;

	if (stream != NULL) {
		err = cudaMemcpyAsync(dst, src, size, kind,
		    (cudaStream_t)stream);
	} else {
		err = cudaMemcpy(dst, src, size, kind);
	}

	if (err != cudaSuccess) {
		log_error("chfs_gpu_memcpy: cudaMemcpy%s failed (%d)",
		    stream ? "Async" : "", (int)err);
		errno = EIO;
		ret = -1;
		goto restore;
	}

restore:
	if (restore_device) {
		err = cudaSetDevice(old_device);
		if (err != cudaSuccess) {
			log_error("chfs_gpu_memcpy: cudaSetDevice(%d) "
			    "restore failed (%d)", old_device, (int)err);
			errno = EIO;
			return (-1);
		}
	}
	return (ret);
#else
	(void)dst;
	(void)src;
	(void)size;
	(void)to_gpu;
	(void)stream;
	(void)cuda_device;
	errno = ENOSYS;
	return (-1);
#endif
}

static chfs_gpu_io_policy_t
parse_policy(const char *str)
{
	if (IS_NULL_STRING(str))
		return (CHFS_GPU_IO_POLICY_AUTO);
	if (strcasecmp(str, "auto") == 0)
		return (CHFS_GPU_IO_POLICY_AUTO);
	if (strcasecmp(str, "gds") == 0)
		return (CHFS_GPU_IO_POLICY_GDS);
	if (strcasecmp(str, "rdma") == 0)
		return (CHFS_GPU_IO_POLICY_RDMA);
	if (strcasecmp(str, "bounce") == 0)
		return (CHFS_GPU_IO_POLICY_BOUNCE);
	return (CHFS_GPU_IO_POLICY_AUTO);
}

static const char *
policy_to_string(chfs_gpu_io_policy_t policy)
{
	switch (policy) {
	case CHFS_GPU_IO_POLICY_AUTO:
		return ("auto");
	case CHFS_GPU_IO_POLICY_GDS:
		return ("gds");
	case CHFS_GPU_IO_POLICY_RDMA:
		return ("rdma");
	case CHFS_GPU_IO_POLICY_BOUNCE:
		return ("bounce");
	default:
		return ("unknown");
	}
}

static const char *
path_to_string(chfs_gpu_path_t path)
{
	switch (path) {
	case CHFS_PATH_LOCAL_GDS:
		return ("local_gds");
	case CHFS_PATH_REMOTE_RDMA:
		return ("remote_rdma");
	case CHFS_PATH_LOCAL_PMEM_MEMCPY:
		return ("local_pmem_memcpy");
	case CHFS_PATH_BOUNCE:
		return ("bounce");
	default:
		return ("unknown");
	}
}

/* Thread-safe initialization using pthread_once */
static pthread_once_t chfs_gpu_init_once = PTHREAD_ONCE_INIT;

static void
chfs_gpu_init_internal(void);

static const char *
fallback_reason_to_string(chfs_gpu_fallback_reason_t reason)
{
	switch (reason) {
	case CHFS_FALLBACK_NONE:
		return ("none");
	case CHFS_FALLBACK_NO_CUDA:
		return ("no_cuda");
	case CHFS_FALLBACK_NO_CUFILE:
		return ("no_cufile");
	case CHFS_FALLBACK_NOT_LOCAL:
		return ("not_local");
	case CHFS_FALLBACK_NOT_POSIX_BACKEND:
		return ("not_posix_backend");
	case CHFS_FALLBACK_ALIGN:
		return ("alignment");
	case CHFS_FALLBACK_GPU_RDMA_UNSUPPORTED:
		return ("gpu_rdma_unsupported");
	default:
		return ("unknown");
	}
}

/*
 * Internal initialization function, called via pthread_once.
 */
static void
chfs_gpu_init_internal(void)
{
	char *val;
	static const char diag[] = "chfs_gpu_init";

	/* CHFS_GPU_IO: enable/disable GPU I/O (0 or 1) */
	val = getenv(CHFS_GPU_IO_ENV);
	if (!IS_NULL_STRING(val)) {
		chfs_gpu_config.enabled = atoi(val);
		log_info("%s: %s=%d", diag, CHFS_GPU_IO_ENV,
		    chfs_gpu_config.enabled);
	}

	/* CHFS_GPU_IO_POLICY: auto, gds, rdma, bounce */
	val = getenv(CHFS_GPU_IO_POLICY_ENV);
	if (!IS_NULL_STRING(val)) {
		chfs_gpu_config.policy = parse_policy(val);
		log_info("%s: %s=%s", diag, CHFS_GPU_IO_POLICY_ENV,
		    policy_to_string(chfs_gpu_config.policy));
	}

	/* CHFS_GPU_REQUIRE_ODIRECT: require O_DIRECT for GDS (0 or 1) */
	val = getenv(CHFS_GPU_REQUIRE_ODIRECT_ENV);
	if (!IS_NULL_STRING(val)) {
		chfs_gpu_config.require_odirect = atoi(val);
		log_info("%s: %s=%d", diag, CHFS_GPU_REQUIRE_ODIRECT_ENV,
		    chfs_gpu_config.require_odirect);
	}

	/* CHFS_GPU_ALIGN: alignment requirement in bytes */
	val = getenv(CHFS_GPU_ALIGN_ENV);
	if (!IS_NULL_STRING(val)) {
		chfs_gpu_config.align = (size_t)atol(val);
		if (chfs_gpu_config.align == 0)
			chfs_gpu_config.align = CHFS_GPU_DEFAULT_ALIGN;
		log_info("%s: %s=%zu", diag, CHFS_GPU_ALIGN_ENV,
		    chfs_gpu_config.align);
	}

	/* CHFS_GPU_STATS: enable statistics collection (0 or 1) */
	val = getenv(CHFS_GPU_STATS_ENV);
	if (!IS_NULL_STRING(val)) {
		chfs_gpu_config.stats_enabled = atoi(val);
		log_info("%s: %s=%d", diag, CHFS_GPU_STATS_ENV,
		    chfs_gpu_config.stats_enabled);
	}

	/* CHFS_GPU_LOG_LEVEL: debug log level (0-5) */
	val = getenv(CHFS_GPU_LOG_LEVEL_ENV);
	if (!IS_NULL_STRING(val)) {
		chfs_gpu_config.log_level = atoi(val);
		log_info("%s: %s=%d", diag, CHFS_GPU_LOG_LEVEL_ENV,
		    chfs_gpu_config.log_level);
	}

	memset(&chfs_gpu_stats, 0, sizeof(chfs_gpu_stats));
	chfs_gpu_config.initialized = 1;

	log_info("%s: GPU I/O %s, policy=%s, odirect=%d, align=%zu, stats=%d",
	    diag,
	    chfs_gpu_config.enabled ? "enabled" : "disabled",
	    policy_to_string(chfs_gpu_config.policy),
	    chfs_gpu_config.require_odirect,
	    chfs_gpu_config.align,
	    chfs_gpu_config.stats_enabled);
}

/*
 * Initialize GPU I/O subsystem from environment variables.
 * Thread-safe via pthread_once.
 */
void
chfs_gpu_init(void)
{
	pthread_once(&chfs_gpu_init_once, chfs_gpu_init_internal);
}

static int
chfs_gpu_mem_type_valid(chfs_mem_type_t mem_type)
{
	switch (mem_type) {
	case CHFS_MEM_HOST:
	case CHFS_MEM_CUDA_DEVICE:
	case CHFS_MEM_CUDA_MANAGED:
		return (1);
	default:
		return (0);
	}
}

int
chfs_gpu_get_caps(chfs_gpu_caps_t *caps)
{
	if (caps == NULL) {
		errno = EINVAL;
		return (-1);
	}
	memset(caps, 0, sizeof(*caps));
#ifdef CHFS_HAVE_CUDA
	caps->have_cuda = 1;
#endif
#ifdef CHFS_HAVE_CUFILE
	caps->have_cufile = 1;
#endif
#ifdef CHFS_HAVE_GPU_RDMA
	caps->have_gpu_rdma = 1;
#endif
	return (0);
}

int
chfs_gpu_get_stats(chfs_gpu_stats_t *stats)
{
	if (stats == NULL) {
		errno = EINVAL;
		return (-1);
	}
	if (!chfs_gpu_config.stats_enabled) {
		stats->bytes_local_gds = 0;
		stats->bytes_remote_rdma = 0;
		stats->bytes_local_pmem_memcpy = 0;
		stats->bytes_bounce = 0;
		stats->fallback_no_cuda = 0;
		stats->fallback_no_cufile = 0;
		stats->fallback_not_local = 0;
		stats->fallback_not_posix_backend = 0;
		stats->fallback_align = 0;
		stats->fallback_gpu_rdma_unsupported = 0;
		return (0);
	}
	stats->bytes_local_gds = __atomic_load_n(
	    &chfs_gpu_stats.bytes_local_gds, __ATOMIC_RELAXED);
	stats->bytes_remote_rdma = __atomic_load_n(
	    &chfs_gpu_stats.bytes_remote_rdma, __ATOMIC_RELAXED);
	stats->bytes_local_pmem_memcpy = __atomic_load_n(
	    &chfs_gpu_stats.bytes_local_pmem_memcpy, __ATOMIC_RELAXED);
	stats->bytes_bounce = __atomic_load_n(
	    &chfs_gpu_stats.bytes_bounce, __ATOMIC_RELAXED);
	stats->fallback_no_cuda = __atomic_load_n(
	    &chfs_gpu_stats.fallback_no_cuda, __ATOMIC_RELAXED);
	stats->fallback_no_cufile = __atomic_load_n(
	    &chfs_gpu_stats.fallback_no_cufile, __ATOMIC_RELAXED);
	stats->fallback_not_local = __atomic_load_n(
	    &chfs_gpu_stats.fallback_not_local, __ATOMIC_RELAXED);
	stats->fallback_not_posix_backend = __atomic_load_n(
	    &chfs_gpu_stats.fallback_not_posix_backend, __ATOMIC_RELAXED);
	stats->fallback_align = __atomic_load_n(
	    &chfs_gpu_stats.fallback_align, __ATOMIC_RELAXED);
	stats->fallback_gpu_rdma_unsupported = __atomic_load_n(
	    &chfs_gpu_stats.fallback_gpu_rdma_unsupported, __ATOMIC_RELAXED);
	return (0);
}

void
chfs_gpu_reset_stats(void)
{
	__atomic_store_n(&chfs_gpu_stats.bytes_local_gds, 0,
	    __ATOMIC_RELAXED);
	__atomic_store_n(&chfs_gpu_stats.bytes_remote_rdma, 0,
	    __ATOMIC_RELAXED);
	__atomic_store_n(&chfs_gpu_stats.bytes_local_pmem_memcpy, 0,
	    __ATOMIC_RELAXED);
	__atomic_store_n(&chfs_gpu_stats.bytes_bounce, 0,
	    __ATOMIC_RELAXED);
	__atomic_store_n(&chfs_gpu_stats.fallback_no_cuda, 0,
	    __ATOMIC_RELAXED);
	__atomic_store_n(&chfs_gpu_stats.fallback_no_cufile, 0,
	    __ATOMIC_RELAXED);
	__atomic_store_n(&chfs_gpu_stats.fallback_not_local, 0,
	    __ATOMIC_RELAXED);
	__atomic_store_n(&chfs_gpu_stats.fallback_not_posix_backend, 0,
	    __ATOMIC_RELAXED);
	__atomic_store_n(&chfs_gpu_stats.fallback_align, 0,
	    __ATOMIC_RELAXED);
	__atomic_store_n(&chfs_gpu_stats.fallback_gpu_rdma_unsupported, 0,
	    __ATOMIC_RELAXED);
}

static void
chfs_gpu_record_fallback(chfs_gpu_fallback_reason_t reason)
{
	if (!chfs_gpu_config.stats_enabled)
		return;

	/* Use atomic operations for thread-safe stats updates */
	switch (reason) {
	case CHFS_FALLBACK_NO_CUDA:
		__atomic_fetch_add(&chfs_gpu_stats.fallback_no_cuda, 1,
		    __ATOMIC_RELAXED);
		break;
	case CHFS_FALLBACK_NO_CUFILE:
		__atomic_fetch_add(&chfs_gpu_stats.fallback_no_cufile, 1,
		    __ATOMIC_RELAXED);
		break;
	case CHFS_FALLBACK_NOT_LOCAL:
		__atomic_fetch_add(&chfs_gpu_stats.fallback_not_local, 1,
		    __ATOMIC_RELAXED);
		break;
	case CHFS_FALLBACK_NOT_POSIX_BACKEND:
		__atomic_fetch_add(&chfs_gpu_stats.fallback_not_posix_backend,
		    1, __ATOMIC_RELAXED);
		break;
	case CHFS_FALLBACK_ALIGN:
		__atomic_fetch_add(&chfs_gpu_stats.fallback_align, 1,
		    __ATOMIC_RELAXED);
		break;
	case CHFS_FALLBACK_GPU_RDMA_UNSUPPORTED:
		__atomic_fetch_add(&chfs_gpu_stats.fallback_gpu_rdma_unsupported,
		    1, __ATOMIC_RELAXED);
		break;
	default:
		break;
	}
}

/*
 * Get server backend capabilities (backend type and GPU caps)
 * Results are cached to avoid repeated RPC calls
 */
static int
chfs_gpu_get_server_caps(const char *server, uint32_t *backend_type_out,
    uint32_t *gpu_caps_out)
{
	hg_return_t hret;
	int err;
	int i, empty_slot = -1;
	uint32_t backend_type = CHFS_BACKEND_TYPE_POSIX;
	uint32_t gpu_caps = 0;

	if (server == NULL) {
		*backend_type_out = CHFS_BACKEND_TYPE_POSIX;
		*gpu_caps_out = 0;
		return (0);
	}

	/* Initialize cache if needed */
	pthread_mutex_lock(&server_caps_cache.mutex);
	if (!server_caps_cache.initialized) {
		for (i = 0; i < MAX_SERVER_CACHE; i++) {
			server_caps_cache.entries[i].server = NULL;
			server_caps_cache.entries[i].valid = 0;
		}
		server_caps_cache.initialized = 1;
	}

	/* Check cache */
	for (i = 0; i < MAX_SERVER_CACHE; i++) {
		if (server_caps_cache.entries[i].valid &&
		    server_caps_cache.entries[i].server != NULL &&
		    strcmp(server_caps_cache.entries[i].server, server) == 0) {
			*backend_type_out =
			    server_caps_cache.entries[i].backend_type;
			*gpu_caps_out = server_caps_cache.entries[i].gpu_caps;
			pthread_mutex_unlock(&server_caps_cache.mutex);
			return (0);
		}
		if (!server_caps_cache.entries[i].valid && empty_slot < 0)
			empty_slot = i;
	}
	pthread_mutex_unlock(&server_caps_cache.mutex);

	/* Not in cache, fetch from server */
	hret = fs_rpc_get_backend_caps(server, &backend_type, &gpu_caps, &err);
	if (hret != HG_SUCCESS || err != 0) {
		log_debug("chfs_gpu_get_server_caps: RPC failed for %s, "
		    "assuming POSIX backend", server);
		backend_type = CHFS_BACKEND_TYPE_POSIX;
		gpu_caps = 0;
	}

	/* Store in cache */
	pthread_mutex_lock(&server_caps_cache.mutex);
	if (empty_slot >= 0) {
		char *dup = strdup(server);
		if (dup != NULL) {
			if (server_caps_cache.entries[empty_slot].server != NULL)
				free(server_caps_cache.entries[empty_slot].server);
			server_caps_cache.entries[empty_slot].server = dup;
			server_caps_cache.entries[empty_slot].backend_type =
			    backend_type;
			server_caps_cache.entries[empty_slot].gpu_caps = gpu_caps;
			server_caps_cache.entries[empty_slot].valid = 1;
		}
	}
	pthread_mutex_unlock(&server_caps_cache.mutex);

	*backend_type_out = backend_type;
	*gpu_caps_out = gpu_caps;
	return (0);
}

static void
chfs_gpu_record_bytes(chfs_gpu_path_t path, size_t bytes)
{
	if (!chfs_gpu_config.stats_enabled)
		return;

	/* Use atomic operations for thread-safe stats updates */
	switch (path) {
	case CHFS_PATH_LOCAL_GDS:
		__atomic_fetch_add(&chfs_gpu_stats.bytes_local_gds, bytes,
		    __ATOMIC_RELAXED);
		break;
	case CHFS_PATH_REMOTE_RDMA:
		__atomic_fetch_add(&chfs_gpu_stats.bytes_remote_rdma, bytes,
		    __ATOMIC_RELAXED);
		break;
	case CHFS_PATH_LOCAL_PMEM_MEMCPY:
		__atomic_fetch_add(&chfs_gpu_stats.bytes_local_pmem_memcpy,
		    bytes, __ATOMIC_RELAXED);
		break;
	case CHFS_PATH_BOUNCE:
		__atomic_fetch_add(&chfs_gpu_stats.bytes_bounce, bytes,
		    __ATOMIC_RELAXED);
		break;
	default:
		break;
	}
}

/*
 * Internal path selection function.
 * Selects the optimal I/O path based on capabilities, policy, and context.
 *
 * Parameters:
 *   caps        - GPU capabilities structure
 *   opts        - GPU I/O options (policy, alignment, etc.)
 *   mem_type    - Memory type of the buffer
 *   size        - Size of the I/O operation
 *   offset      - Offset for the I/O operation
 *   is_local    - Non-zero if the file is on a local server
 *   server      - Server address (for capability lookup), NULL for local
 *   fallback_reason - Output: reason if fallback to bounce buffer
 *
 * Returns:
 *   Selected I/O path (chfs_gpu_path_t)
 */
static chfs_gpu_path_t
chfs_gpu_select_path(const chfs_gpu_caps_t *caps,
    const chfs_gpu_io_opts_t *opts,
    chfs_mem_type_t mem_type,
    size_t size,
    off_t offset,
    int is_local,
    const char *server,
    chfs_gpu_fallback_reason_t *fallback_reason)
{
	chfs_gpu_io_policy_t policy;
	size_t align;
	int require_odirect;
	uint32_t backend_type = CHFS_BACKEND_TYPE_POSIX;
	uint32_t server_gpu_caps = 0;
	int is_posix = 1;
	static const char diag[] = "chfs_gpu_select_path";

	*fallback_reason = CHFS_FALLBACK_NONE;

	/* Get server backend capabilities if available */
	if (is_local && server != NULL) {
		chfs_gpu_get_server_caps(server, &backend_type, &server_gpu_caps);
		is_posix = (backend_type == CHFS_BACKEND_TYPE_POSIX);
		log_debug("%s: server=%s backend_type=%u is_posix=%d",
		    diag, server, backend_type, is_posix);
	}

	/* Host memory always uses bounce path (standard CHFS path) */
	if (mem_type == CHFS_MEM_HOST) {
		log_debug("%s: host memory, using bounce path", diag);
		return (CHFS_PATH_BOUNCE);
	}

	/* Determine effective policy and alignment */
	if (opts != NULL) {
		policy = opts->policy;
		align = opts->align > 0 ? opts->align : chfs_gpu_config.align;
		require_odirect = opts->require_odirect ||
		    chfs_gpu_config.require_odirect;
	} else {
		policy = chfs_gpu_config.policy;
		align = chfs_gpu_config.align;
		require_odirect = chfs_gpu_config.require_odirect;
	}

	/* Check CUDA availability */
	if (!caps->have_cuda) {
		*fallback_reason = CHFS_FALLBACK_NO_CUDA;
		log_debug("%s: no CUDA support, fallback to bounce", diag);
		return (CHFS_PATH_BOUNCE);
	}

	/* Check alignment requirements */
	if (align > 0) {
		if (((uintptr_t)offset % align) != 0 ||
		    (size % align) != 0) {
			*fallback_reason = CHFS_FALLBACK_ALIGN;
			log_debug("%s: alignment mismatch (offset=%ld, "
			    "size=%zu, align=%zu), fallback to bounce",
			    diag, (long)offset, size, align);
			return (CHFS_PATH_BOUNCE);
		}
	}

	/* Policy-based path selection */
	switch (policy) {
	case CHFS_GPU_IO_POLICY_GDS:
		/* GDS requires cuFile and local POSIX backend */
		if (!caps->have_cufile) {
			*fallback_reason = CHFS_FALLBACK_NO_CUFILE;
			log_debug("%s: GDS policy but no cuFile, "
			    "fallback to bounce", diag);
			return (CHFS_PATH_BOUNCE);
		}
		if (!is_local) {
			*fallback_reason = CHFS_FALLBACK_NOT_LOCAL;
			log_debug("%s: GDS policy but not local, "
			    "fallback to bounce", diag);
			return (CHFS_PATH_BOUNCE);
		}
		if (!is_posix) {
			*fallback_reason = CHFS_FALLBACK_NOT_POSIX_BACKEND;
			log_debug("%s: GDS policy but not POSIX backend, "
			    "fallback to bounce", diag);
			return (CHFS_PATH_BOUNCE);
		}
		log_debug("%s: selected LOCAL_GDS path", diag);
		return (CHFS_PATH_LOCAL_GDS);

	case CHFS_GPU_IO_POLICY_RDMA:
		/* RDMA requires GPU RDMA support and remote target */
		if (!caps->have_gpu_rdma) {
			*fallback_reason = CHFS_FALLBACK_GPU_RDMA_UNSUPPORTED;
			log_debug("%s: RDMA policy but no GPU RDMA support, "
			    "fallback to bounce", diag);
			return (CHFS_PATH_BOUNCE);
		}
		if (is_local) {
			/* Local access with RDMA policy - use pmem memcpy */
			log_debug("%s: RDMA policy but local, "
			    "using LOCAL_PMEM_MEMCPY", diag);
			return (CHFS_PATH_LOCAL_PMEM_MEMCPY);
		}
		log_debug("%s: selected REMOTE_RDMA path", diag);
		return (CHFS_PATH_REMOTE_RDMA);

	case CHFS_GPU_IO_POLICY_BOUNCE:
		log_debug("%s: bounce policy selected", diag);
		return (CHFS_PATH_BOUNCE);

	case CHFS_GPU_IO_POLICY_AUTO:
	default:
		/* AUTO: try best available path */
		if (is_local && is_posix && caps->have_cufile) {
			log_debug("%s: auto selected LOCAL_GDS", diag);
			return (CHFS_PATH_LOCAL_GDS);
		}
		if (!is_local && caps->have_gpu_rdma) {
#ifdef CHFS_HAVE_GPU_RDMA
			if (fs_rpc_gpu_rdma_available()) {
				log_debug("%s: auto selected REMOTE_RDMA", diag);
				return (CHFS_PATH_REMOTE_RDMA);
			}
#else
			log_debug("%s: auto selected REMOTE_RDMA", diag);
			return (CHFS_PATH_REMOTE_RDMA);
#endif
		}
		if (is_local) {
			log_debug("%s: auto selected LOCAL_PMEM_MEMCPY", diag);
			return (CHFS_PATH_LOCAL_PMEM_MEMCPY);
		}
		log_debug("%s: auto fallback to bounce", diag);
		return (CHFS_PATH_BOUNCE);
	}
}

static ssize_t
chfs_pread_buf_host(int fd, void *buf, size_t size, off_t offset)
{
	return (chfs_pread(fd, buf, size, offset));
}

static ssize_t
chfs_pwrite_buf_host(int fd, const void *buf, size_t size, off_t offset)
{
	return (chfs_pwrite(fd, buf, size, offset));
}

/*
 * Bounce buffer read: read from file into host buffer, then copy to GPU.
 * Handles partial I/O by looping until all bytes are transferred or error.
 *
 * Parameters:
 *   fd     - file descriptor
 *   dptr   - GPU memory pointer (destination)
 *   size   - total bytes to read
 *   offset - file offset
 *   stream - CUDA stream for async copy (NULL for sync)
 *   opts   - GPU I/O options (including cuda_device)
 *
 * Returns:
 *   Total bytes read on success, -1 on error.
 */
static ssize_t
chfs_pread_bounce(int fd, void *dptr, size_t size, off_t offset, void *stream,
    const chfs_gpu_io_opts_t *opts)
{
	void *bounce_buf;
	int pooled_idx;
	size_t bounce_size;
	size_t remaining, chunk;
	ssize_t bytes_read, total_read = 0;
	char *gpu_ptr = (char *)dptr;
	int cuda_device;
	static const char diag[] = "chfs_pread_bounce";

	/* Get CUDA device ID from opts or use default */
	cuda_device = (opts != NULL && opts->cuda_device >= 0) ?
	    opts->cuda_device : -1;

	/* Determine bounce buffer size */
	bounce_size = chfs_bounce_pool.buf_size;
	if (bounce_size == 0)
		bounce_size = CHFS_GPU_DEFAULT_BOUNCE_SIZE;

	/* Get a bounce buffer */
	bounce_buf = chfs_bounce_get(bounce_size, &pooled_idx);
	if (bounce_buf == NULL) {
		log_error("%s: failed to allocate bounce buffer", diag);
		errno = ENOMEM;
		return (-1);
	}

	remaining = size;
	while (remaining > 0) {
		chunk = (remaining < bounce_size) ? remaining : bounce_size;

		/* Read from file into bounce buffer */
		bytes_read = chfs_pread(fd, bounce_buf, chunk,
		    offset + total_read);
		if (bytes_read < 0) {
			log_error("%s: chfs_pread failed at offset %ld",
			    diag, (long)(offset + total_read));
			chfs_bounce_put(bounce_buf, pooled_idx);
			return (-1);
		}
		if (bytes_read == 0) {
			/* EOF reached */
			break;
		}

		/* Copy from bounce buffer to GPU */
		if (chfs_gpu_memcpy(gpu_ptr + total_read, bounce_buf,
		    bytes_read, 1, stream, cuda_device) < 0) {
			log_error("%s: GPU memcpy failed", diag);
			chfs_bounce_put(bounce_buf, pooled_idx);
			return (-1);
		}

		/* Synchronize stream if async copy was used */
#ifdef CHFS_HAVE_CUDA
		if (stream != NULL) {
			cudaError_t err;
			err = cudaStreamSynchronize((cudaStream_t)stream);
			if (err != cudaSuccess) {
				log_error("%s: cudaStreamSynchronize failed (%d)",
				    diag, (int)err);
				chfs_bounce_put(bounce_buf, pooled_idx);
				errno = EIO;
				return (-1);
			}
		}
#endif

		total_read += bytes_read;
		remaining -= bytes_read;

		/* Partial read from file - don't continue */
		if ((size_t)bytes_read < chunk)
			break;
	}

	chfs_bounce_put(bounce_buf, pooled_idx);
	log_debug("%s: fd=%d size=%zu offset=%ld total_read=%zd",
	    diag, fd, size, (long)offset, total_read);
	return (total_read);
}

/*
 * Bounce buffer write: copy from GPU to host buffer, then write to file.
 * Handles partial I/O by looping until all bytes are transferred or error.
 *
 * Parameters:
 *   fd     - file descriptor
 *   sptr   - GPU memory pointer (source)
 *   size   - total bytes to write
 *   offset - file offset
 *   stream - CUDA stream for async copy (NULL for sync)
 *   opts   - GPU I/O options (including cuda_device)
 *
 * Returns:
 *   Total bytes written on success, -1 on error.
 */
static ssize_t
chfs_pwrite_bounce(int fd, const void *sptr, size_t size, off_t offset,
    void *stream, const chfs_gpu_io_opts_t *opts)
{
	void *bounce_buf;
	int pooled_idx;
	size_t bounce_size;
	size_t remaining, chunk;
	ssize_t bytes_written, total_written = 0;
	const char *gpu_ptr = (const char *)sptr;
	int cuda_device;
	static const char diag[] = "chfs_pwrite_bounce";

	/* Get CUDA device ID from opts or use default */
	cuda_device = (opts != NULL && opts->cuda_device >= 0) ?
	    opts->cuda_device : -1;

	/* Determine bounce buffer size */
	bounce_size = chfs_bounce_pool.buf_size;
	if (bounce_size == 0)
		bounce_size = CHFS_GPU_DEFAULT_BOUNCE_SIZE;

	/* Get a bounce buffer */
	bounce_buf = chfs_bounce_get(bounce_size, &pooled_idx);
	if (bounce_buf == NULL) {
		log_error("%s: failed to allocate bounce buffer", diag);
		errno = ENOMEM;
		return (-1);
	}

	remaining = size;
	while (remaining > 0) {
		chunk = (remaining < bounce_size) ? remaining : bounce_size;

		/* Copy from GPU to bounce buffer */
		if (chfs_gpu_memcpy(bounce_buf, gpu_ptr + total_written,
		    chunk, 0, stream, cuda_device) < 0) {
			log_error("%s: GPU memcpy failed", diag);
			chfs_bounce_put(bounce_buf, pooled_idx);
			return (-1);
		}

		/* Synchronize stream if async copy was used */
#ifdef CHFS_HAVE_CUDA
		if (stream != NULL) {
			cudaError_t err;
			err = cudaStreamSynchronize((cudaStream_t)stream);
			if (err != cudaSuccess) {
				log_error("%s: cudaStreamSynchronize failed (%d)",
				    diag, (int)err);
				chfs_bounce_put(bounce_buf, pooled_idx);
				errno = EIO;
				return (-1);
			}
		}
#endif

		/* Write from bounce buffer to file */
		bytes_written = chfs_pwrite(fd, bounce_buf, chunk,
		    offset + total_written);
		if (bytes_written < 0) {
			log_error("%s: chfs_pwrite failed at offset %ld",
			    diag, (long)(offset + total_written));
			chfs_bounce_put(bounce_buf, pooled_idx);
			return (-1);
		}

		total_written += bytes_written;
		remaining -= bytes_written;

		/* Partial write - don't continue */
		if ((size_t)bytes_written < chunk)
			break;
	}

	chfs_bounce_put(bounce_buf, pooled_idx);
	log_debug("%s: fd=%d size=%zu offset=%ld total_written=%zd",
	    diag, fd, size, (long)offset, total_written);
	return (total_written);
}

static int
chfs_gpu_fd_context(int fd, char **path_out, int *chunk_size_out,
	uint32_t *emode_out)
{
	mode_t mode;
	int cache_flags;

	if (chfs_fd_info(fd, path_out, chunk_size_out, &mode,
	    &cache_flags) < 0)
		return (-1);

	if (emode_out != NULL)
		*emode_out = MODE_FLAGS(mode, cache_flags);
	return (0);
}

ssize_t
chfs_pread_buf(int fd, chfs_buf_t dst, size_t size, off_t offset,
	const chfs_gpu_io_opts_t *opts)
{
	chfs_gpu_caps_t caps;
	ssize_t ret;
	int enable_stats;
	static const char diag[] = "chfs_pread_buf";

	if (!chfs_gpu_mem_type_valid(dst.mem_type)) {
		errno = EINVAL;
		return (-1);
	}
	if (size == 0)
		return (0);
	if (dst.ptr == NULL) {
		errno = EINVAL;
		return (-1);
	}

	/* Initialize if needed */
	if (!chfs_gpu_config.initialized)
		chfs_gpu_init();

	enable_stats = (opts != NULL && opts->enable_stats) ||
	    chfs_gpu_config.stats_enabled;

	if (dst.mem_type == CHFS_MEM_HOST) {
		ret = chfs_pread_buf_host(fd, dst.ptr, size, offset);
		if (ret > 0 && enable_stats)
			chfs_gpu_record_bytes(CHFS_PATH_BOUNCE, ret);
		return (ret);
	}

	/* Check if GPU I/O is enabled */
	if (!chfs_gpu_config.enabled) {
		log_debug("%s: GPU I/O disabled, using bounce buffer", diag);
		ret = chfs_pread_bounce(fd, dst.ptr, size, offset, NULL, opts);
		if (ret > 0 && enable_stats)
			chfs_gpu_record_bytes(CHFS_PATH_BOUNCE, ret);
		return (ret);
	}

	/* Get capabilities */
	chfs_gpu_get_caps(&caps);

	/* Get file context */
	{
		char *base_path = NULL;
		char *local_server = NULL;
		size_t remaining = size;
		ssize_t total_read = 0;
		off_t cur_offset = offset;
		int chunk_size = 0;
		chfs_gpu_path_t selected_path;
		int is_local;
		int index, local_pos;
		size_t chunk;

#ifdef CHFS_HAVE_CUDA
		int ipc_state = 0;
		size_t ipc_base_offset = 0;
		cudaIpcMemHandle_t ipc_handle;
		int cuda_device = -1;
#endif

		if (chfs_gpu_fd_context(fd, &base_path, &chunk_size, NULL) < 0)
			return (-1);
		if (chunk_size <= 0) {
			free(base_path);
			errno = EINVAL;
			return (-1);
		}

		local_server = ring_list_get_local_server();
#ifdef CHFS_HAVE_CUDA
		if (dst.mem_type != CHFS_MEM_HOST) {
			if (chfs_gpu_get_cuda_device(opts, dst.ptr,
			    &cuda_device) < 0)
				cuda_device = -1;
		}
#endif

		while (remaining > 0) {
			size_t key_size;
			char *key;
			char *target;
			ssize_t chunk_read = -1;
			chfs_gpu_fallback_reason_t reason;

			index = (int)(cur_offset / chunk_size);
			local_pos = (int)(cur_offset % chunk_size);
			chunk = (size_t)(chunk_size - local_pos);
			if (chunk > remaining)
				chunk = remaining;

			key = chfs_path_index_local(base_path, index, &key_size);
			if (key == NULL) {
				ret = -1;
				goto out;
			}

			target = ring_list_lookup(key, key_size);
			if (target == NULL) {
				free(key);
				errno = ENOTCONN;
				ret = -1;
				goto out;
			}

			is_local = (local_server != NULL &&
			    strcmp(target, local_server) == 0);

			selected_path = chfs_gpu_select_path(&caps, opts,
			    dst.mem_type, chunk, cur_offset, is_local, target,
			    &reason);

			if (reason != CHFS_FALLBACK_NONE) {
				log_debug("%s: fallback reason=%s", diag,
				    fallback_reason_to_string(reason));
				if (enable_stats)
					chfs_gpu_record_fallback(reason);
			}

			/* Check if a specific policy was requested but couldn't be fulfilled */
			if (opts != NULL && opts->policy != CHFS_GPU_IO_POLICY_AUTO &&
			    opts->policy != CHFS_GPU_IO_POLICY_BOUNCE &&
			    reason != CHFS_FALLBACK_NONE && opts->allow_fallback == 0) {
				log_error("%s: requested policy cannot be fulfilled and "
				    "allow_fallback is disabled (reason=%s)", diag,
				    fallback_reason_to_string(reason));
				free(target);
				free(key);
				errno = ENOTSUP;
				ret = -1;
				goto out;
			}

			switch (selected_path) {
			case CHFS_PATH_LOCAL_GDS:
#ifdef CHFS_HAVE_CUDA
				if (ipc_state == 0) {
					if (cuda_device < 0 ||
					    chfs_gpu_prepare_ipc_handle(
						dst.ptr, size, cuda_device,
						&ipc_handle,
						&ipc_base_offset) < 0) {
						ipc_state = -1;
					} else {
						ipc_state = 1;
					}
				}
				if (ipc_state > 0) {
					hg_return_t hret;
					size_t io_size = chunk;
					int path_used = CHFS_GPU_PATH_NOT_SUPPORTED;
					int err = KV_SUCCESS;

					hret = fs_rpc_gpu_read(target, key,
					    key_size, local_pos, &io_size,
					    cuda_device, &ipc_handle,
					    ipc_base_offset + total_read, 0,
					    chunk_size, &path_used, &err);
					if (hret == HG_SUCCESS && err == KV_SUCCESS) {
						chunk_read = (ssize_t)io_size;
						if (enable_stats && chunk_read > 0)
							chfs_gpu_record_bytes(
							    chfs_path_from_server(path_used),
							    (size_t)chunk_read);
					}
				}
#endif
				if (chunk_read < 0) {
					log_debug("%s: GDS path failed, "
					    "using bounce", diag);
					chunk_read = chfs_pread_bounce(fd,
					    (char *)dst.ptr + total_read,
					    chunk, cur_offset,
					    opts != NULL ? opts->stream : NULL,
					    opts);
					if (chunk_read > 0 && enable_stats)
						chfs_gpu_record_bytes(
						    CHFS_PATH_BOUNCE,
						    (size_t)chunk_read);
				}
				break;

			case CHFS_PATH_REMOTE_RDMA:
#ifdef CHFS_HAVE_GPU_RDMA
				if (chfs_client_addr() != NULL) {
					fs_request_t req;
					hg_return_t hret;
					hg_size_t io_size = (hg_size_t)chunk;
					int err = KV_SUCCESS;

					hret = fs_async_rpc_inode_read_rdma_gpu(
					    target, key, key_size,
					    (char *)chfs_client_addr(),
					    (char *)dst.ptr + total_read,
					    io_size, local_pos, chunk_size,
					    &req);
					if (hret == HG_SUCCESS) {
						hret = fs_async_rpc_inode_read_rdma_gpu_wait(
						    &io_size, &err, &req);
					}
					if (hret == HG_SUCCESS && err == KV_SUCCESS) {
						chunk_read = (ssize_t)io_size;
						if (enable_stats && chunk_read > 0)
							chfs_gpu_record_bytes(
							    CHFS_PATH_REMOTE_RDMA,
							    (size_t)chunk_read);
					}
				}
#endif
				if (chunk_read < 0) {
					log_debug("%s: RDMA path failed, "
					    "using bounce", diag);
					chunk_read = chfs_pread_bounce(fd,
					    (char *)dst.ptr + total_read,
					    chunk, cur_offset,
					    opts != NULL ? opts->stream : NULL,
					    opts);
					if (chunk_read > 0 && enable_stats)
						chfs_gpu_record_bytes(
						    CHFS_PATH_BOUNCE,
						    (size_t)chunk_read);
				}
				break;

			case CHFS_PATH_LOCAL_PMEM_MEMCPY:
				if (opts != NULL && !opts->allow_fallback) {
					log_error("%s: LOCAL_PMEM_MEMCPY not "
					    "implemented and fallback disabled", diag);
					free(target);
					free(key);
					errno = ENOTSUP;
					ret = -1;
					goto out;
				}
				log_debug("%s: LOCAL_PMEM_MEMCPY not "
				    "implemented, using bounce", diag);
				chunk_read = chfs_pread_bounce(fd,
				    (char *)dst.ptr + total_read, chunk,
				    cur_offset,
				    opts != NULL ? opts->stream : NULL, opts);
				if (chunk_read > 0 && enable_stats)
					chfs_gpu_record_bytes(CHFS_PATH_BOUNCE,
					    (size_t)chunk_read);
				break;

			case CHFS_PATH_BOUNCE:
			default:
				chunk_read = chfs_pread_bounce(fd,
				    (char *)dst.ptr + total_read, chunk,
				    cur_offset,
				    opts != NULL ? opts->stream : NULL, opts);
				if (chunk_read > 0 && enable_stats)
					chfs_gpu_record_bytes(CHFS_PATH_BOUNCE,
					    (size_t)chunk_read);
				break;
			}

			free(target);
			free(key);

			if (chunk_read < 0) {
				ret = -1;
				goto out;
			}

			total_read += chunk_read;
			if ((size_t)chunk_read < chunk)
				break;
			remaining -= (size_t)chunk_read;
			cur_offset += chunk_read;
		}

		ret = total_read;
out:
		free(local_server);
		free(base_path);
		return (ret);
	}
}

ssize_t
chfs_pwrite_buf(int fd, chfs_buf_t src, size_t size, off_t offset,
	const chfs_gpu_io_opts_t *opts)
{
	chfs_gpu_caps_t caps;
	ssize_t ret;
	int enable_stats;
	static const char diag[] = "chfs_pwrite_buf";

	if (!chfs_gpu_mem_type_valid(src.mem_type)) {
		errno = EINVAL;
		return (-1);
	}
	if (size == 0)
		return (0);
	if (src.ptr == NULL) {
		errno = EINVAL;
		return (-1);
	}

	/* Initialize if needed */
	if (!chfs_gpu_config.initialized)
		chfs_gpu_init();

	enable_stats = (opts != NULL && opts->enable_stats) ||
	    chfs_gpu_config.stats_enabled;

	if (src.mem_type == CHFS_MEM_HOST) {
		ret = chfs_pwrite_buf_host(fd, src.ptr, size, offset);
		if (ret > 0 && enable_stats)
			chfs_gpu_record_bytes(CHFS_PATH_BOUNCE, ret);
		return (ret);
	}

	/* Check if GPU I/O is enabled */
	if (!chfs_gpu_config.enabled) {
		log_debug("%s: GPU I/O disabled, using bounce buffer", diag);
		ret = chfs_pwrite_bounce(fd, src.ptr, size, offset, NULL, opts);
		if (ret > 0 && enable_stats)
			chfs_gpu_record_bytes(CHFS_PATH_BOUNCE, ret);
		return (ret);
	}

	/* Get capabilities */
	chfs_gpu_get_caps(&caps);

	/* Get file context */
	{
		char *base_path = NULL;
		char *local_server = NULL;
		size_t remaining = size;
		ssize_t total_written = 0;
		off_t cur_offset = offset;
		int chunk_size = 0;
		chfs_gpu_path_t selected_path;
		int is_local;
		int index, local_pos;
		size_t chunk;
		uint32_t emode = 0;

#ifdef CHFS_HAVE_CUDA
		int ipc_state = 0;
		size_t ipc_base_offset = 0;
		cudaIpcMemHandle_t ipc_handle;
		int cuda_device = -1;
#endif

		if (chfs_gpu_fd_context(fd, &base_path, &chunk_size,
		    &emode) < 0)
			return (-1);
		if (chunk_size <= 0) {
			free(base_path);
			errno = EINVAL;
			return (-1);
		}

		local_server = ring_list_get_local_server();
#ifdef CHFS_HAVE_CUDA
		if (src.mem_type != CHFS_MEM_HOST) {
			if (chfs_gpu_get_cuda_device(opts, src.ptr,
			    &cuda_device) < 0)
				cuda_device = -1;
		}
#endif

		while (remaining > 0) {
			size_t key_size;
			char *key;
			char *target;
			ssize_t chunk_written = -1;
			chfs_gpu_fallback_reason_t reason;

			index = (int)(cur_offset / chunk_size);
			local_pos = (int)(cur_offset % chunk_size);
			chunk = (size_t)(chunk_size - local_pos);
			if (chunk > remaining)
				chunk = remaining;

			key = chfs_path_index_local(base_path, index, &key_size);
			if (key == NULL) {
				ret = -1;
				goto out;
			}

			target = ring_list_lookup(key, key_size);
			if (target == NULL) {
				free(key);
				errno = ENOTCONN;
				ret = -1;
				goto out;
			}

			is_local = (local_server != NULL &&
			    strcmp(target, local_server) == 0);

			selected_path = chfs_gpu_select_path(&caps, opts,
			    src.mem_type, chunk, cur_offset, is_local, target,
			    &reason);

			if (reason != CHFS_FALLBACK_NONE) {
				log_debug("%s: fallback reason=%s", diag,
				    fallback_reason_to_string(reason));
				if (enable_stats)
					chfs_gpu_record_fallback(reason);
			}

			/* Check if a specific policy was requested but couldn't be fulfilled */
			if (opts != NULL && opts->policy != CHFS_GPU_IO_POLICY_AUTO &&
			    opts->policy != CHFS_GPU_IO_POLICY_BOUNCE &&
			    reason != CHFS_FALLBACK_NONE && opts->allow_fallback == 0) {
				log_error("%s: requested policy cannot be fulfilled and "
				    "allow_fallback is disabled (reason=%s)", diag,
				    fallback_reason_to_string(reason));
				free(target);
				free(key);
				errno = ENOTSUP;
				ret = -1;
				goto out;
			}

			switch (selected_path) {
			case CHFS_PATH_LOCAL_GDS:
#ifdef CHFS_HAVE_CUDA
				if (ipc_state == 0) {
					if (cuda_device < 0 ||
					    chfs_gpu_prepare_ipc_handle(
						src.ptr, size, cuda_device,
						&ipc_handle,
						&ipc_base_offset) < 0) {
						ipc_state = -1;
					} else {
						ipc_state = 1;
					}
				}
				if (ipc_state > 0) {
					hg_return_t hret;
					size_t io_size = chunk;
					int path_used = CHFS_GPU_PATH_NOT_SUPPORTED;
					int err = KV_SUCCESS;

					hret = fs_rpc_gpu_write(target, key,
					    key_size, local_pos, &io_size,
					    cuda_device, &ipc_handle,
					    ipc_base_offset + total_written,
					    emode, chunk_size, &path_used,
					    &err);
					if (hret == HG_SUCCESS && err == KV_SUCCESS) {
						chunk_written = (ssize_t)io_size;
						if (enable_stats && chunk_written > 0)
							chfs_gpu_record_bytes(
							    chfs_path_from_server(path_used),
							    (size_t)chunk_written);
					}
				}
#endif
				if (chunk_written < 0) {
					log_debug("%s: GDS path failed, "
					    "using bounce", diag);
					chunk_written = chfs_pwrite_bounce(fd,
					    (const char *)src.ptr + total_written,
					    chunk, cur_offset,
					    opts != NULL ? opts->stream : NULL,
					    opts);
					if (chunk_written > 0 && enable_stats)
						chfs_gpu_record_bytes(
						    CHFS_PATH_BOUNCE,
						    (size_t)chunk_written);
				}
				break;

			case CHFS_PATH_REMOTE_RDMA:
#ifdef CHFS_HAVE_GPU_RDMA
				if (chfs_client_addr() != NULL) {
					fs_request_t req;
					hg_return_t hret;
					hg_size_t io_size = (hg_size_t)chunk;
					int err = KV_SUCCESS;

					hret = fs_async_rpc_inode_write_rdma_gpu(
					    target, key, key_size,
					    (char *)chfs_client_addr(),
					    (char *)src.ptr + total_written,
					    io_size, local_pos, emode,
					    chunk_size, &req);
					if (hret == HG_SUCCESS) {
						hret = fs_async_rpc_inode_write_rdma_gpu_wait(
						    &io_size, &err, &req);
					}
					if (hret == HG_SUCCESS && err == KV_SUCCESS) {
						chunk_written = (ssize_t)io_size;
						if (enable_stats && chunk_written > 0)
							chfs_gpu_record_bytes(
							    CHFS_PATH_REMOTE_RDMA,
							    (size_t)chunk_written);
					}
				}
#endif
				if (chunk_written < 0) {
					log_debug("%s: RDMA path failed, "
					    "using bounce", diag);
					chunk_written = chfs_pwrite_bounce(fd,
					    (const char *)src.ptr + total_written,
					    chunk, cur_offset,
					    opts != NULL ? opts->stream : NULL,
					    opts);
					if (chunk_written > 0 && enable_stats)
						chfs_gpu_record_bytes(
						    CHFS_PATH_BOUNCE,
						    (size_t)chunk_written);
				}
				break;

			case CHFS_PATH_LOCAL_PMEM_MEMCPY:
				if (opts != NULL && !opts->allow_fallback) {
					log_error("%s: LOCAL_PMEM_MEMCPY not "
					    "implemented and fallback disabled", diag);
					free(target);
					free(key);
					errno = ENOTSUP;
					ret = -1;
					goto out;
				}
				log_debug("%s: LOCAL_PMEM_MEMCPY not "
				    "implemented, using bounce", diag);
				chunk_written = chfs_pwrite_bounce(fd,
				    (const char *)src.ptr + total_written,
				    chunk, cur_offset,
				    opts != NULL ? opts->stream : NULL, opts);
				if (chunk_written > 0 && enable_stats)
					chfs_gpu_record_bytes(CHFS_PATH_BOUNCE,
					    (size_t)chunk_written);
				break;

			case CHFS_PATH_BOUNCE:
			default:
				chunk_written = chfs_pwrite_bounce(fd,
				    (const char *)src.ptr + total_written,
				    chunk, cur_offset,
				    opts != NULL ? opts->stream : NULL, opts);
				if (chunk_written > 0 && enable_stats)
					chfs_gpu_record_bytes(CHFS_PATH_BOUNCE,
					    (size_t)chunk_written);
				break;
			}

			free(target);
			free(key);

			if (chunk_written < 0) {
				ret = -1;
				goto out;
			}

			total_written += chunk_written;
			if ((size_t)chunk_written < chunk)
				break;
			remaining -= (size_t)chunk_written;
			cur_offset += chunk_written;
		}

		ret = total_written;
out:
		free(local_server);
		free(base_path);
		return (ret);
	}
}

ssize_t
chfs_pread_gpu(int fd, void *dptr, size_t size, off_t offset,
	const chfs_gpu_io_opts_t *opts)
{
	chfs_buf_t dst;

	dst.ptr = dptr;
	dst.mem_type = CHFS_MEM_CUDA_DEVICE;
	return (chfs_pread_buf(fd, dst, size, offset, opts));
}

ssize_t
chfs_pwrite_gpu(int fd, const void *dptr, size_t size, off_t offset,
	const chfs_gpu_io_opts_t *opts)
{
	chfs_buf_t src;

	src.ptr = (void *)dptr;
	src.mem_type = CHFS_MEM_CUDA_DEVICE;
	return (chfs_pwrite_buf(fd, src, size, offset, opts));
}
