/*
 * CUDA/cuFile (GDS) support for CHFS server
 * This file handles GPU direct storage operations using NVIDIA cuFile API
 */

#include "config.h"
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <pthread.h>
#include <fcntl.h>
#include <unistd.h>
#include <margo.h>

#include "chfsd_cuda.h"
#include "ring_types.h"
#include "kv_types.h"
#include "kv_err.h"
#include "fs_types.h"
#include "log.h"

#ifdef CHFS_HAVE_CUDA
#include <cuda_runtime.h>
#include <cuda.h>
#endif

#ifdef CHFS_HAVE_CUFILE
#include <cufile.h>

/* Forward declarations for buffer pool helpers used before definition */
static void cufile_buf_pool_init(void);
static void cufile_buf_pool_fini(void);

/* Buffer pool configuration */
#define CUFILE_BUF_POOL_SIZE 16
#define CUFILE_BUF_DEFAULT_SIZE (4 * 1024 * 1024) /* 4MB per buffer */

/* cuFile buffer pool entry */
struct cufile_buf_entry {
	void *dev_ptr;          /* GPU device pointer */
	int registered;         /* 1 if cuFileBufRegister called */
	int in_use;             /* 1 if currently in use */
	int cuda_device;        /* CUDA device this buffer belongs to */
};

/* cuFile buffer pool */
struct cufile_buf_pool {
	struct cufile_buf_entry entries[CUFILE_BUF_POOL_SIZE];
	size_t buf_size;
	pthread_mutex_t mutex;
	int initialized;
};

static struct cufile_buf_pool cufile_pool;
#endif

static pthread_once_t cuda_init_once = PTHREAD_ONCE_INIT;
static int cuda_initialized = 0;
static int cufile_initialized = 0;

#ifdef CHFS_HAVE_CUDA

static void
cuda_init_internal(void)
{
	cudaError_t cerr;
	int device_count = 0;

	cerr = cudaGetDeviceCount(&device_count);
	if (cerr != cudaSuccess || device_count == 0) {
		log_info("CUDA: no devices available");
		return;
	}
	log_info("CUDA: %d device(s) available", device_count);
	cuda_initialized = 1;

#ifdef CHFS_HAVE_CUFILE
	{
		CUfileError_t status;
		status = cuFileDriverOpen();
		if (status.err != CU_FILE_SUCCESS) {
			log_info("cuFile: driver open failed: %d", status.err);
		} else {
			log_info("cuFile: driver initialized");
			cufile_initialized = 1;
			/* Initialize buffer pool */
			cufile_buf_pool_init();
		}
	}
#endif
}

#else /* !CHFS_HAVE_CUDA */

static void
cuda_init_internal(void)
{
	log_info("CUDA support not compiled in");
}

#endif /* CHFS_HAVE_CUDA */

int
chfsd_cuda_init(void)
{
	pthread_once(&cuda_init_once, cuda_init_internal);
	return (cuda_initialized ? 0 : -1);
}

void
chfsd_cuda_fini(void)
{
#ifdef CHFS_HAVE_CUFILE
	if (cufile_initialized) {
		/* Finalize buffer pool before closing driver */
		cufile_buf_pool_fini();
		cuFileDriverClose();
		cufile_initialized = 0;
		log_info("cuFile: driver closed");
	}
#endif
	cuda_initialized = 0;
}

int
chfsd_cuda_available(void)
{
	return cuda_initialized;
}

int
chfsd_cufile_available(void)
{
	return cufile_initialized;
}

uint32_t
chfsd_cuda_get_caps(void)
{
	uint32_t caps = 0;

	if (cuda_initialized) {
		caps |= CHFS_CAP_GPU_READ | CHFS_CAP_GPU_WRITE;
	}
	if (cufile_initialized) {
		caps |= CHFS_CAP_CUFILE;
	}
	return caps;
}

#ifdef CHFS_HAVE_CUDA

/*
 * Open CUDA IPC memory handle and return device pointer
 * Caller must close the handle when done
 */
static int
open_ipc_memory(void *ipc_handle, int cuda_device, void **dev_ptr)
{
	cudaError_t cerr;
	cudaIpcMemHandle_t *handle = (cudaIpcMemHandle_t *)ipc_handle;

	(void)cuda_device;

	cerr = cudaIpcOpenMemHandle(dev_ptr, *handle,
		cudaIpcMemLazyEnablePeerAccess);
	if (cerr != cudaSuccess) {
		log_error("cudaIpcOpenMemHandle failed: %s",
			cudaGetErrorString(cerr));
		if (cerr == cudaErrorPeerAccessUnsupported ||
		    cerr == cudaErrorInvalidDevice) {
			log_error("This may be due to P2P access not being "
				"available between client and server GPUs. "
				"Consider using bounce buffer path instead.");
		}
		return -EIO;
	}
	return 0;
}

static void
close_ipc_memory(void *dev_ptr)
{
	cudaError_t cerr;

	cerr = cudaIpcCloseMemHandle(dev_ptr);
	if (cerr != cudaSuccess) {
		log_error("cudaIpcCloseMemHandle failed: %s",
			cudaGetErrorString(cerr));
	}
}

/*
 * Validate that ipc_offset + size is within the bounds of the IPC memory allocation
 * Returns 0 on success, negative error code on failure
 */
static int
validate_ipc_offset(void *dev_base, size_t ipc_offset, size_t size)
{
	CUresult cures;
	CUdeviceptr base_ptr;
	size_t alloc_size;

	/* Get the allocation range for the IPC memory handle */
	cures = cuMemGetAddressRange(&base_ptr, &alloc_size, (CUdeviceptr)dev_base);
	if (cures != CUDA_SUCCESS) {
		const char *err_str = NULL;
		cuGetErrorString(cures, &err_str);
		log_error("cuMemGetAddressRange failed: %s",
			err_str ? err_str : "unknown error");
		return -EIO;
	}

	/* Check for overflow in offset + size */
	if (ipc_offset > SIZE_MAX - size) {
		log_error("IPC offset validation failed: offset + size overflow "
			"(offset=%zu, size=%zu)", ipc_offset, size);
		return -EINVAL;
	}

	/* Validate that offset + size fits within the allocation */
	if (ipc_offset + size > alloc_size) {
		log_error("IPC offset validation failed: out of bounds access "
			"(offset=%zu, size=%zu, alloc_size=%zu)",
			ipc_offset, size, alloc_size);
		return -EINVAL;
	}

	return 0;
}

#ifdef CHFS_HAVE_CUFILE

/*
 * Initialize cuFile buffer pool
 */
static void
cufile_buf_pool_init(void)
{
	int i;

	memset(&cufile_pool, 0, sizeof(cufile_pool));
	cufile_pool.buf_size = CUFILE_BUF_DEFAULT_SIZE;
	pthread_mutex_init(&cufile_pool.mutex, NULL);

	for (i = 0; i < CUFILE_BUF_POOL_SIZE; i++) {
		cufile_pool.entries[i].dev_ptr = NULL;
		cufile_pool.entries[i].registered = 0;
		cufile_pool.entries[i].in_use = 0;
		cufile_pool.entries[i].cuda_device = -1;
	}

	cufile_pool.initialized = 1;
	log_info("cuFile: buffer pool initialized (size=%d, buf_size=%zu)",
		CUFILE_BUF_POOL_SIZE, cufile_pool.buf_size);
}

/*
 * Finalize cuFile buffer pool
 */
static void
cufile_buf_pool_fini(void)
{
	int i;
	cudaError_t cerr;
	CUfileError_t status;

	if (!cufile_pool.initialized)
		return;

	pthread_mutex_lock(&cufile_pool.mutex);

	for (i = 0; i < CUFILE_BUF_POOL_SIZE; i++) {
		if (cufile_pool.entries[i].dev_ptr == NULL)
			continue;

		/* Deregister buffer if registered */
		if (cufile_pool.entries[i].registered) {
			status = cuFileBufDeregister(
				cufile_pool.entries[i].dev_ptr);
			if (status.err != CU_FILE_SUCCESS) {
				log_error("cuFileBufDeregister failed: %d",
					status.err);
			}
		}

		/* Free GPU memory */
		if (cufile_pool.entries[i].cuda_device >= 0) {
			cerr = cudaSetDevice(cufile_pool.entries[i].cuda_device);
			if (cerr == cudaSuccess) {
				cerr = cudaFree(cufile_pool.entries[i].dev_ptr);
				if (cerr != cudaSuccess) {
					log_error("cudaFree failed: %s",
						cudaGetErrorString(cerr));
				}
			}
		}
	}

	pthread_mutex_unlock(&cufile_pool.mutex);
	pthread_mutex_destroy(&cufile_pool.mutex);

	cufile_pool.initialized = 0;
	log_info("cuFile: buffer pool finalized");
}

/*
 * Get a buffer from the pool
 * Returns 0 on success with *buf_ptr set to the buffer
 * Returns negative error code on failure
 */
static int
cufile_buf_pool_get(int cuda_device, size_t min_size, void **buf_ptr)
{
	int i, idx = -1;
	cudaError_t cerr;
	CUfileError_t status;
	void *dev_ptr = NULL;
	int ret = 0;

	if (!cufile_pool.initialized)
		return -EINVAL;

	pthread_mutex_lock(&cufile_pool.mutex);

	/* First, look for existing buffer that's not in use */
	for (i = 0; i < CUFILE_BUF_POOL_SIZE; i++) {
		if (cufile_pool.entries[i].dev_ptr != NULL &&
		    !cufile_pool.entries[i].in_use &&
		    cufile_pool.entries[i].cuda_device == cuda_device &&
		    cufile_pool.buf_size >= min_size) {
			idx = i;
			break;
		}
	}

	/* If not found, look for empty slot */
	if (idx < 0) {
		for (i = 0; i < CUFILE_BUF_POOL_SIZE; i++) {
			if (cufile_pool.entries[i].dev_ptr == NULL) {
				idx = i;
				break;
			}
		}
	}

	/* Pool is full - evict an unused buffer */
	if (idx < 0) {
		for (i = 0; i < CUFILE_BUF_POOL_SIZE; i++) {
			if (!cufile_pool.entries[i].in_use) {
				idx = i;
				/* Free old buffer */
				if (cufile_pool.entries[i].registered) {
					status = cuFileBufDeregister(
						cufile_pool.entries[i].dev_ptr);
					if (status.err != CU_FILE_SUCCESS) {
						log_error("cuFileBufDeregister "
							"failed: %d", status.err);
					}
				}
				if (cufile_pool.entries[i].cuda_device >= 0) {
					cerr = cudaSetDevice(
						cufile_pool.entries[i].cuda_device);
					if (cerr == cudaSuccess) {
						cudaFree(cufile_pool.entries[i].dev_ptr);
					} else {
						log_warning("cudaSetDevice failed during "
							"buffer eviction: %s (potential memory leak)",
							cudaGetErrorString(cerr));
					}
				}
				cufile_pool.entries[i].dev_ptr = NULL;
				cufile_pool.entries[i].registered = 0;
				cufile_pool.entries[i].cuda_device = -1;
				break;
			}
		}
	}

	if (idx < 0) {
		ret = -ENOMEM;
		goto unlock;
	}

	/* Allocate buffer if needed */
	if (cufile_pool.entries[idx].dev_ptr == NULL) {
		cerr = cudaSetDevice(cuda_device);
		if (cerr != cudaSuccess) {
			log_error("cudaSetDevice(%d) failed: %s",
				cuda_device, cudaGetErrorString(cerr));
			ret = -EIO;
			goto unlock;
		}

		cerr = cudaMalloc(&dev_ptr, cufile_pool.buf_size);
		if (cerr != cudaSuccess) {
			log_error("cudaMalloc failed: %s",
				cudaGetErrorString(cerr));
			ret = -ENOMEM;
			goto unlock;
		}

		cufile_pool.entries[idx].dev_ptr = dev_ptr;
		cufile_pool.entries[idx].cuda_device = cuda_device;
		cufile_pool.entries[idx].registered = 0;
	}

	/* Register buffer with cuFile if not already registered */
	if (!cufile_pool.entries[idx].registered) {
		status = cuFileBufRegister(cufile_pool.entries[idx].dev_ptr,
			cufile_pool.buf_size, 0);
		if (status.err != CU_FILE_SUCCESS) {
			log_error("cuFileBufRegister failed: %d", status.err);
			/* Continue without registration - may be slower */
		} else {
			cufile_pool.entries[idx].registered = 1;
		}
	}

	cufile_pool.entries[idx].in_use = 1;
	*buf_ptr = cufile_pool.entries[idx].dev_ptr;

unlock:
	pthread_mutex_unlock(&cufile_pool.mutex);
	return ret;
}

/*
 * Release a buffer back to the pool
 */
static void
cufile_buf_pool_put(void *buf_ptr)
{
	int i;

	if (!cufile_pool.initialized || buf_ptr == NULL)
		return;

	pthread_mutex_lock(&cufile_pool.mutex);

	for (i = 0; i < CUFILE_BUF_POOL_SIZE; i++) {
		if (cufile_pool.entries[i].dev_ptr == buf_ptr) {
			cufile_pool.entries[i].in_use = 0;
			break;
		}
	}

	pthread_mutex_unlock(&cufile_pool.mutex);
}

ssize_t
chfsd_cufile_read(int fd, void *ipc_handle, size_t ipc_offset,
	size_t size, off_t file_offset, int cuda_device)
{
	CUfileHandle_t cf_handle;
	CUfileDescr_t cf_descr;
	CUfileError_t status;
	void *dev_base = NULL;
	void *dev_ptr;
	void *pool_buf = NULL;
	ssize_t ret;
	ssize_t total_read = 0;
	int r;
	cudaError_t cerr;
	int old_device = -1;
	int restore_device = 0;
	size_t chunk_size;
	size_t remaining;

	if (!cufile_initialized)
		return -ENOTSUP;

	cerr = cudaGetDevice(&old_device);
	if (cerr != cudaSuccess) {
		log_error("cudaGetDevice failed: %s",
			cudaGetErrorString(cerr));
		return -EIO;
	}
	cerr = cudaSetDevice(cuda_device);
	if (cerr != cudaSuccess) {
		log_error("cudaSetDevice(%d) failed: %s", cuda_device,
			cudaGetErrorString(cerr));
		return -EIO;
	}
	restore_device = 1;

	/* Open IPC memory handle */
	r = open_ipc_memory(ipc_handle, cuda_device, &dev_base);
	if (r < 0) {
		ret = r;
		goto restore_device;
	}

	/* Validate IPC offset and size to prevent out-of-bounds access */
	r = validate_ipc_offset(dev_base, ipc_offset, size);
	if (r < 0) {
		ret = r;
		goto close_ipc_early;
	}

	dev_ptr = (char *)dev_base + ipc_offset;

	/* Get buffer from pool (pre-registered with cuFileBufRegister) */
	r = cufile_buf_pool_get(cuda_device, size, &pool_buf);
	if (r < 0) {
		log_info("Buffer pool get failed, using direct IPC read");
		pool_buf = NULL;
		/* Fall back to direct read without registered buffer */
	}

	/* Register file handle with cuFile */
	memset(&cf_descr, 0, sizeof(cf_descr));
	cf_descr.handle.fd = fd;
	cf_descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;

	status = cuFileHandleRegister(&cf_handle, &cf_descr);
	if (status.err != CU_FILE_SUCCESS) {
		log_error("cuFileHandleRegister failed: %d", status.err);
		ret = -EIO;
		goto put_pool_buf;
	}

	/* Perform the read - using registered buffer pool if available */
	if (pool_buf != NULL) {
		/* Read in chunks using registered buffer pool */
		remaining = size;
		while (remaining > 0) {
			chunk_size = (remaining < cufile_pool.buf_size) ?
				remaining : cufile_pool.buf_size;

			/* Read from file to registered pool buffer */
			ret = cuFileRead(cf_handle, pool_buf, chunk_size,
				file_offset + total_read, 0);
			if (ret < 0) {
				log_error("cuFileRead failed: %zd", ret);
				if (total_read == 0)
					ret = -EIO;
				else
					ret = total_read;
				break;
			}
			if (ret == 0)
				break;

			/* Copy from pool buffer to destination */
			cerr = cudaMemcpy((char *)dev_ptr + total_read,
				pool_buf, ret, cudaMemcpyDeviceToDevice);
			if (cerr != cudaSuccess) {
				log_error("cudaMemcpy (D2D) failed: %s",
					cudaGetErrorString(cerr));
				if (total_read == 0)
					ret = -EIO;
				else
					ret = total_read;
				break;
			}

			total_read += ret;
			remaining -= ret;

			if ((size_t)ret < chunk_size)
				break;
		}
		ret = total_read;
	} else {
		/* Direct read without registered buffer (may be slower) */
		ret = cuFileRead(cf_handle, dev_ptr, size, file_offset, 0);
		if (ret < 0) {
			log_error("cuFileRead failed: %zd", ret);
			ret = -EIO;
		}
	}

	cuFileHandleDeregister(cf_handle);

put_pool_buf:
	if (pool_buf != NULL)
		cufile_buf_pool_put(pool_buf);
close_ipc_early:
	close_ipc_memory(dev_base);
restore_device:
	if (restore_device) {
		cerr = cudaSetDevice(old_device);
		if (cerr != cudaSuccess) {
			log_error("cudaSetDevice(%d) restore failed: %s",
				old_device, cudaGetErrorString(cerr));
			if (ret >= 0)
				ret = -EIO;
		}
	}
	return ret;
}

ssize_t
chfsd_cufile_write(int fd, void *ipc_handle, size_t ipc_offset,
	size_t size, off_t file_offset, int cuda_device)
{
	CUfileHandle_t cf_handle;
	CUfileDescr_t cf_descr;
	CUfileError_t status;
	void *dev_base = NULL;
	void *dev_ptr;
	void *pool_buf = NULL;
	ssize_t ret;
	ssize_t total_written = 0;
	int r;
	cudaError_t cerr;
	int old_device = -1;
	int restore_device = 0;
	size_t chunk_size;
	size_t remaining;

	if (!cufile_initialized)
		return -ENOTSUP;

	cerr = cudaGetDevice(&old_device);
	if (cerr != cudaSuccess) {
		log_error("cudaGetDevice failed: %s",
			cudaGetErrorString(cerr));
		return -EIO;
	}
	cerr = cudaSetDevice(cuda_device);
	if (cerr != cudaSuccess) {
		log_error("cudaSetDevice(%d) failed: %s", cuda_device,
			cudaGetErrorString(cerr));
		return -EIO;
	}
	restore_device = 1;

	/* Open IPC memory handle */
	r = open_ipc_memory(ipc_handle, cuda_device, &dev_base);
	if (r < 0) {
		ret = r;
		goto restore_device;
	}

	/* Validate IPC offset and size to prevent out-of-bounds access */
	r = validate_ipc_offset(dev_base, ipc_offset, size);
	if (r < 0) {
		ret = r;
		goto close_ipc_early;
	}

	dev_ptr = (char *)dev_base + ipc_offset;

	/* Get buffer from pool (pre-registered with cuFileBufRegister) */
	r = cufile_buf_pool_get(cuda_device, size, &pool_buf);
	if (r < 0) {
		log_info("Buffer pool get failed, using direct IPC write");
		pool_buf = NULL;
		/* Fall back to direct write without registered buffer */
	}

	/* Register file handle with cuFile */
	memset(&cf_descr, 0, sizeof(cf_descr));
	cf_descr.handle.fd = fd;
	cf_descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;

	status = cuFileHandleRegister(&cf_handle, &cf_descr);
	if (status.err != CU_FILE_SUCCESS) {
		log_error("cuFileHandleRegister failed: %d", status.err);
		ret = -EIO;
		goto put_pool_buf;
	}

	/* Perform the write - using registered buffer pool if available */
	if (pool_buf != NULL) {
		/* Write in chunks using registered buffer pool */
		remaining = size;
		while (remaining > 0) {
			chunk_size = (remaining < cufile_pool.buf_size) ?
				remaining : cufile_pool.buf_size;

			/* Copy from source to pool buffer */
			cerr = cudaMemcpy(pool_buf,
				(char *)dev_ptr + total_written,
				chunk_size, cudaMemcpyDeviceToDevice);
			if (cerr != cudaSuccess) {
				log_error("cudaMemcpy (D2D) failed: %s",
					cudaGetErrorString(cerr));
				if (total_written == 0)
					ret = -EIO;
				else
					ret = total_written;
				break;
			}

			/* Write from registered pool buffer to file */
			ret = cuFileWrite(cf_handle, pool_buf, chunk_size,
				file_offset + total_written, 0);
			if (ret < 0) {
				log_error("cuFileWrite failed: %zd", ret);
				if (total_written == 0)
					ret = -EIO;
				else
					ret = total_written;
				break;
			}
			if (ret == 0)
				break;

			total_written += ret;
			remaining -= ret;

			if ((size_t)ret < chunk_size)
				break;
		}
		ret = total_written;
	} else {
		/* Direct write without registered buffer (may be slower) */
		ret = cuFileWrite(cf_handle, dev_ptr, size, file_offset, 0);
		if (ret < 0) {
			log_error("cuFileWrite failed: %zd", ret);
			ret = -EIO;
		}
	}

	cuFileHandleDeregister(cf_handle);

put_pool_buf:
	if (pool_buf != NULL)
		cufile_buf_pool_put(pool_buf);
close_ipc_early:
	close_ipc_memory(dev_base);
restore_device:
	if (restore_device) {
		cerr = cudaSetDevice(old_device);
		if (cerr != cudaSuccess) {
			log_error("cudaSetDevice(%d) restore failed: %s",
				old_device, cudaGetErrorString(cerr));
			if (ret >= 0)
				ret = -EIO;
		}
	}
	return ret;
}

#else /* !CHFS_HAVE_CUFILE */

ssize_t
chfsd_cufile_read(int fd, void *ipc_handle, size_t ipc_offset,
	size_t size, off_t file_offset, int cuda_device)
{
	(void)fd;
	(void)ipc_handle;
	(void)ipc_offset;
	(void)size;
	(void)file_offset;
	(void)cuda_device;
	return -ENOTSUP;
}

ssize_t
chfsd_cufile_write(int fd, void *ipc_handle, size_t ipc_offset,
	size_t size, off_t file_offset, int cuda_device)
{
	(void)fd;
	(void)ipc_handle;
	(void)ipc_offset;
	(void)size;
	(void)file_offset;
	(void)cuda_device;
	return -ENOTSUP;
}

#endif /* CHFS_HAVE_CUFILE */

/* Maximum GPU I/O size to prevent DoS attacks (256MB) */
#define CHFS_MAX_GPU_IO_SIZE (256 * 1024 * 1024)

/*
 * Bounce buffer fallback for GPU read
 * Read from file to host memory, then copy to GPU
 */
static ssize_t
gpu_read_bounce(int fd, void *ipc_handle, size_t ipc_offset,
	size_t size, off_t file_offset, int cuda_device)
{
	void *dev_base = NULL;
	void *dev_ptr;
	void *host_buf;
	cudaError_t cerr;
	ssize_t ret;
	ssize_t total;
	ssize_t nread;
	int r;
	int old_device = -1;
	int restore_device = 0;

	/* Check size limit to prevent DoS */
	if (size > CHFS_MAX_GPU_IO_SIZE)
		return -EINVAL;

	/* Allocate host bounce buffer */
	host_buf = malloc(size);
	if (host_buf == NULL)
		return -ENOMEM;

	/* Read from file to host buffer */
	total = 0;
	for (;;) {
		if (total >= (ssize_t)size)
			break;
		nread = pread(fd, (char *)host_buf + total,
		    size - total, file_offset + total);
		if (nread > 0) {
			total += nread;
			continue;
		}
		if (nread == 0)
			break;
		if (errno == EINTR)
			continue;
		if (total == 0) {
			ret = -errno;
			goto free_buf;
		}
		break;
	}

	/* Advise kernel to drop page cache for this range to reduce pollution */
	if (total > 0) {
		int fadv_ret = posix_fadvise(fd, file_offset, total, POSIX_FADV_DONTNEED);
		if (fadv_ret != 0)
			log_debug("posix_fadvise failed: %d", fadv_ret);
	}

	if (total == 0) {
		ret = 0;
		goto free_buf;
	}

	cerr = cudaGetDevice(&old_device);
	if (cerr != cudaSuccess) {
		log_error("cudaGetDevice failed: %s",
			cudaGetErrorString(cerr));
		ret = -EIO;
		goto free_buf;
	}
	cerr = cudaSetDevice(cuda_device);
	if (cerr != cudaSuccess) {
		log_error("cudaSetDevice(%d) failed: %s", cuda_device,
			cudaGetErrorString(cerr));
		ret = -EIO;
		goto free_buf;
	}
	restore_device = 1;

	/* Open IPC memory handle */
	r = open_ipc_memory(ipc_handle, cuda_device, &dev_base);
	if (r < 0) {
		ret = r;
		goto restore_device;
	}

	/* Validate IPC offset and size to prevent out-of-bounds access */
	r = validate_ipc_offset(dev_base, ipc_offset, size);
	if (r < 0) {
		ret = r;
		goto close_ipc;
	}

	dev_ptr = (char *)dev_base + ipc_offset;

	/* Copy to GPU */
	cerr = cudaMemcpy(dev_ptr, host_buf, total, cudaMemcpyHostToDevice);
	if (cerr != cudaSuccess) {
		log_error("cudaMemcpy (H2D) failed: %s",
			cudaGetErrorString(cerr));
		if (cerr == cudaErrorPeerAccessUnsupported ||
		    cerr == cudaErrorInvalidDevice) {
			log_error("This may be due to P2P access not being "
				"available between client and server GPUs.");
		}
		ret = -EIO;
		goto close_ipc;
	}
	ret = total;

close_ipc:
	close_ipc_memory(dev_base);

restore_device:
	if (restore_device) {
		cerr = cudaSetDevice(old_device);
		if (cerr != cudaSuccess) {
			log_error("cudaSetDevice(%d) restore failed: %s",
				old_device, cudaGetErrorString(cerr));
			if (ret >= 0)
				ret = -EIO;
		}
	}

free_buf:
	free(host_buf);
	return ret;
}

/*
 * Bounce buffer fallback for GPU write
 * Copy from GPU to host memory, then write to file
 */
static ssize_t
gpu_write_bounce(int fd, void *ipc_handle, size_t ipc_offset,
	size_t size, off_t file_offset, int cuda_device)
{
	void *dev_base = NULL;
	void *dev_ptr;
	void *host_buf;
	cudaError_t cerr;
	ssize_t ret;
	int r;
	int old_device = -1;
	int restore_device = 0;

	/* Check size limit to prevent DoS */
	if (size > CHFS_MAX_GPU_IO_SIZE)
		return -EINVAL;

	/* Allocate host bounce buffer */
	host_buf = malloc(size);
	if (host_buf == NULL)
		return -ENOMEM;

	cerr = cudaGetDevice(&old_device);
	if (cerr != cudaSuccess) {
		log_error("cudaGetDevice failed: %s",
			cudaGetErrorString(cerr));
		ret = -EIO;
		goto free_buf;
	}
	cerr = cudaSetDevice(cuda_device);
	if (cerr != cudaSuccess) {
		log_error("cudaSetDevice(%d) failed: %s", cuda_device,
			cudaGetErrorString(cerr));
		ret = -EIO;
		goto free_buf;
	}
	restore_device = 1;

	/* Open IPC memory handle */
	r = open_ipc_memory(ipc_handle, cuda_device, &dev_base);
	if (r < 0) {
		ret = r;
		goto restore_device;
	}

	/* Validate IPC offset and size to prevent out-of-bounds access */
	r = validate_ipc_offset(dev_base, ipc_offset, size);
	if (r < 0) {
		ret = r;
		goto close_ipc;
	}

	dev_ptr = (char *)dev_base + ipc_offset;

	/* Copy from GPU */
	cerr = cudaMemcpy(host_buf, dev_ptr, size, cudaMemcpyDeviceToHost);
	if (cerr != cudaSuccess) {
		log_error("cudaMemcpy (D2H) failed: %s",
			cudaGetErrorString(cerr));
		if (cerr == cudaErrorPeerAccessUnsupported ||
		    cerr == cudaErrorInvalidDevice) {
			log_error("This may be due to P2P access not being "
				"available between client and server GPUs.");
		}
		ret = -EIO;
		goto close_ipc;
	}

	ret = 0;

close_ipc:
	if (dev_base)
		close_ipc_memory(dev_base);
restore_device:
	if (restore_device) {
		cerr = cudaSetDevice(old_device);
		if (cerr != cudaSuccess) {
			log_error("cudaSetDevice(%d) restore failed: %s",
				old_device, cudaGetErrorString(cerr));
			if (ret >= 0)
				ret = -EIO;
		}
	}
	if (ret < 0)
		goto free_buf;

	/* Write to file */
	ret = pwrite(fd, host_buf, size, file_offset);
	if (ret < 0)
		ret = -errno;
	else if (ret > 0) {
		/* Advise kernel to drop page cache for this range to reduce pollution */
		int fadv_ret = posix_fadvise(fd, file_offset, ret, POSIX_FADV_DONTNEED);
		if (fadv_ret != 0)
			log_debug("posix_fadvise failed: %d", fadv_ret);
	}
free_buf:
	free(host_buf);
	return ret;
}

ssize_t
chfsd_gpu_read(int fd, void *ipc_handle, size_t ipc_offset,
	size_t size, off_t file_offset, int cuda_device, int *path_used)
{
	ssize_t ret;

	if (!cuda_initialized) {
		*path_used = CHFS_GPU_PATH_NOT_SUPPORTED;
		return -ENOTSUP;
	}

#ifdef CHFS_HAVE_CUFILE
	if (cufile_initialized) {
		ret = chfsd_cufile_read(fd, ipc_handle, ipc_offset,
			size, file_offset, cuda_device);
		if (ret >= 0) {
			*path_used = CHFS_GPU_PATH_LOCAL_GDS;
			return ret;
		}
		/* Fall through to bounce buffer on cuFile failure */
		log_info("cuFile read failed, falling back to bounce buffer");
	}
#endif

	ret = gpu_read_bounce(fd, ipc_handle, ipc_offset,
		size, file_offset, cuda_device);
	if (ret >= 0)
		*path_used = CHFS_GPU_PATH_BOUNCE;
	return ret;
}

ssize_t
chfsd_gpu_write(int fd, void *ipc_handle, size_t ipc_offset,
	size_t size, off_t file_offset, int cuda_device, int *path_used)
{
	ssize_t ret;

	if (!cuda_initialized) {
		*path_used = CHFS_GPU_PATH_NOT_SUPPORTED;
		return -ENOTSUP;
	}

#ifdef CHFS_HAVE_CUFILE
	if (cufile_initialized) {
		ret = chfsd_cufile_write(fd, ipc_handle, ipc_offset,
			size, file_offset, cuda_device);
		if (ret >= 0) {
			*path_used = CHFS_GPU_PATH_LOCAL_GDS;
			return ret;
		}
		/* Fall through to bounce buffer on cuFile failure */
		log_info("cuFile write failed, falling back to bounce buffer");
	}
#endif

	ret = gpu_write_bounce(fd, ipc_handle, ipc_offset,
		size, file_offset, cuda_device);
	if (ret >= 0)
		*path_used = CHFS_GPU_PATH_BOUNCE;
	return ret;
}

#else /* !CHFS_HAVE_CUDA */

ssize_t
chfsd_cufile_read(int fd, void *ipc_handle, size_t ipc_offset,
	size_t size, off_t file_offset, int cuda_device)
{
	(void)fd;
	(void)ipc_handle;
	(void)ipc_offset;
	(void)size;
	(void)file_offset;
	(void)cuda_device;
	return -ENOTSUP;
}

ssize_t
chfsd_cufile_write(int fd, void *ipc_handle, size_t ipc_offset,
	size_t size, off_t file_offset, int cuda_device)
{
	(void)fd;
	(void)ipc_handle;
	(void)ipc_offset;
	(void)size;
	(void)file_offset;
	(void)cuda_device;
	return -ENOTSUP;
}

ssize_t
chfsd_gpu_read(int fd, void *ipc_handle, size_t ipc_offset,
	size_t size, off_t file_offset, int cuda_device, int *path_used)
{
	(void)fd;
	(void)ipc_handle;
	(void)ipc_offset;
	(void)size;
	(void)file_offset;
	(void)cuda_device;
	*path_used = CHFS_GPU_PATH_NOT_SUPPORTED;
	return -ENOTSUP;
}

ssize_t
chfsd_gpu_write(int fd, void *ipc_handle, size_t ipc_offset,
	size_t size, off_t file_offset, int cuda_device, int *path_used)
{
	(void)fd;
	(void)ipc_handle;
	(void)ipc_offset;
	(void)size;
	(void)file_offset;
	(void)cuda_device;
	*path_used = CHFS_GPU_PATH_NOT_SUPPORTED;
	return -ENOTSUP;
}

#endif /* CHFS_HAVE_CUDA */
