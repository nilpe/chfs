#ifndef CHFSD_CUDA_H
#define CHFSD_CUDA_H

#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Initialize CUDA/cuFile subsystem - called once per process */
int chfsd_cuda_init(void);

/* Finalize CUDA/cuFile subsystem */
void chfsd_cuda_fini(void);

/* Check if GPU operations are available */
int chfsd_cuda_available(void);
int chfsd_cufile_available(void);

/* Get server capabilities */
uint32_t chfsd_cuda_get_caps(void);

/*
 * GPU read using cuFile (GDS)
 * ipc_handle: CUDA IPC memory handle (64 bytes)
 * ipc_offset: offset within the IPC-exported memory region
 * Returns bytes read on success, negative error code on failure
 */
ssize_t chfsd_cufile_read(int fd, void *ipc_handle, size_t ipc_offset,
	size_t size, off_t file_offset, int cuda_device);

/*
 * GPU write using cuFile (GDS)
 * ipc_handle: CUDA IPC memory handle (64 bytes)
 * ipc_offset: offset within the IPC-exported memory region
 * Returns bytes written on success, negative error code on failure
 */
ssize_t chfsd_cufile_write(int fd, void *ipc_handle, size_t ipc_offset,
	size_t size, off_t file_offset, int cuda_device);

/*
 * GPU read with bounce buffer fallback
 * First tries cuFile, falls back to regular read + cudaMemcpy
 */
ssize_t chfsd_gpu_read(int fd, void *ipc_handle, size_t ipc_offset,
	size_t size, off_t file_offset, int cuda_device, int *path_used);

/*
 * GPU write with bounce buffer fallback
 * First tries cuFile, falls back to cudaMemcpy + regular write
 */
ssize_t chfsd_gpu_write(int fd, void *ipc_handle, size_t ipc_offset,
	size_t size, off_t file_offset, int cuda_device, int *path_used);

#ifdef __cplusplus
}
#endif

#endif /* CHFSD_CUDA_H */
