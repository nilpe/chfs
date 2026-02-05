#include <stdlib.h>
#include <sys/stat.h>
#include <margo.h>
#include "config.h"
#include "ring.h"
#include "ring_types.h"
#include "ring_rpc.h"
#include "ring_list.h"
#include "kv_types.h"
#include "kv_err.h"
#include "kv.h"
#include "fs_types.h"
#include "fs_rpc.h"
#include "fs_hook.h"
#include "fs.h"
#include "backend_local.h"
#include "shash.h"
#include "key.h"
#include "lock.h"
#include "log.h"
#include "fs_kv.h"

/* Backend type identifier for capability negotiation */
static const uint32_t chfs_backend_type = CHFS_BACKEND_TYPE_PMEMKV;

#ifdef CHFS_HAVE_CUDA
#include <cuda_runtime.h>
/* Maximum size for GPU I/O to prevent DoS via memory exhaustion */
#define CHFS_MAX_GPU_IO_SIZE (256 * 1024 * 1024)

/*
 * KV backend GPU I/O stub functions.
 * The KV backend currently uses CUDA IPC via separate RPCs (inode_read_gpu_kv/inode_write_gpu_kv)
 * rather than the fs_inode_gpu_read/write interface used by POSIX backend.
 * These stubs return NOT_SUPPORTED to maintain API compatibility.
 */
static int
kv_gpu_read_stub(char *key, size_t key_size, void *ipc_handle,
	size_t ipc_offset, size_t *size, off_t offset, size_t chunk_size,
	int cuda_device, int *path_used)
{
	log_debug("kv_gpu_read_stub: not implemented for KV backend");
	*path_used = CHFS_GPU_PATH_NOT_SUPPORTED;
	return (KV_ERR_NOT_SUPPORTED);
}

static int
kv_gpu_write_stub(char *key, size_t key_size, void *ipc_handle,
	size_t ipc_offset, size_t *size, off_t offset, uint32_t emode,
	size_t chunk_size, int cuda_device, int *path_used)
{
	log_debug("kv_gpu_write_stub: not implemented for KV backend");
	*path_used = CHFS_GPU_PATH_NOT_SUPPORTED;
	return (KV_ERR_NOT_SUPPORTED);
}

/* KV backend GPU operations vtable (stubs only) */
static const struct fs_gpu_ops kv_gpu_ops = {
	.gpu_read = kv_gpu_read_stub,
	.gpu_write = kv_gpu_write_stub,
};
#endif

#ifdef USE_ZERO_COPY_READ_RDMA
DECLARE_MARGO_RPC_HANDLER(inode_read_rdma)
#endif
DECLARE_MARGO_RPC_HANDLER(inode_readdir)
#ifdef CHFS_HAVE_CUDA
DECLARE_MARGO_RPC_HANDLER(inode_read_gpu_kv)
DECLARE_MARGO_RPC_HANDLER(inode_write_gpu_kv)
#endif

static char *self;

void
fs_server_init_more(margo_instance_id mid, char *db_dir, size_t db_size,
	int niothreads)
{
	hg_id_t read_rdma_rpc = 0, readdir_rpc;
#ifdef CHFS_HAVE_CUDA
	hg_id_t read_gpu_rpc, write_gpu_rpc;
#endif

#ifdef USE_ZERO_COPY_READ_RDMA
	read_rdma_rpc = MARGO_REGISTER(mid, "inode_read_rdma",
		fs_read_rdma_in_t, kv_get_rdma_out_t, inode_read_rdma);
#endif
	readdir_rpc = MARGO_REGISTER(mid, "inode_readdir", hg_string_t,
		fs_readdir_out_t, inode_readdir);

#ifdef CHFS_HAVE_CUDA
	/* Register GPU read/write RPCs for local pmemkv/devdax access */
	read_gpu_rpc = MARGO_REGISTER(mid, "inode_gpu_read_kv",
		fs_gpu_read_in_t, kv_get_rdma_out_t, inode_read_gpu_kv);
	write_gpu_rpc = MARGO_REGISTER(mid, "inode_gpu_write_kv",
		fs_gpu_write_in_t, kv_get_rdma_out_t, inode_write_gpu_kv);
	/* RPC IDs reserved for future client-side GPU RPC forwarding */
	(void)read_gpu_rpc;
	(void)write_gpu_rpc;

	/* Register KV backend GPU operations (stub implementation) */
	fs_gpu_ops_register(&kv_gpu_ops);
	log_info("fs_server_init_more: GPU IPC RPCs registered (KV backend stubs)");
#endif

	fs_client_init_more_internal(read_rdma_rpc, readdir_rpc);
	kv_init(db_dir, "cmap", "kv.db", db_size);

	self = ring_get_self();
}

void
fs_server_term_more()
{
	kv_term();
}

uint32_t
fs_server_get_backend_type(void)
{
	return (chfs_backend_type);
}

#ifdef USE_ZERO_COPY_READ_RDMA
struct read_rdma_cb_arg {
	margo_instance_id mid;
	hg_addr_t addr;
	hg_bulk_t bulk;
	size_t value_size, offset;
};

void
read_rdma_cb(const char *value, size_t value_size, void *arg)
{
	struct read_rdma_cb_arg *a = arg;
	char *v = (char *)value;
	struct inode *inode = (struct inode *)v;
	hg_bulk_t bulk;
	hg_return_t ret;
	static const char diag[] = "read_rdma_cb";

	if (value_size > fs_msize + inode->size)
		value_size = fs_msize + inode->size;
	if (a->offset >= value_size)
		value_size = 0;
	else
		value_size -= a->offset;
	if (value_size > a->value_size)
		value_size = a->value_size;
	if (value_size == 0)
		goto finish;
	v += a->offset;
	{
		void *buf = (void *)v;
		ret = margo_bulk_create(a->mid, 1, &buf, &value_size,
		    HG_BULK_READ_ONLY, &bulk);
	}
	if (ret != HG_SUCCESS) {
		log_error("%s (bulk_create): %s", diag,
			HG_Error_to_string(ret));
		goto finish;
	}
	ret = margo_bulk_transfer(a->mid, HG_BULK_PUSH, a->addr, a->bulk, 0,
		bulk, 0, value_size);
	if (ret != HG_SUCCESS)
		log_error("%s (bulk_transfer): %s", diag,
			HG_Error_to_string(ret));
	ret = margo_bulk_free(bulk);
	if (ret != HG_SUCCESS)
		log_error("%s (bulk_free): %s", diag, HG_Error_to_string(ret));
finish:
	a->value_size = value_size;
}

static void
inode_read_rdma(hg_handle_t h)
{
	hg_return_t ret;
	fs_read_rdma_in_t in;
	kv_get_rdma_out_t out;
	char *target;
	margo_instance_id mid = margo_hg_handle_get_instance(h);
	hg_addr_t client_addr;
	struct read_rdma_cb_arg a;
	int index;
	static const char diag[] = "inode_read_rdma RPC";

	fs_server_rpc_begin((void *)inode_read_rdma, diag);
	memset(&out, 0, sizeof(out));
	ret = margo_get_input(h, &in);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_input): %s", diag, HG_Error_to_string(ret));
		goto destroy;
	}
	index = key_index(in.key.v, in.key.s);
	log_debug("%s: key=%s index=%d", diag, (char *)in.key.v, index);

	ret = margo_addr_lookup(mid, in.client, &client_addr);
	if (ret != HG_SUCCESS) {
		out.err = KV_ERR_LOOKUP;
		goto err_free_input;
	}
	out.value_size = in.value_size;

	target = ring_list_lookup(in.key.v, in.key.s);
	if (target && strcmp(self, target) != 0) {
		ret = fs_rpc_inode_read_rdma_bulk(target, in.key.v, in.key.s,
			in.client, in.value, &out.value_size, in.offset,
			in.chunk_size, &out.err);
		if (ret != HG_SUCCESS) {
			log_error("%s (rpc_read_rdma_bulk) %s:%d: %s", diag,
				(char *)in.key.v, index,
				HG_Error_to_string(ret));
			out.err = KV_ERR_SERVER_DOWN;
		}
	} else {
		a.mid = mid;
		a.addr = client_addr;
		a.offset = in.offset + fs_msize;
		a.bulk = in.value;
		a.value_size = in.value_size;
		kv_lock(in.key.v, in.key.s, diag, in.value_size, in.offset);
		out.err = kv_get_cb(in.key.v, in.key.s, read_rdma_cb, &a);
		if (out.err == KV_ERR_NO_ENTRY) {
			char *bdata = backend_read_cache_local(
				in.key.v, in.key.s, in.chunk_size, NULL, NULL);

			if (bdata != NULL) {
				free(bdata);
				out.err = kv_get_cb(in.key.v, in.key.s,
						read_rdma_cb, &a);
			}
		}
		kv_unlock(in.key.v, in.key.s);
		if (out.err == KV_SUCCESS)
			out.value_size = a.value_size;
	}
	free(target);
	margo_addr_free(mid, client_addr);
	if (out.err != KV_SUCCESS && out.err != KV_ERR_NO_ENTRY)
		log_error("%s: %s:%d: %s", diag, (char *)in.key.v, index,
				kv_err_string(out.err));
err_free_input:
	ret = margo_free_input(h, &in);
	if (ret != HG_SUCCESS)
		log_error("%s (free_input): %s", diag, HG_Error_to_string(ret));

	ret = margo_respond(h, &out);
	if (ret != HG_SUCCESS)
		log_error("%s (respond): %s", diag, HG_Error_to_string(ret));
destroy:
	ret = margo_destroy(h);
	if (ret != HG_SUCCESS)
		log_error("%s (destroy): %s", diag, HG_Error_to_string(ret));

	if (out.err == KV_ERR_SERVER_DOWN)
		ring_start_election();
	fs_server_rpc_end((void *)inode_read_rdma, diag);
}
DEFINE_MARGO_RPC_HANDLER(inode_read_rdma)
#endif

struct fs_readdir_arg {
	char path[PATH_MAX];
	int n, size, pathlen;
	struct shash *hash;
	fs_file_info_t *fi;
};

static void
free_fs_readdir_arg(struct fs_readdir_arg *a)
{
	int i;

	for (i = 0; i < a->n; ++i)
		free(a->fi[i].name);
	free(a->fi);
	shash_free(a->hash);
}

static void
fs_add_ventry(void *name, size_t size, void **d, void *arg)
{
	struct fs_readdir_arg *a = arg;
	int *data = (int *)d;
	fs_file_info_t *tfi;
	static const char diag[] = "fs_add_ventry";

	if (*data == 2)
		return;

	if (a->n >= a->size) {
		tfi = realloc(a->fi, sizeof(a->fi[0]) * a->size * 2);
		if (tfi == NULL) {
			log_error("%s: no memory", diag);
			return;
		}
		a->fi = tfi;
		a->size *= 2;
	}
	a->fi[a->n].name = strndup(name, size);
	if (a->fi[a->n].name == NULL) {
		log_error("%s: no memory", diag);
		return;
	}
	memset(&a->fi[a->n].sb, 0, sizeof(a->fi[a->n].sb));
	a->fi[a->n].sb.mode = S_IFDIR | CHFS_S_IFREP;
	++a->n;
}

static void
fs_add_entry(const char *name, struct inode *ino, struct fs_readdir_arg *a,
	int is_rep)
{
	fs_file_info_t *tfi;
	const char *s = name;
	int *data;
	static const char diag[] = "fs_add_entry";

	while (*s && *s != '/')
		++s;
	if (*s == '/') {
		data = (int *)shash_get(a->hash, name, s - name);
		if (*data == 0)
			*data = 1;
		return;
	} else if (S_ISDIR(ino->mode)) {
		data = (int *)shash_get(a->hash, name, strlen(name));
		*data = 2;
	}

	if (ino->msize != fs_msize)
		return;		/* metadata size mismatch */

	if (a->n >= a->size) {
		tfi = realloc(a->fi, sizeof(a->fi[0]) * a->size * 2);
		if (tfi == NULL) {
			log_error("%s: no memory", diag);
			return;
		}
		a->fi = tfi;
		a->size *= 2;
	}
	a->fi[a->n].name = strdup(name);
	if (a->fi[a->n].name == NULL) {
		log_error("%s: no memory", diag);
		return;
	}
	memset(&a->fi[a->n].sb, 0, sizeof(a->fi[a->n].sb));
	a->fi[a->n].sb.uid = ino->uid;
	a->fi[a->n].sb.gid = ino->gid;
	a->fi[a->n].sb.mode = ino->mode;
	if (is_rep)
		a->fi[a->n].sb.mode |= CHFS_S_IFREP;
	a->fi[a->n].sb.size = ino->size;
	a->fi[a->n].sb.mtime = ino->mtime;
	a->fi[a->n].sb.ctime = ino->ctime;
	++a->n;
}

int
fs_readdir_cb(const char *key, size_t key_size, const char *value,
	size_t value_size, void *arg)
{
	struct fs_readdir_arg *a = arg;
	int ksize = strlen(key);
	struct inode *ino = (struct inode *)value;

	if (ksize + 1 == key_size && a->pathlen < ksize &&
		strncmp(a->path, key, a->pathlen) == 0 &&
		!(ino->flags & CHFS_FS_CACHE))
		fs_add_entry(key + a->pathlen, ino, a,
			!ring_list_is_in_charge(key, key_size));
	return (0);
}

#define HASH_SIZE	16381

static void
inode_readdir(hg_handle_t h)
{
	hg_string_t path;
	struct fs_readdir_arg a;
	fs_readdir_out_t out;
	hg_return_t ret;
	static const char diag[] = "inode_readdir RPC";

	fs_server_rpc_begin((void *)inode_readdir, diag);
	ret = margo_get_input(h, &path);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_input): %s", diag, HG_Error_to_string(ret));
		goto destroy;
	}
	log_debug("%s: path=%s", diag, path);

	memset(&out, 0, sizeof(out));
	a.n = 0;
	a.size = 1000;
	a.hash = shash_make(HASH_SIZE);
	a.fi = malloc(sizeof(a.fi[0]) * a.size);
	if (a.hash == NULL || a.fi == NULL) {
		log_error("%s: no memory", diag);
		out.err = KV_ERR_NO_MEMORY;
		goto free_input;
	}
	a.pathlen = strlen(path);
	if (a.pathlen > PATH_MAX - 2) {
		log_error("%s: too long name: %s (%d)", diag, path, a.pathlen);
		out.err = KV_ERR_TOO_LONG;
		goto free_input;
	}
	strcpy(a.path, path);
	if (a.pathlen > 0 && a.path[a.pathlen - 1] != '/') {
		a.path[a.pathlen++] = '/';
		a.path[a.pathlen] = '\0';
	}
	out.err = kv_get_all_cb(fs_readdir_cb, &a);
	if (out.err == KV_SUCCESS) {
		shash_operate(a.hash, fs_add_ventry, &a);
		out.n = a.n;
		out.fi = a.fi;
	}
free_input:
	ret = margo_free_input(h, &path);
	if (ret != HG_SUCCESS)
		log_error("%s (free_input): %s", diag, HG_Error_to_string(ret));

	ret = margo_respond(h, &out);
	if (ret != HG_SUCCESS)
		log_error("%s (respond): %s", diag, HG_Error_to_string(ret));
	free_fs_readdir_arg(&a);
destroy:
	ret = margo_destroy(h);
	if (ret != HG_SUCCESS)
		log_error("%s (destroy): %s", diag, HG_Error_to_string(ret));
	fs_server_rpc_end((void *)inode_readdir, diag);
}
DEFINE_MARGO_RPC_HANDLER(inode_readdir)

/*
 * GPU (CUDA) support for local pmemkv/devdax backend.
 *
 * Since devdax is NOT a POSIX file descriptor, cuFile cannot be used.
 * Instead, we use CUDA IPC to access the client's GPU buffer:
 * 1. Client sends cudaIpcMemHandle_t via RPC
 * 2. Server opens GPU memory via cudaIpcOpenMemHandle (local only)
 * 3. Server reads/writes pmemkv value into host buffer
 * 4. Server uses cudaMemcpy(Async) between pmem host memory and GPU ptr
 * 5. Optionally try cudaHostRegister for pmem memory for better performance
 */

#ifdef CHFS_HAVE_CUDA

/* Size of cudaIpcMemHandle_t is 64 bytes */
#define CUDA_IPC_HANDLE_SIZE 64

/*
 * Callback argument for GPU read operation.
 * Reads pmemkv value and copies to GPU via cudaMemcpy.
 */
struct read_gpu_cb_arg {
	void *gpu_ptr;		/* GPU memory pointer (from IPC) */
	size_t value_size;	/* requested/actual size */
	size_t offset;		/* offset within value */
	int err;		/* CUDA error if any */
	void *stream;		/* optional CUDA stream */
};

/*
 * Callback for kv_get_cb that copies pmemkv value to GPU memory.
 */
static void
read_gpu_cb(const char *value, size_t value_size, void *arg)
{
	struct read_gpu_cb_arg *a = arg;
	char *v = (char *)value;
	struct inode *inode = (struct inode *)v;
	cudaError_t cerr;
	size_t copy_size;
	int registered = 0;
	static const char diag[] = "read_gpu_cb";

	/* Adjust value_size based on inode size */
	if (value_size > fs_msize + inode->size)
		value_size = fs_msize + inode->size;
	if (a->offset >= value_size) {
		a->value_size = 0;
		return;
	}
	value_size -= a->offset;
	if (value_size > a->value_size)
		value_size = a->value_size;
	if (value_size == 0) {
		a->value_size = 0;
		return;
	}

	v += a->offset;
	copy_size = value_size;

	/*
	 * Try to register pmem memory with CUDA for better DMA performance.
	 * This may fail if the memory is already registered or not suitable,
	 * but that's okay - we fall back to regular cudaMemcpy.
	 */
	cerr = cudaHostRegister(v, copy_size, cudaHostRegisterDefault);
	if (cerr == cudaSuccess) {
		registered = 1;
		log_debug("%s: registered pmem memory %p size %zu",
		    diag, v, copy_size);
	} else {
		log_debug("%s: cudaHostRegister failed (%d), using direct copy",
		    diag, (int)cerr);
	}

	/* Copy from pmem host memory to GPU */
	if (a->stream != NULL) {
		cerr = cudaMemcpyAsync(a->gpu_ptr, v, copy_size,
		    cudaMemcpyHostToDevice, (cudaStream_t)a->stream);
		if (cerr == cudaSuccess) {
			cerr = cudaStreamSynchronize((cudaStream_t)a->stream);
		}
	} else {
		cerr = cudaMemcpy(a->gpu_ptr, v, copy_size,
		    cudaMemcpyHostToDevice);
	}

	if (registered) {
		cudaHostUnregister(v);
	}

	if (cerr != cudaSuccess) {
		log_error("%s: cudaMemcpy failed (%d)", diag, (int)cerr);
		a->err = KV_ERR_UNKNOWN;
		a->value_size = 0;
		return;
	}

	a->value_size = copy_size;
	a->err = KV_SUCCESS;
}

/*
 * GPU read handler for pmemkv backend.
 * Receives CUDA IPC handle, opens GPU memory, reads from pmemkv,
 * and copies data to GPU using cudaMemcpy.
 *
 * Input: fs_gpu_read_in_t containing key, IPC handle, size, offset
 * Output: kv_get_rdma_out_t with error and actual size
 */
static void
inode_read_gpu_kv(hg_handle_t h)
{
	hg_return_t ret;
	fs_gpu_read_in_t in;
	kv_get_rdma_out_t out;
	char *target;
	cudaIpcMemHandle_t ipc_handle;
	void *gpu_ptr = NULL;
	void *gpu_base = NULL;
	struct read_gpu_cb_arg a;
	int index;
	cudaError_t cerr;
	int old_device = -1;
	int restore_device = 0;
	static const char diag[] = "inode_read_gpu_kv RPC";

	fs_server_rpc_begin((void *)inode_read_gpu_kv, diag);
	memset(&out, 0, sizeof(out));
	ret = margo_get_input(h, &in);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_input): %s", diag, HG_Error_to_string(ret));
		goto destroy;
	}
	index = key_index(in.key.v, in.key.s);
	log_debug("%s: key=%s index=%d size=%zu offset=%zu", diag,
	    (char *)in.key.v, index, (size_t)in.value_size, (size_t)in.offset);

	out.value_size = in.value_size;
	if (out.value_size == 0) {
		out.err = KV_SUCCESS;
		goto free_input;
	}

	/* Check size limit to prevent DoS */
	if (in.value_size > CHFS_MAX_GPU_IO_SIZE) {
		log_error("%s: size %zu exceeds limit", diag,
		    (size_t)in.value_size);
		out.err = KV_ERR_INVALID_ARG;
		goto free_input;
	}

	/* Check if this is a local operation */
	target = ring_list_lookup(in.key.v, in.key.s);
	if (target && strcmp(self, target) != 0) {
		/*
		 * GPU IPC only works for local operations.
		 * For remote, the client should use bounce buffer path.
		 */
		log_error("%s: GPU IPC requires local server", diag);
		out.err = KV_ERR_NOT_SUPPORTED;
		free(target);
		goto free_input;
	}
	free(target);

	/* Extract CUDA IPC handle from input */
	if (in.ipc_handle.s != CUDA_IPC_HANDLE_SIZE) {
		log_error("%s: invalid IPC handle size %zu", diag,
		    (size_t)in.ipc_handle.s);
		out.err = KV_ERR_GPU_IPC_OPEN;
		goto free_input;
	}
	memcpy(&ipc_handle, in.ipc_handle.v, CUDA_IPC_HANDLE_SIZE);

	/* Set CUDA device before opening IPC handle (required for multi-GPU) */
	cerr = cudaGetDevice(&old_device);
	if (cerr != cudaSuccess) {
		log_error("%s: cudaGetDevice failed (%d)", diag, (int)cerr);
		out.err = KV_ERR_UNKNOWN;
		goto free_input;
	}
	cerr = cudaSetDevice(in.cuda_device);
	if (cerr != cudaSuccess) {
		log_error("%s: cudaSetDevice(%d) failed (%d)", diag,
		    in.cuda_device, (int)cerr);
		out.err = KV_ERR_UNKNOWN;
		goto free_input;
	}
	restore_device = 1;

	/* Open GPU memory from IPC handle */
	cerr = cudaIpcOpenMemHandle(&gpu_ptr, ipc_handle,
	    cudaIpcMemLazyEnablePeerAccess);
	if (cerr != cudaSuccess) {
		log_error("%s: cudaIpcOpenMemHandle failed (%d)", diag,
		    (int)cerr);
		out.err = KV_ERR_UNKNOWN;
		goto restore_device;
	}

	/* Save base pointer before applying offset */
	gpu_base = gpu_ptr;
	/* Apply GPU buffer offset */
	gpu_ptr = (char *)gpu_ptr + in.gpu_offset;

	/* Prepare callback argument */
	a.gpu_ptr = gpu_ptr;
	a.offset = in.offset + fs_msize;
	a.value_size = in.value_size;
	a.err = KV_SUCCESS;
	a.stream = NULL;  /* Use synchronous copy */

	/* Read from pmemkv and copy to GPU */
	kv_lock(in.key.v, in.key.s, diag, in.value_size, in.offset);
	out.err = kv_get_cb(in.key.v, in.key.s, read_gpu_cb, &a);
	if (out.err == KV_ERR_NO_ENTRY) {
		char *bdata = backend_read_cache_local(
		    in.key.v, in.key.s, in.chunk_size, NULL, NULL);
		if (bdata != NULL) {
			free(bdata);
			out.err = kv_get_cb(in.key.v, in.key.s, read_gpu_cb, &a);
		}
	}
	kv_unlock(in.key.v, in.key.s);

	if (out.err == KV_SUCCESS && a.err != KV_SUCCESS)
		out.err = a.err;
	if (out.err == KV_SUCCESS)
		out.value_size = a.value_size;

	/* Close IPC handle using base pointer */
	cerr = cudaIpcCloseMemHandle(gpu_base);
	if (cerr != cudaSuccess) {
		log_error("%s: cudaIpcCloseMemHandle failed (%d)", diag,
		    (int)cerr);
	}
	gpu_base = NULL;

	if (out.err != KV_SUCCESS && out.err != KV_ERR_NO_ENTRY)
		log_error("%s: %s:%d: %s", diag, (char *)in.key.v, index,
		    kv_err_string(out.err));

restore_device:
	if (restore_device) {
		cerr = cudaSetDevice(old_device);
		if (cerr != cudaSuccess) {
			log_error("%s: cudaSetDevice(%d) restore failed (%d)",
			    diag, old_device, (int)cerr);
			out.err = KV_ERR_UNKNOWN;
		}
	}
free_input:
	ret = margo_free_input(h, &in);
	if (ret != HG_SUCCESS)
		log_error("%s (free_input): %s", diag, HG_Error_to_string(ret));

	ret = margo_respond(h, &out);
	if (ret != HG_SUCCESS)
		log_error("%s (respond): %s", diag, HG_Error_to_string(ret));
destroy:
	ret = margo_destroy(h);
	if (ret != HG_SUCCESS)
		log_error("%s (destroy): %s", diag, HG_Error_to_string(ret));

	fs_server_rpc_end((void *)inode_read_gpu_kv, diag);
}
DEFINE_MARGO_RPC_HANDLER(inode_read_gpu_kv)

/*
 * GPU write handler for pmemkv backend.
 * Receives CUDA IPC handle, opens GPU memory, copies data from GPU,
 * and writes to pmemkv using kv_update.
 *
 * Input: fs_gpu_write_in_t containing key, IPC handle, size, offset
 * Output: kv_get_rdma_out_t with error and actual size
 */
static void
inode_write_gpu_kv(hg_handle_t h)
{
	hg_return_t ret;
	fs_gpu_write_in_t in;
	kv_get_rdma_out_t out;
	char *target;
	cudaIpcMemHandle_t ipc_handle;
	void *gpu_ptr = NULL;
	void *gpu_base = NULL;
	void *host_buf = NULL;
	cudaError_t cerr;
	int old_device = -1;
	int restore_device = 0;
	int index;
	static const char diag[] = "inode_write_gpu_kv RPC";

	fs_server_rpc_begin((void *)inode_write_gpu_kv, diag);
	memset(&out, 0, sizeof(out));
	ret = margo_get_input(h, &in);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_input): %s", diag, HG_Error_to_string(ret));
		goto destroy;
	}
	index = key_index(in.key.v, in.key.s);
	log_debug("%s: key=%s index=%d size=%zu offset=%zu", diag,
	    (char *)in.key.v, index, (size_t)in.value_size, (size_t)in.offset);

	out.value_size = in.value_size;
	if (out.value_size == 0) {
		out.err = KV_SUCCESS;
		goto free_input;
	}

	/* Check if this is a local operation */
	target = ring_list_lookup(in.key.v, in.key.s);
	if (target && strcmp(self, target) != 0) {
		/*
		 * GPU IPC only works for local operations.
		 * For remote, the client should use bounce buffer path.
		 */
		log_error("%s: GPU IPC requires local server", diag);
		out.err = KV_ERR_NOT_SUPPORTED;
		free(target);
		goto free_input;
	}
	free(target);

	/* Extract CUDA IPC handle from input */
	if (in.ipc_handle.s != CUDA_IPC_HANDLE_SIZE) {
		log_error("%s: invalid IPC handle size %zu", diag,
		    (size_t)in.ipc_handle.s);
		out.err = KV_ERR_GPU_IPC_OPEN;
		goto free_input;
	}
	memcpy(&ipc_handle, in.ipc_handle.v, CUDA_IPC_HANDLE_SIZE);

	/* Check size limit to prevent DoS */
	if (in.value_size > CHFS_MAX_GPU_IO_SIZE) {
		log_error("%s: size %zu exceeds limit", diag,
		    (size_t)in.value_size);
		out.err = KV_ERR_INVALID_ARG;
		goto free_input;
	}

	/* Set CUDA device before opening IPC handle (required for multi-GPU) */
	cerr = cudaGetDevice(&old_device);
	if (cerr != cudaSuccess) {
		log_error("%s: cudaGetDevice failed (%d)", diag, (int)cerr);
		out.err = KV_ERR_UNKNOWN;
		goto free_input;
	}
	cerr = cudaSetDevice(in.cuda_device);
	if (cerr != cudaSuccess) {
		log_error("%s: cudaSetDevice(%d) failed (%d)", diag,
		    in.cuda_device, (int)cerr);
		out.err = KV_ERR_UNKNOWN;
		goto free_input;
	}
	restore_device = 1;

	/* Open GPU memory from IPC handle */
	cerr = cudaIpcOpenMemHandle(&gpu_ptr, ipc_handle,
	    cudaIpcMemLazyEnablePeerAccess);
	if (cerr != cudaSuccess) {
		log_error("%s: cudaIpcOpenMemHandle failed (%d)", diag,
		    (int)cerr);
		out.err = KV_ERR_UNKNOWN;
		goto restore_device;
	}

	/* Save base pointer before applying offset */
	gpu_base = gpu_ptr;
	/* Apply GPU buffer offset */
	gpu_ptr = (char *)gpu_ptr + in.gpu_offset;

	/*
	 * Allocate host buffer for GPU->Host copy.
	 * We copy to host first, then use kv_update to write to pmemkv.
	 */
	host_buf = malloc(in.value_size);
	if (host_buf == NULL) {
		log_error("%s: no memory", diag);
		out.err = KV_ERR_NO_MEMORY;
		goto close_ipc;
	}

	/* Copy from GPU to host buffer */
	cerr = cudaMemcpy(host_buf, gpu_ptr, in.value_size,
	    cudaMemcpyDeviceToHost);
	if (cerr != cudaSuccess) {
		log_error("%s: cudaMemcpy failed (%d)", diag, (int)cerr);
		out.err = KV_ERR_UNKNOWN;
		goto free_buf;
	}

	/* Write to pmemkv and update metadata */
	kv_lock(in.key.v, in.key.s, diag, in.value_size, in.offset);
	{
		struct inode inode;
		size_t inode_size = fs_msize;
		int r;

		/* Get current inode to retrieve size for metadata update */
		r = kv_pget(in.key.v, in.key.s, 0, &inode, &inode_size);
		if (r != KV_SUCCESS) {
			out.err = r;
			kv_unlock(in.key.v, in.key.s);
			log_error("%s: pget failed: %s:%d: %s", diag,
			    (char *)in.key.v, index, kv_err_string(r));
			goto free_buf;
		}

		/* Write data to pmemkv */
		out.err = kv_update(in.key.v, in.key.s, fs_msize + in.offset,
		    host_buf, &out.value_size);
		if (out.err != KV_SUCCESS) {
			kv_unlock(in.key.v, in.key.s);
			log_error("%s: kv_update failed: %s:%d: %s", diag,
			    (char *)in.key.v, index, kv_err_string(out.err));
			goto free_buf;
		}

		/* Update inode metadata (size and mtime) while holding lock */
		r = fs_inode_update_metadata(in.key.v, in.key.s, inode.size,
		    out.value_size, in.offset);
		if (r != KV_SUCCESS) {
			kv_unlock(in.key.v, in.key.s);
			log_error("%s: metadata update failed: %s:%d: %s",
			    diag, (char *)in.key.v, index, kv_err_string(r));
			out.err = r;
			goto free_buf;
		}
	}
	kv_unlock(in.key.v, in.key.s);

free_buf:
	if (host_buf)
		free(host_buf);
close_ipc:
	/* Close IPC handle using base pointer */
	if (gpu_base) {
		cerr = cudaIpcCloseMemHandle(gpu_base);
		if (cerr != cudaSuccess) {
			log_error("%s: cudaIpcCloseMemHandle failed (%d)", diag,
			    (int)cerr);
		}
		gpu_base = NULL;
	}
restore_device:
	if (restore_device) {
		cerr = cudaSetDevice(old_device);
		if (cerr != cudaSuccess) {
			log_error("%s: cudaSetDevice(%d) restore failed (%d)",
			    diag, old_device, (int)cerr);
			out.err = KV_ERR_UNKNOWN;
		}
	}

free_input:
	ret = margo_free_input(h, &in);
	if (ret != HG_SUCCESS)
		log_error("%s (free_input): %s", diag, HG_Error_to_string(ret));

	ret = margo_respond(h, &out);
	if (ret != HG_SUCCESS)
		log_error("%s (respond): %s", diag, HG_Error_to_string(ret));
destroy:
	ret = margo_destroy(h);
	if (ret != HG_SUCCESS)
		log_error("%s (destroy): %s", diag, HG_Error_to_string(ret));

	fs_server_rpc_end((void *)inode_write_gpu_kv, diag);
}
DEFINE_MARGO_RPC_HANDLER(inode_write_gpu_kv)

#endif /* CHFS_HAVE_CUDA */

#ifdef USE_ZERO_COPY_READ_RDMA
static int
copy_all_cb(const char *key, size_t key_size, const char *value,
	size_t value_size, void *arg)
{
	char *target;
	struct fs_stat sb;
	int ret, err;

	memset(&sb, 0, sizeof(sb));
	target = ring_list_lookup(key, key_size);
	ret = fs_rpc_inode_copy_rdma(target, (void *)key, key_size,
		self, &sb, (void *)value, value_size, &err);
	if (ret != HG_SUCCESS) {
		log_error("copy_all_cb (copy_rdma): %s",
				HG_Error_to_string(ret));
		err = KV_ERR_SERVER_DOWN;
	}
	free(target);
	if (err == KV_SUCCESS)
		log_debug("copy_all_cb: %s (%ld)", key, key_size);
	else
		log_error("copy_all_cb: %s (%ld): %s", key, key_size,
				kv_err_string(err));
	return (0);
}

void
inode_copy_all(void)
{
	kv_get_all_cb(copy_all_cb, NULL);
}
#endif
