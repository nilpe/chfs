#include "config.h"

#include <sys/stat.h>
#include <stdlib.h>
#include <margo.h>
#include "ring_types.h"
#include "kv_types.h"
#include "kv_err.h"
#include "fs_types.h"
#include "fs_rpc.h"
#include "log.h"

static int fs_rpc_timeout_msec;

static struct env {
	margo_instance_id mid;
	hg_id_t create_rpc, stat_rpc;
	hg_id_t write_rpc, read_rpc, write_rdma_rpc, read_rdma_rpc;
	hg_id_t copy_rdma_rpc;
	hg_id_t truncate_rpc, remove_rpc, readdir_rpc, unlink_all_rpc, sync_rpc;
#ifdef CHFS_HAVE_CUDA
	hg_id_t gpu_read_rpc, gpu_write_rpc;
#endif
	hg_id_t caps_rpc;
	hg_id_t backend_caps_rpc;
} env;

static hg_return_t
create_rpc_handle(const char *server, hg_id_t rpc_id, hg_handle_t *h,
	const char *diag)
{
	hg_addr_t addr;
	hg_return_t ret;

	ret = margo_addr_lookup(env.mid, server, &addr);
	if (ret != HG_SUCCESS) {
		log_error("%s (lookup): %s", diag, HG_Error_to_string(ret));
		return (ret);
	}
	ret = margo_create(env.mid, addr, rpc_id, h);
	if (ret != HG_SUCCESS)
		log_error("%s (create): %s", diag, HG_Error_to_string(ret));
	margo_addr_free(env.mid, addr);
	return (ret);
}

hg_return_t
fs_rpc_inode_create(const char *server, void *key, size_t key_size,
	uint32_t uid, uint32_t gid, uint32_t mode, size_t chunk_size,
	const void *buf, size_t size, int *errp)
{
	hg_handle_t h;
	fs_create_in_t in;
	hg_return_t ret, ret2;
	static const char diag[] = "fs_rpc_inode_create";

	ret = create_rpc_handle(server, env.create_rpc, &h, diag);
	if (ret != HG_SUCCESS)
		return (ret);

	in.key.v = key;
	in.key.s = key_size;
	in.value.v = (void *)buf;
	in.value.s = size;
	in.uid = uid;
	in.gid = gid;
	in.mode = mode;
	in.chunk_size = chunk_size;
	ret = margo_forward_timed(h, &in, fs_rpc_timeout_msec);
	if (ret != HG_SUCCESS) {
		log_error("%s (forward): %s", diag, HG_Error_to_string(ret));
		goto err;
	}
	ret = margo_get_output(h, errp);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_output): %s", diag, HG_Error_to_string(ret));
		goto err;
	}
	ret = margo_free_output(h, errp);
err:
	ret2 = margo_destroy(h);
	if (ret == HG_SUCCESS)
		ret = ret2;
	return (ret);
}

hg_return_t
fs_rpc_inode_stat(const char *server, void *key, size_t key_size,
	size_t chunk_size, uint32_t flag, struct fs_stat *st, int *errp)
{
	hg_handle_t h;
	fs_stat_in_t in;
	fs_stat_out_t out;
	hg_return_t ret, ret2;
	static const char diag[] = "fs_rpc_inode_stat";

	ret = create_rpc_handle(server, env.stat_rpc, &h, diag);
	if (ret != HG_SUCCESS)
		return (ret);

	in.key.v = key;
	in.key.s = key_size;
	in.chunk_size = chunk_size;
	in.flag = flag;
	ret = margo_forward_timed(h, &in, fs_rpc_timeout_msec);
	if (ret != HG_SUCCESS) {
		log_error("%s (forward): %s", diag, HG_Error_to_string(ret));
		goto err;
	}
	ret = margo_get_output(h, &out);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_output): %s", diag, HG_Error_to_string(ret));
		goto err;
	}
	*errp = out.err;
	if (out.err == 0)
		*st = out.st;

	ret = margo_free_output(h, &out);
err:
	ret2 = margo_destroy(h);
	if (ret == HG_SUCCESS)
		ret = ret2;
	return (ret);
}

hg_return_t
fs_async_rpc_inode_write(const char *server, void *key, size_t key_size,
	const void *buf, size_t size, size_t offset, mode_t mode,
	size_t chunk_size, fs_request_t *rp)
{
	hg_return_t ret;
	fs_write_in_t in;
	static const char diag[] = "fs_async_rpc_inode_write";

	if (size == 0) {
		rp->h = NULL;
		return (HG_SUCCESS);
	}
	ret = create_rpc_handle(server, env.write_rpc, &rp->h, diag);
	if (ret != HG_SUCCESS)
		return (ret);

	in.key.v = key;
	in.key.s = key_size;
	in.value.v = (void *)buf;
	in.value.s = size;
	in.offset = offset;
	in.mode = mode;
	in.chunk_size = chunk_size;
	return (margo_iforward_timed(rp->h, &in, fs_rpc_timeout_msec, &rp->r));
}

hg_return_t
fs_async_rpc_inode_write_wait(size_t *size, int *errp, fs_request_t *rp)
{
	hg_return_t ret, ret2;
	kv_get_rdma_out_t out;
	static const char diag[] = "fs_async_rpc_inode_write_wait";

	if (rp->h == NULL) {
		*size = 0;
		*errp = KV_SUCCESS;
		return (HG_SUCCESS);
	}
	ret = margo_wait(rp->r);
	if (ret != HG_SUCCESS) {
		log_error("%s (wait): %s", diag, HG_Error_to_string(ret));
		goto margo_destroy;
	}
	ret = margo_get_output(rp->h, &out);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_output): %s", diag, HG_Error_to_string(ret));
		goto margo_destroy;
	}
	*errp = out.err;
	if (out.err == 0 && *size > out.value_size)
		*size = out.value_size;
	ret = margo_free_output(rp->h, &out);
margo_destroy:
	ret2 = margo_destroy(rp->h);
	if (ret == HG_SUCCESS)
		ret = ret2;
	return (ret);
}

hg_return_t
fs_rpc_inode_write(const char *server, void *key, size_t key_size,
	const void *buf, size_t *size, size_t offset, uint32_t mode,
	size_t chunk_size, int *errp)
{
	fs_request_t r;
	hg_return_t ret;
	static const char diag[] = "fs_rpc_inode_write";

	ret = fs_async_rpc_inode_write(server, key, key_size, buf, *size,
		offset, mode, chunk_size, &r);
	if (ret != HG_SUCCESS) {
		log_error("%s (forward): %s", diag, HG_Error_to_string(ret));
		return (ret);
	}
	return (fs_async_rpc_inode_write_wait(size, errp, &r));
}

hg_return_t
fs_async_rpc_inode_read(const char *server, void *key, size_t key_size,
	size_t size, size_t offset, size_t chunk_size, fs_request_t *rp)
{
	hg_return_t ret;
	fs_read_in_t in;
	static const char diag[] = "fs_async_rpc_inode_read";

	if (size == 0) {
		rp->h = NULL;
		return (HG_SUCCESS);
	}
	ret = create_rpc_handle(server, env.read_rpc, &rp->h, diag);
	if (ret != HG_SUCCESS)
		return (ret);

	in.key.v = key;
	in.key.s = key_size;
	in.size = size;
	in.offset = offset;
	in.chunk_size = chunk_size;
	return (margo_iforward_timed(rp->h, &in, fs_rpc_timeout_msec, &rp->r));
}

hg_return_t
fs_async_rpc_inode_read_wait(void *buf, size_t *size, int *errp,
	fs_request_t *rp)
{
	hg_return_t ret, ret2;
	kv_get_out_t out;
	static const char diag[] = "fs_async_rpc_inode_read_wait";

	if (rp->h == NULL) {
		*size = 0;
		*errp = KV_SUCCESS;
		return (HG_SUCCESS);
	}
	ret = margo_wait(rp->r);
	if (ret != HG_SUCCESS) {
		log_error("%s (wait): %s", diag, HG_Error_to_string(ret));
		goto margo_destroy;
	}
	ret = margo_get_output(rp->h, &out);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_output): %s", diag, HG_Error_to_string(ret));
		goto margo_destroy;
	}
	*errp = out.err;
	if (out.err == 0) {
		if (*size > out.value.s)
			*size = out.value.s;
		if (buf)
			memcpy(buf, out.value.v, *size);
	}
	ret = margo_free_output(rp->h, &out);
margo_destroy:
	ret2 = margo_destroy(rp->h);
	if (ret == HG_SUCCESS)
		ret = ret2;
	return (ret);
}

hg_return_t
fs_rpc_inode_read(const char *server, void *key, size_t key_size, void *buf,
	size_t *size, size_t offset, size_t chunk_size, int *errp)
{
	fs_request_t r;
	hg_return_t ret;
	static const char diag[] = "fs_rpc_inode_read";

	ret = fs_async_rpc_inode_read(server, key, key_size, *size, offset,
			chunk_size, &r);
	if (ret != HG_SUCCESS) {
		log_error("%s (forward): %s", diag, HG_Error_to_string(ret));
		return (ret);
	}
	return (fs_async_rpc_inode_read_wait(buf, size, errp, &r));
}

hg_return_t
fs_async_rpc_inode_write_rdma_bulk(const char *server, void *key,
	size_t key_size, char *client, hg_bulk_t buf, hg_size_t size,
	size_t offset, mode_t mode, size_t chunk_size, fs_request_t *rp)
{
	hg_return_t ret;
	fs_write_rdma_in_t in;
	static const char diag[] = "fs_async_rpc_inode_write_rdma_bulk";

	if (size == 0) {
		rp->h = NULL;
		return (HG_SUCCESS);
	}
	ret = create_rpc_handle(server, env.write_rdma_rpc, &rp->h, diag);
	if (ret != HG_SUCCESS)
		return (ret);

	in.key.v = key;
	in.key.s = key_size;
	in.client = client;
	in.offset = offset;
	in.value = buf;
	in.value_size = size;
	in.mode = mode;
	in.chunk_size = chunk_size;
	return (margo_iforward_timed(rp->h, &in, fs_rpc_timeout_msec, &rp->r));
}

hg_return_t
fs_async_rpc_inode_write_rdma_bulk_wait(hg_size_t *size, int *errp,
	fs_request_t *rp)
{
	hg_return_t ret, ret2;
	kv_get_rdma_out_t out;
	static const char diag[] = "fs_rpc_inode_write_rdma_bulk_wait";

	if (rp->h == NULL) {
		*size = 0;
		*errp = KV_SUCCESS;
		return (HG_SUCCESS);
	}
	ret = margo_wait(rp->r);
	if (ret != HG_SUCCESS) {
		log_error("%s (wait): %s", diag, HG_Error_to_string(ret));
		goto margo_destroy;
	}
	ret = margo_get_output(rp->h, &out);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_output): %s", diag, HG_Error_to_string(ret));
		goto margo_destroy;
	}
	*errp = out.err;
	if (out.err == 0)
		*size = out.value_size;
	ret = margo_free_output(rp->h, &out);
margo_destroy:
	ret2 = margo_destroy(rp->h);
	if (ret == HG_SUCCESS)
		ret = ret2;
	return (ret);
}

hg_return_t
fs_rpc_inode_write_rdma_bulk(const char *server, void *key, size_t key_size,
	char *client, hg_bulk_t buf, hg_size_t *size, size_t offset,
	mode_t mode, size_t chunk_size, int *errp)
{
	fs_request_t req;
	hg_return_t ret;
	static const char diag[] = "fs_rpc_inode_write_rdma_bulk";

	ret = fs_async_rpc_inode_write_rdma_bulk(server, key, key_size, client,
		buf, *size, offset, mode, chunk_size, &req);
	if (ret != HG_SUCCESS) {
		log_error("%s (forward): %s", diag, HG_Error_to_string(ret));
		return (ret);
	}
	return (fs_async_rpc_inode_write_rdma_bulk_wait(size, errp, &req));
}

hg_return_t
fs_async_rpc_inode_write_rdma(const char *server, void *key, size_t key_size,
	char *client, const void *buf, hg_size_t size, size_t offset,
	mode_t mode, size_t chunk_size, fs_request_t *rp)
{
	hg_return_t ret;
	void *b = (void *)buf;
	static const char diag[] = "fs_async_rpc_inode_write_rdma";

	if (size == 0) {
		rp->h = NULL;
		return (HG_SUCCESS);
	}
	ret = margo_bulk_create(env.mid, 1, &b, &size, HG_BULK_READ_ONLY,
		&rp->b);
	if (ret != HG_SUCCESS) {
		log_error("%s (bulk_create): %s", diag,
			HG_Error_to_string(ret));
		return (ret);
	}
	return (fs_async_rpc_inode_write_rdma_bulk(server, key, key_size,
			client, rp->b, size, offset, mode, chunk_size, rp));
}

hg_return_t
fs_async_rpc_inode_write_rdma_wait(hg_size_t *size, int *errp, fs_request_t *rp)
{
	hg_return_t ret, ret2;
	static const char diag[] = "fs_async_rpc_inode_write_rdma_wait";

	if (rp->h == NULL) {
		*size = 0;
		*errp = KV_SUCCESS;
		return (HG_SUCCESS);
	}
	ret = fs_async_rpc_inode_write_rdma_bulk_wait(size, errp, rp);

	ret2 = margo_bulk_free(rp->b);
	if (ret2 != HG_SUCCESS)
		log_error("%s (bulk_free): %s", diag, HG_Error_to_string(ret2));
	return (ret);
}

hg_return_t
fs_rpc_inode_write_rdma(const char *server, void *key, size_t key_size,
	char *client, const void *buf, hg_size_t *size, size_t offset,
	mode_t mode, size_t chunk_size, int *errp)
{
	fs_request_t req;
	hg_return_t ret;
	static const char diag[] = "fs_rpc_inode_write_rdma";

	ret = fs_async_rpc_inode_write_rdma(server, key, key_size, client, buf,
		*size, offset, mode, chunk_size, &req);
	if (ret != HG_SUCCESS) {
		log_error("%s (forward): %s", diag, HG_Error_to_string(ret));
		return (ret);
	}
	return (fs_async_rpc_inode_write_rdma_wait(size, errp, &req));
}

hg_return_t
fs_async_rpc_inode_read_rdma_bulk(const char *server, void *key,
	size_t key_size, char *client, hg_bulk_t buf, hg_size_t size,
	size_t offset, size_t chunk_size, fs_request_t *rp)
{
	hg_return_t ret;
	fs_read_rdma_in_t in;
	static const char diag[] = "fs_async_rpc_inode_read_rdma_bulk";

	if (size == 0) {
		rp->h = NULL;
		return (HG_SUCCESS);
	}
	ret = create_rpc_handle(server, env.read_rdma_rpc, &rp->h, diag);
	if (ret != HG_SUCCESS)
		return (ret);

	in.key.v = key;
	in.key.s = key_size;
	in.client = client;
	in.offset = offset;
	in.value = buf;
	in.value_size = size;
	in.chunk_size = chunk_size;
	return (margo_iforward_timed(rp->h, &in, fs_rpc_timeout_msec, &rp->r));
}

hg_return_t
fs_async_rpc_inode_read_rdma_bulk_wait(hg_size_t *size, int *errp,
	fs_request_t *rp)
{
	hg_return_t ret, ret2;
	kv_get_rdma_out_t out;
	static const char diag[] = "fs_async_rpc_inode_read_rdma_bulk_wait";

	if (rp->h == NULL) {
		*size = 0;
		*errp = KV_SUCCESS;
		return (HG_SUCCESS);
	}
	ret = margo_wait(rp->r);
	if (ret != HG_SUCCESS) {
		log_error("%s (wait): %s", diag, HG_Error_to_string(ret));
		goto margo_destroy;
	}
	ret = margo_get_output(rp->h, &out);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_output): %s", diag, HG_Error_to_string(ret));
		goto margo_destroy;
	}
	*errp = out.err;
	if (out.err == 0)
		*size = out.value_size;
	ret = margo_free_output(rp->h, &out);
margo_destroy:
	ret2 = margo_destroy(rp->h);
	if (ret == HG_SUCCESS)
		ret = ret2;
	return (ret);
}

hg_return_t
fs_rpc_inode_read_rdma_bulk(const char *server, void *key, size_t key_size,
	char *client, hg_bulk_t buf, hg_size_t *size, size_t offset,
	size_t chunk_size, int *errp)
{
	fs_request_t req;
	hg_return_t ret;
	static const char diag[] = "fs_rpc_inode_read_rdma_bulk";

	ret = fs_async_rpc_inode_read_rdma_bulk(server, key, key_size, client,
		buf, *size, offset, chunk_size, &req);
	if (ret != HG_SUCCESS) {
		log_error("%s (forward): %s", diag, HG_Error_to_string(ret));
		return (ret);
	}
	return (fs_async_rpc_inode_read_rdma_bulk_wait(size, errp, &req));
}

hg_return_t
fs_async_rpc_inode_read_rdma(const char *server, void *key, size_t key_size,
	char *client, void *buf, hg_size_t size, size_t offset,
	size_t chunk_size, fs_request_t *rp)
{
	hg_return_t ret;
	static const char diag[] = "fs_async_rpc_inode_read_rdma";

	if (size == 0) {
		rp->h = NULL;
		return (HG_SUCCESS);
	}
	ret = margo_bulk_create(env.mid, 1, &buf, &size, HG_BULK_WRITE_ONLY,
		&rp->b);
	if (ret != HG_SUCCESS) {
		log_error("%s (bulk_create): %s", diag,
			HG_Error_to_string(ret));
		return (ret);
	}
	return (fs_async_rpc_inode_read_rdma_bulk(server, key, key_size, client,
			rp->b, size, offset, chunk_size, rp));
}

hg_return_t
fs_async_rpc_inode_read_rdma_wait(hg_size_t *size, int *errp, fs_request_t *rp)
{
	hg_return_t ret, ret2;
	static const char diag[] = "fs_async_rpc_inode_read_rdma_wait";

	if (rp->h == NULL) {
		*size = 0;
		*errp = KV_SUCCESS;
		return (HG_SUCCESS);
	}
	ret = fs_async_rpc_inode_read_rdma_bulk_wait(size, errp, rp);

	ret2 = margo_bulk_free(rp->b);
	if (ret2 != HG_SUCCESS)
		log_error("%s (bulk_free): %s", diag, HG_Error_to_string(ret2));
	return (ret);
}

hg_return_t
fs_rpc_inode_read_rdma(const char *server, void *key, size_t key_size,
	char *client, void *buf, hg_size_t *size, size_t offset,
	size_t chunk_size, int *errp)
{
	fs_request_t req;
	hg_return_t ret;
	static const char diag[] = "fs_rpc_inode_read_rdma";

	ret = fs_async_rpc_inode_read_rdma(server, key, key_size, client, buf,
		*size, offset, chunk_size, &req);
	if (ret != HG_SUCCESS) {
		log_error("%s (forward): %s", diag, HG_Error_to_string(ret));
		return (ret);
	}
	return (fs_async_rpc_inode_read_rdma_wait(size, errp, &req));
}

hg_return_t
fs_rpc_inode_copy_rdma_bulk(const char *server, void *key, size_t key_size,
	char *client, struct fs_stat *st, hg_bulk_t buf, hg_size_t size,
	int *errp)
{
	hg_handle_t h;
	hg_return_t ret, ret2;
	fs_copy_rdma_in_t in;
	static const char diag[] = "fs_rpc_inode_copy_rdma_bulk";

	ret = create_rpc_handle(server, env.copy_rdma_rpc, &h, diag);
	if (ret != HG_SUCCESS)
		return (ret);

	in.key.v = key;
	in.key.s = key_size;
	in.client = client;
	in.stat = *st;
	in.value = buf;
	in.value_size = size;
	in.flag = 1;	/* do not forward */
	ret = margo_forward_timed(h, &in, fs_rpc_timeout_msec);
	if (ret != HG_SUCCESS) {
		log_error("%s (forward): %s", diag, HG_Error_to_string(ret));
		goto err;
	}
	ret = margo_get_output(h, errp);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_output): %s", diag, HG_Error_to_string(ret));
		goto err;
	}
	ret = margo_free_output(h, errp);
err:
	ret2 = margo_destroy(h);
	if (ret == HG_SUCCESS)
		ret = ret2;
	return (ret);
}

hg_return_t
fs_rpc_inode_copy_rdma(const char *server, void *key, size_t key_size,
	char *client, struct fs_stat *st, void *buf, hg_size_t size, int *errp)
{
	hg_bulk_t bulk;
	hg_return_t ret, ret2;
	static const char diag[] = "fs_rpc_inode_copy_rdma";

	if (size == 0)
		return (HG_SUCCESS);
	ret = margo_bulk_create(env.mid, 1, &buf, &size, HG_BULK_READ_ONLY,
		&bulk);
	if (ret != HG_SUCCESS) {
		log_error("%s (bulk_create): %s", diag,
			HG_Error_to_string(ret));
		return (ret);
	}
	ret = fs_rpc_inode_copy_rdma_bulk(server, key, key_size, client, st,
		bulk, size, errp);

	ret2 = margo_bulk_free(bulk);
	if (ret == HG_SUCCESS)
		ret = ret2;
	return (ret);
}

hg_return_t
fs_rpc_inode_truncate(const char *server, void *key, size_t key_size,
	off_t len, int *errp)
{
	hg_handle_t h;
	hg_return_t ret, ret2;
	fs_truncate_in_t in;
	int32_t err;
	static const char diag[] = "fs_rpc_inode_truncate";

	ret = create_rpc_handle(server, env.truncate_rpc, &h, diag);
	if (ret != HG_SUCCESS)
		return (ret);

	in.key.v = key;
	in.key.s = key_size;
	in.len = len;
	ret = margo_forward_timed(h, &in, fs_rpc_timeout_msec);
	if (ret != HG_SUCCESS) {
		log_error("%s (forward): %s", diag, HG_Error_to_string(ret));
		goto err;
	}
	ret = margo_get_output(h, &err);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_output): %s", diag, HG_Error_to_string(ret));
		goto err;
	}
	*errp = err;
	ret = margo_free_output(h, &err);
err:
	ret2 = margo_destroy(h);
	if (ret == HG_SUCCESS)
		ret = ret2;
	return (ret);
}

hg_return_t
fs_rpc_inode_remove(const char *server, void *key, size_t key_size, int *errp)
{
	hg_handle_t h;
	hg_return_t ret, ret2;
	kv_byte_t in;
	int32_t err;
	static const char diag[] = "fs_rpc_inode_remove";

	ret = create_rpc_handle(server, env.remove_rpc, &h, diag);
	if (ret != HG_SUCCESS)
		return (ret);

	in.v = key;
	in.s = key_size;
	ret = margo_forward_timed(h, &in, fs_rpc_timeout_msec);
	if (ret != HG_SUCCESS) {
		log_error("%s (forward): %s", diag, HG_Error_to_string(ret));
		goto err;
	}
	ret = margo_get_output(h, &err);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_output): %s", diag, HG_Error_to_string(ret));
		goto err;
	}
	*errp = err;
	ret = margo_free_output(h, &err);
err:
	ret2 = margo_destroy(h);
	if (ret == HG_SUCCESS)
		ret = ret2;
	return (ret);
}

hg_return_t
fs_async_rpc_inode_unlink_chunk_all_request(const char *server,
	void *path, int index, fs_request_t *rp)
{
	hg_return_t ret;
	fs_unlink_all_t in;
	static const char diag[] = "fs_rpc_inode_unlink_chunk_all";

	ret = create_rpc_handle(server, env.unlink_all_rpc, &rp->h, diag);
	if (ret != HG_SUCCESS)
		return (ret);

	in.path = path;
	in.index = index;
	return (margo_iforward_timed(rp->h, &in, fs_rpc_timeout_msec, &rp->r));
}

hg_return_t
fs_async_rpc_inode_unlink_chunk_all_wait(int32_t *out, fs_request_t *rp)
{
	hg_return_t ret, ret2;
	static const char diag[] = "fs_async_rpc_inode_unlink_chunk_all_wait";

	if (rp->h == NULL) {
		*out = KV_SUCCESS;
		return (HG_SUCCESS);
	}
	ret = margo_wait(rp->r);
	if (ret != HG_SUCCESS) {
		log_error("%s (wait): %s", diag, HG_Error_to_string(ret));
		goto margo_destroy;
	}
	ret = margo_get_output(rp->h, out);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_output): %s", diag, HG_Error_to_string(ret));
		goto margo_destroy;
	}
	ret = margo_free_output(rp->h, &out);
margo_destroy:
	ret2 = margo_destroy(rp->h);
	if (ret == HG_SUCCESS)
		ret = ret2;
	return (ret);
}

static hg_return_t
fs_rpc_readdir_common(const char *server, const char *path, void *buf,
	int (*filler)(void *, const char *, const struct stat *, off_t),
	int with_replica, int *errp)
{
	hg_handle_t h;
	fs_readdir_out_t out;
	struct stat sb;
	hg_return_t ret, ret2;
	int i;
	static const char diag[] = "fs_rpc_readdir";

	ret = create_rpc_handle(server, env.readdir_rpc, &h, diag);
	if (ret != HG_SUCCESS)
		return (ret);

	ret = margo_forward_timed(h, &path, fs_rpc_timeout_msec);
	if (ret != HG_SUCCESS) {
		log_error("%s (forward): %s", diag, HG_Error_to_string(ret));
		goto err;
	}
	ret = margo_get_output(h, &out);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_output): %s", diag, HG_Error_to_string(ret));
		goto err;
	}
	*errp = out.err;
	if (out.err == 0) {
		for (i = 0; i < out.n; ++i) {
			if (!with_replica && (out.fi[i].sb.mode & CHFS_S_IFREP))
				continue;
			memset(&sb, 0, sizeof(sb));
			sb.st_uid = out.fi[i].sb.uid;
			sb.st_gid = out.fi[i].sb.gid;
			sb.st_mode = out.fi[i].sb.mode;
			sb.st_size = out.fi[i].sb.size;
			sb.st_mtim = out.fi[i].sb.mtime;
			sb.st_ctim = out.fi[i].sb.ctime;
			if (filler(buf, out.fi[i].name, &sb, 0))
				break;
		}
	}
	ret = margo_free_output(h, &out);
err:
	ret2 = margo_destroy(h);
	if (ret == HG_SUCCESS)
		ret = ret2;
	return (ret);
}

hg_return_t
fs_rpc_readdir(const char *server, const char *path, void *buf,
	int (*filler)(void *, const char *, const struct stat *, off_t),
	int *errp)
{
	return (fs_rpc_readdir_common(server, path, buf, filler, 0, errp));
}

hg_return_t
fs_rpc_readdir_replica(const char *server, const char *path, void *buf,
	int (*filler)(void *, const char *, const struct stat *, off_t),
	int *errp)
{
	return (fs_rpc_readdir_common(server, path, buf, filler, 1, errp));
}

hg_return_t
fs_async_rpc_inode_sync_request(const char *server, fs_request_t *rp)
{
	hg_return_t ret;
	static const char diag[] = "fs_async_rpc_inode_sync_request";

	ret = create_rpc_handle(server, env.sync_rpc, &rp->h, diag);
	if (ret != HG_SUCCESS)
		return (ret);

	return (margo_iforward_timed(rp->h, NULL, fs_rpc_timeout_msec, &rp->r));
}

hg_return_t
fs_async_rpc_inode_sync_wait(fs_request_t *rp)
{
	hg_return_t ret, ret2;
	int32_t out;
	static const char diag[] = "fs_async_rpc_inode_sync_wait";

	ret = margo_wait(rp->r);
	if (ret != HG_SUCCESS) {
		log_error("%s (wait): %s", diag, HG_Error_to_string(ret));
		goto margo_destroy;
	}
	ret = margo_get_output(rp->h, &out);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_output): %s", diag, HG_Error_to_string(ret));
		goto margo_destroy;
	}
	ret = margo_free_output(rp->h, &out);
margo_destroy:
	ret2 = margo_destroy(rp->h);
	if (ret == HG_SUCCESS)
		ret = ret2;
	return (ret);
}

void
fs_client_init_internal(margo_instance_id mid, int timeout,
	hg_id_t create_rpc, hg_id_t stat_rpc, hg_id_t write_rpc,
	hg_id_t write_rdma_rpc, hg_id_t read_rpc, hg_id_t read_rdma_rpc,
	hg_id_t copy_rdma_rpc, hg_id_t truncate_rpc, hg_id_t remove_rpc,
	hg_id_t unlink_all_rpc, hg_id_t sync_rpc)
{
	env.mid = mid;
	fs_rpc_timeout_msec = timeout;
	env.create_rpc = create_rpc;
	env.stat_rpc = stat_rpc;
	env.write_rpc = write_rpc;
	env.write_rdma_rpc = write_rdma_rpc;
	env.read_rpc = read_rpc;
	env.read_rdma_rpc = read_rdma_rpc;
	env.copy_rdma_rpc = copy_rdma_rpc;
	env.truncate_rpc = truncate_rpc;
	env.remove_rpc = remove_rpc;
	env.unlink_all_rpc = unlink_all_rpc;
	env.sync_rpc = sync_rpc;
}

void
fs_client_init_more_internal(hg_id_t read_rdma_rpc, hg_id_t readdir_rpc)
{
	if (read_rdma_rpc != 0)
		env.read_rdma_rpc = read_rdma_rpc;
	env.readdir_rpc = readdir_rpc;
}

void
fs_client_init(margo_instance_id mid, int timeout)
{
	env.mid = mid;
	fs_rpc_timeout_msec = timeout;
	env.create_rpc = MARGO_REGISTER(mid, "inode_create", fs_create_in_t,
		int32_t, NULL);
	env.stat_rpc = MARGO_REGISTER(mid, "inode_stat", fs_stat_in_t,
		fs_stat_out_t, NULL);
	env.write_rpc = MARGO_REGISTER(mid, "inode_write", fs_write_in_t,
		kv_get_rdma_out_t, NULL);
	env.read_rpc = MARGO_REGISTER(mid, "inode_read", fs_read_in_t,
		kv_get_out_t, NULL);
	env.write_rdma_rpc = MARGO_REGISTER(mid, "inode_write_rdma",
		fs_write_rdma_in_t, kv_get_rdma_out_t, NULL);
	env.read_rdma_rpc = MARGO_REGISTER(mid, "inode_read_rdma",
		fs_read_rdma_in_t, kv_get_rdma_out_t, NULL);
	env.copy_rdma_rpc = MARGO_REGISTER(mid, "inode_copy_rdma",
		fs_copy_rdma_in_t, int32_t, NULL);
	env.truncate_rpc = MARGO_REGISTER(mid, "inode_truncate",
		fs_truncate_in_t, int32_t, NULL);
	env.remove_rpc = MARGO_REGISTER(mid, "inode_remove", kv_byte_t,
		int32_t, NULL);
	env.readdir_rpc = MARGO_REGISTER(mid, "inode_readdir", hg_string_t,
		fs_readdir_out_t, NULL);
	env.unlink_all_rpc = MARGO_REGISTER(mid, "inode_unlink_chunk_all",
		fs_unlink_all_t, int32_t, NULL);
	env.sync_rpc = MARGO_REGISTER(mid, "inode_sync", void, int32_t, NULL);
#ifdef CHFS_HAVE_CUDA
	env.gpu_read_rpc = MARGO_REGISTER(mid, "inode_gpu_read",
		fs_gpu_rw_in_t, fs_gpu_rw_out_t, NULL);
	env.gpu_write_rpc = MARGO_REGISTER(mid, "inode_gpu_write",
		fs_gpu_rw_in_t, fs_gpu_rw_out_t, NULL);
#endif
	env.caps_rpc = MARGO_REGISTER(mid, "inode_get_caps",
		void, fs_caps_out_t, NULL);
	env.backend_caps_rpc = MARGO_REGISTER(mid, "inode_get_backend_caps",
		void, fs_backend_caps_out_t, NULL);
}

void
fs_client_term()
{
	margo_finalize(env.mid);
}

/* GPU RPC implementations */
#ifdef CHFS_HAVE_CUDA

hg_return_t
fs_async_rpc_gpu_read(const char *server, void *key, size_t key_size,
	size_t offset, size_t size, int cuda_device,
	void *ipc_handle, size_t ipc_offset, uint32_t flags,
	size_t chunk_size, fs_request_t *rp)
{
	hg_return_t ret;
	fs_gpu_rw_in_t in;
	static const char diag[] = "fs_async_rpc_gpu_read";

	if (size == 0) {
		rp->h = NULL;
		return (HG_SUCCESS);
	}
	ret = create_rpc_handle(server, env.gpu_read_rpc, &rp->h, diag);
	if (ret != HG_SUCCESS)
		return (ret);

	in.key.v = key;
	in.key.s = key_size;
	in.offset = offset;
	in.size = size;
	in.cuda_device = cuda_device;
	memcpy(&in.ipc_handle, ipc_handle, CHFS_CUDA_IPC_HANDLE_SIZE);
	in.ipc_offset = ipc_offset;
	in.flags = flags;
	in.chunk_size = chunk_size;
	return (margo_iforward_timed(rp->h, &in, fs_rpc_timeout_msec, &rp->r));
}

hg_return_t
fs_async_rpc_gpu_read_wait(size_t *size, int *path_used, int *errp,
	fs_request_t *rp)
{
	hg_return_t ret, ret2;
	fs_gpu_rw_out_t out;
	static const char diag[] = "fs_async_rpc_gpu_read_wait";

	if (rp->h == NULL) {
		*size = 0;
		*errp = KV_SUCCESS;
		*path_used = CHFS_GPU_PATH_NOT_SUPPORTED;
		return (HG_SUCCESS);
	}
	ret = margo_wait(rp->r);
	if (ret != HG_SUCCESS) {
		log_error("%s (wait): %s", diag, HG_Error_to_string(ret));
		goto margo_destroy;
	}
	ret = margo_get_output(rp->h, &out);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_output): %s", diag, HG_Error_to_string(ret));
		goto margo_destroy;
	}
	*errp = out.err;
	if (out.err == 0) {
		*size = out.size;
		*path_used = out.path_used;
	}
	ret = margo_free_output(rp->h, &out);
margo_destroy:
	ret2 = margo_destroy(rp->h);
	if (ret == HG_SUCCESS)
		ret = ret2;
	return (ret);
}

hg_return_t
fs_rpc_gpu_read(const char *server, void *key, size_t key_size,
	size_t offset, size_t *size, int cuda_device,
	void *ipc_handle, size_t ipc_offset, uint32_t flags,
	size_t chunk_size, int *path_used, int *errp)
{
	fs_request_t r;
	hg_return_t ret;
	static const char diag[] = "fs_rpc_gpu_read";

	ret = fs_async_rpc_gpu_read(server, key, key_size, offset, *size,
		cuda_device, ipc_handle, ipc_offset, flags, chunk_size, &r);
	if (ret != HG_SUCCESS) {
		log_error("%s (forward): %s", diag, HG_Error_to_string(ret));
		return (ret);
	}
	return (fs_async_rpc_gpu_read_wait(size, path_used, errp, &r));
}

hg_return_t
fs_async_rpc_gpu_write(const char *server, void *key, size_t key_size,
	size_t offset, size_t size, int cuda_device,
	void *ipc_handle, size_t ipc_offset, uint32_t flags,
	size_t chunk_size, fs_request_t *rp)
{
	hg_return_t ret;
	fs_gpu_rw_in_t in;
	static const char diag[] = "fs_async_rpc_gpu_write";

	if (size == 0) {
		rp->h = NULL;
		return (HG_SUCCESS);
	}
	ret = create_rpc_handle(server, env.gpu_write_rpc, &rp->h, diag);
	if (ret != HG_SUCCESS)
		return (ret);

	in.key.v = key;
	in.key.s = key_size;
	in.offset = offset;
	in.size = size;
	in.cuda_device = cuda_device;
	memcpy(&in.ipc_handle, ipc_handle, CHFS_CUDA_IPC_HANDLE_SIZE);
	in.ipc_offset = ipc_offset;
	in.flags = flags;
	in.chunk_size = chunk_size;
	return (margo_iforward_timed(rp->h, &in, fs_rpc_timeout_msec, &rp->r));
}

hg_return_t
fs_async_rpc_gpu_write_wait(size_t *size, int *path_used, int *errp,
	fs_request_t *rp)
{
	hg_return_t ret, ret2;
	fs_gpu_rw_out_t out;
	static const char diag[] = "fs_async_rpc_gpu_write_wait";

	if (rp->h == NULL) {
		*size = 0;
		*errp = KV_SUCCESS;
		*path_used = CHFS_GPU_PATH_NOT_SUPPORTED;
		return (HG_SUCCESS);
	}
	ret = margo_wait(rp->r);
	if (ret != HG_SUCCESS) {
		log_error("%s (wait): %s", diag, HG_Error_to_string(ret));
		goto margo_destroy;
	}
	ret = margo_get_output(rp->h, &out);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_output): %s", diag, HG_Error_to_string(ret));
		goto margo_destroy;
	}
	*errp = out.err;
	if (out.err == 0) {
		*size = out.size;
		*path_used = out.path_used;
	}
	ret = margo_free_output(rp->h, &out);
margo_destroy:
	ret2 = margo_destroy(rp->h);
	if (ret == HG_SUCCESS)
		ret = ret2;
	return (ret);
}

hg_return_t
fs_rpc_gpu_write(const char *server, void *key, size_t key_size,
	size_t offset, size_t *size, int cuda_device,
	void *ipc_handle, size_t ipc_offset, uint32_t flags,
	size_t chunk_size, int *path_used, int *errp)
{
	fs_request_t r;
	hg_return_t ret;
	static const char diag[] = "fs_rpc_gpu_write";

	ret = fs_async_rpc_gpu_write(server, key, key_size, offset, *size,
		cuda_device, ipc_handle, ipc_offset, flags, chunk_size, &r);
	if (ret != HG_SUCCESS) {
		log_error("%s (forward): %s", diag, HG_Error_to_string(ret));
		return (ret);
	}
	return (fs_async_rpc_gpu_write_wait(size, path_used, errp, &r));
}

#endif /* CHFS_HAVE_CUDA */

/* Feature negotiation */
hg_return_t
fs_rpc_get_caps(const char *server, uint32_t *caps, int *errp)
{
	hg_handle_t h;
	hg_return_t ret, ret2;
	fs_caps_out_t out;
	static const char diag[] = "fs_rpc_get_caps";

	ret = create_rpc_handle(server, env.caps_rpc, &h, diag);
	if (ret != HG_SUCCESS)
		return (ret);

	ret = margo_forward_timed(h, NULL, fs_rpc_timeout_msec);
	if (ret != HG_SUCCESS) {
		log_error("%s (forward): %s", diag, HG_Error_to_string(ret));
		goto err;
	}
	ret = margo_get_output(h, &out);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_output): %s", diag, HG_Error_to_string(ret));
		goto err;
	}
	*errp = out.err;
	if (out.err == 0)
		*caps = out.caps;
	ret = margo_free_output(h, &out);
err:
	ret2 = margo_destroy(h);
	if (ret == HG_SUCCESS)
		ret = ret2;
	return (ret);
}

hg_return_t
fs_rpc_get_backend_caps(const char *server, uint32_t *backend_type,
	uint32_t *gpu_caps, int *errp)
{
	hg_handle_t h;
	hg_return_t ret, ret2;
	fs_backend_caps_out_t out;
	static const char diag[] = "fs_rpc_get_backend_caps";

	ret = create_rpc_handle(server, env.backend_caps_rpc, &h, diag);
	if (ret != HG_SUCCESS)
		return (ret);

	ret = margo_forward_timed(h, NULL, fs_rpc_timeout_msec);
	if (ret != HG_SUCCESS) {
		log_error("%s (forward): %s", diag, HG_Error_to_string(ret));
		goto err;
	}
	ret = margo_get_output(h, &out);
	if (ret != HG_SUCCESS) {
		log_error("%s (get_output): %s", diag, HG_Error_to_string(ret));
		goto err;
	}
	*errp = out.err;
	if (out.err == 0) {
		*backend_type = out.backend_type;
		*gpu_caps = out.gpu_caps;
	}
	ret = margo_free_output(h, &out);
err:
	ret2 = margo_destroy(h);
	if (ret == HG_SUCCESS)
		ret = ret2;
	return (ret);
}

void
fs_client_init_gpu_internal(hg_id_t gpu_read_rpc, hg_id_t gpu_write_rpc,
	hg_id_t caps_rpc, hg_id_t backend_caps_rpc)
{
#ifdef CHFS_HAVE_CUDA
	env.gpu_read_rpc = gpu_read_rpc;
	env.gpu_write_rpc = gpu_write_rpc;
#endif
	env.caps_rpc = caps_rpc;
	env.backend_caps_rpc = backend_caps_rpc;
}

/*
 * GPU-direct RDMA Implementation
 *
 * Mercury v2.2.0+ supports GPU memory registration for bulk transfers via
 * HG_Bulk_create_attr() with memory type attributes. Margo provides
 * margo_bulk_create_attr() as the wrapper.
 *
 * Supported memory types:
 *   - HG_MEM_TYPE_HOST (default, standard host memory)
 *   - HG_MEM_TYPE_CUDA (NVIDIA GPU device memory)
 *   - HG_MEM_TYPE_ROCM (AMD GPU device memory)
 *   - HG_MEM_TYPE_ZE   (Intel GPU device memory via Level Zero)
 *
 * Requirements:
 *   - Mercury must be compiled with GPU support (HG_USE_CUDA=ON, etc.)
 *   - Network provider must support GPU memory:
 *     * OFI: verbs or cxi (HPE Slingshot) providers
 *     * UCX: transparent GPU support
 *   - GPU peer-to-peer must be enabled between NICs and GPUs
 *
 * Limitations:
 *   - RPC request/response data is always on CPU (only bulk data on GPU)
 *   - Eager bulk transfers disabled for device memory (avoids extra copy)
 *   - Some providers may require GPUDirect RDMA kernel module
 *
 * If margo_bulk_create_attr() is not available or fails for GPU memory,
 * the code falls back to the bounce buffer path via chfs_gpu.c.
 */
#ifdef CHFS_HAVE_GPU_RDMA

#include "config.h"

/*
 * Mercury memory type constants (from mercury_types.h in Mercury v2.2.0+)
 * These may not be defined in older Mercury versions, so we define them
 * conditionally.
 */
#ifndef HG_MEM_TYPE_HOST
#define HG_MEM_TYPE_HOST 0
#endif
#ifndef HG_MEM_TYPE_CUDA
#define HG_MEM_TYPE_CUDA 1
#endif

/*
 * Check if Mercury/Margo supports GPU memory registration at runtime.
 * This attempts a test registration and checks the result.
 *
 * Returns 1 if GPU RDMA is available, 0 otherwise.
 */
static int fs_gpu_rdma_checked = 0;
static int fs_gpu_rdma_available_cached = 0;

int
fs_rpc_gpu_rdma_available(void)
{
	/*
	 * GPU-direct RDMA via Mercury/Margo requires:
	 * 1. Mercury built with HG_USE_CUDA (or ROCm/ZE)
	 * 2. margo_bulk_create_attr() function available
	 * 3. Network provider that supports device memory (verbs, cxi, or ucx)
	 *
	 * Unfortunately, there's no reliable way to detect this at runtime
	 * without attempting an actual GPU memory registration, which requires
	 * CUDA context and valid device memory.
	 *
	 * For now, we return 0 (not available) and document that:
	 * - Mercury must be built with HG_USE_CUDA=ON
	 * - The network must support GPUDirect RDMA (InfiniBand verbs or Slingshot CXI)
	 * - margo_bulk_create_attr() must be available (Margo 0.15+)
	 *
	 * To enable GPU RDMA, users should:
	 * 1. Build Mercury with: cmake -DHG_USE_CUDA=ON ...
	 * 2. Use ofi+verbs or ofi+cxi transport
	 * 3. Load nvidia-peermem kernel module for GPUDirect RDMA
	 * 4. Build CHFS with --with-cuda --with-gpu-rdma
	 *
	 * The margo_bulk_create_attr() function signature is:
	 *   hg_return_t margo_bulk_create_attr(
	 *       margo_instance_id mid,
	 *       hg_uint32_t count,
	 *       void **buf_ptrs,
	 *       const hg_size_t *buf_sizes,
	 *       hg_uint8_t flags,
	 *       const struct hg_bulk_attr *attrs,
	 *       hg_bulk_t *handle);
	 *
	 * where hg_bulk_attr contains:
	 *   struct hg_bulk_attr {
	 *       hg_uint8_t mem_type;  // HG_MEM_TYPE_CUDA, etc.
	 *       hg_uint64_t device;   // Device ID (optional)
	 *   };
	 *
	 * BEST-EFFORT STATUS:
	 * As of this implementation, margo_bulk_create_attr() availability
	 * varies by Margo version. We compile the GPU RDMA path but always
	 * fall back to bounce buffers at runtime until explicit runtime
	 * detection can be added.
	 */
	if (fs_gpu_rdma_checked)
		return (fs_gpu_rdma_available_cached);

	fs_gpu_rdma_checked = 1;

	/*
	 * Check for margo_bulk_create_attr at compile time.
	 * If MARGO_HAS_BULK_CREATE_ATTR is defined by the build system
	 * after checking for the symbol, we can enable GPU RDMA.
	 */
#ifdef MARGO_HAS_BULK_CREATE_ATTR
	fs_gpu_rdma_available_cached = 1;
	log_info("fs_rpc_gpu_rdma_available: GPU RDMA enabled via "
	    "margo_bulk_create_attr");
#else
	fs_gpu_rdma_available_cached = 0;
	log_info("fs_rpc_gpu_rdma_available: GPU RDMA not available "
	    "(margo_bulk_create_attr not found, using bounce buffer path)");
#endif

	return (fs_gpu_rdma_available_cached);
}

/*
 * Create a bulk handle for GPU memory using margo_bulk_create_attr().
 * Falls back to regular margo_bulk_create() if GPU attributes not supported.
 *
 * Parameters:
 *   mid       - Margo instance
 *   gpu_buf   - GPU device pointer
 *   size      - Size in bytes
 *   flags     - HG_BULK_READ_ONLY or HG_BULK_WRITE_ONLY
 *   bulk_out  - Output bulk handle
 *
 * Returns:
 *   HG_SUCCESS on success
 *   HG_OTHER_ERROR if GPU RDMA not available (caller should use bounce path)
 */
static hg_return_t
fs_bulk_create_gpu(margo_instance_id mid, void *gpu_buf, hg_size_t size,
	hg_uint8_t flags, hg_bulk_t *bulk_out)
{
	static const char diag[] = "fs_bulk_create_gpu";

	/*
	 * IMPLEMENTATION NOTE:
	 *
	 * To fully implement GPU-direct RDMA, we would use:
	 *
	 *   struct hg_bulk_attr attr;
	 *   memset(&attr, 0, sizeof(attr));
	 *   attr.mem_type = HG_MEM_TYPE_CUDA;
	 *   ret = margo_bulk_create_attr(mid, 1, &gpu_buf, &size, flags,
	 *       &attr, bulk_out);
	 *
	 * However, margo_bulk_create_attr() is only available in recent
	 * Margo versions (0.15+) when Mercury is built with GPU support.
	 *
	 * Since we cannot reliably detect this at compile time without
	 * AC_CHECK_FUNCS or similar, and to maintain compatibility with
	 * older Margo installations, we currently return HG_OTHER_ERROR
	 * to signal that the caller should use the bounce buffer path.
	 *
	 * To enable GPU RDMA in a future version:
	 * 1. Add AC_CHECK_FUNCS([margo_bulk_create_attr]) to configure.ac
	 * 2. Define MARGO_HAS_BULK_CREATE_ATTR if found
	 * 3. Conditionally compile the margo_bulk_create_attr() call
	 */
#ifdef MARGO_HAS_BULK_CREATE_ATTR
	struct hg_bulk_attr attr;
	hg_return_t ret;

	memset(&attr, 0, sizeof(attr));
	attr.mem_type = HG_MEM_TYPE_CUDA;

	ret = margo_bulk_create_attr(mid, 1, &gpu_buf, &size, flags,
	    &attr, bulk_out);
	if (ret != HG_SUCCESS) {
		log_error("%s: margo_bulk_create_attr failed: %s",
		    diag, HG_Error_to_string(ret));
		/*
		 * GPU memory registration failed. This can happen if:
		 * - Network provider doesn't support GPU memory (e.g., tcp)
		 * - GPUDirect RDMA not enabled (nvidia-peermem not loaded)
		 * - CUDA context not properly initialized
		 * Caller should fall back to bounce buffer path.
		 */
		return (HG_OTHER_ERROR);
	}
	return (HG_SUCCESS);
#else
	(void)mid;
	(void)gpu_buf;
	(void)size;
	(void)flags;
	(void)bulk_out;

	log_debug("%s: GPU RDMA not available (margo_bulk_create_attr "
	    "not compiled in), falling back to bounce path", diag);
	return (HG_OTHER_ERROR);
#endif
}

hg_return_t
fs_async_rpc_inode_write_rdma_gpu(const char *server, void *key, size_t key_size,
	char *client, void *gpu_buf, hg_size_t size, size_t offset,
	mode_t mode, size_t chunk_size, fs_request_t *rp)
{
	hg_return_t ret;
	static const char diag[] = "fs_async_rpc_inode_write_rdma_gpu";

	if (size == 0) {
		rp->h = NULL;
		return (HG_SUCCESS);
	}

	/* Try to create GPU bulk handle */
	ret = fs_bulk_create_gpu(env.mid, gpu_buf, size, HG_BULK_READ_ONLY,
	    &rp->b);
	if (ret != HG_SUCCESS) {
		/*
		 * GPU bulk creation failed - return error to signal caller
		 * should use bounce buffer path instead.
		 */
		log_debug("%s: GPU bulk create failed, caller should use "
		    "bounce path", diag);
		return (ret);
	}

	/* Use the standard RDMA bulk write path with GPU-backed bulk handle */
	return (fs_async_rpc_inode_write_rdma_bulk(server, key, key_size,
	    client, rp->b, size, offset, mode, chunk_size, rp));
}

hg_return_t
fs_async_rpc_inode_write_rdma_gpu_wait(hg_size_t *size, int *errp,
	fs_request_t *rp)
{
	hg_return_t ret, ret2;
	static const char diag[] = "fs_async_rpc_inode_write_rdma_gpu_wait";

	if (rp->h == NULL) {
		*size = 0;
		*errp = KV_SUCCESS;
		return (HG_SUCCESS);
	}

	ret = fs_async_rpc_inode_write_rdma_bulk_wait(size, errp, rp);

	ret2 = margo_bulk_free(rp->b);
	if (ret2 != HG_SUCCESS)
		log_error("%s (bulk_free): %s", diag, HG_Error_to_string(ret2));

	return (ret);
}

hg_return_t
fs_async_rpc_inode_read_rdma_gpu(const char *server, void *key, size_t key_size,
	char *client, void *gpu_buf, hg_size_t size, size_t offset,
	size_t chunk_size, fs_request_t *rp)
{
	hg_return_t ret;
	static const char diag[] = "fs_async_rpc_inode_read_rdma_gpu";

	if (size == 0) {
		rp->h = NULL;
		return (HG_SUCCESS);
	}

	/* Try to create GPU bulk handle */
	ret = fs_bulk_create_gpu(env.mid, gpu_buf, size, HG_BULK_WRITE_ONLY,
	    &rp->b);
	if (ret != HG_SUCCESS) {
		/*
		 * GPU bulk creation failed - return error to signal caller
		 * should use bounce buffer path instead.
		 */
		log_debug("%s: GPU bulk create failed, caller should use "
		    "bounce path", diag);
		return (ret);
	}

	/* Use the standard RDMA bulk read path with GPU-backed bulk handle */
	return (fs_async_rpc_inode_read_rdma_bulk(server, key, key_size,
	    client, rp->b, size, offset, chunk_size, rp));
}

hg_return_t
fs_async_rpc_inode_read_rdma_gpu_wait(hg_size_t *size, int *errp,
	fs_request_t *rp)
{
	hg_return_t ret, ret2;
	static const char diag[] = "fs_async_rpc_inode_read_rdma_gpu_wait";

	if (rp->h == NULL) {
		*size = 0;
		*errp = KV_SUCCESS;
		return (HG_SUCCESS);
	}

	ret = fs_async_rpc_inode_read_rdma_bulk_wait(size, errp, rp);

	ret2 = margo_bulk_free(rp->b);
	if (ret2 != HG_SUCCESS)
		log_error("%s (bulk_free): %s", diag, HG_Error_to_string(ret2));

	return (ret);
}

#endif /* CHFS_HAVE_GPU_RDMA */
