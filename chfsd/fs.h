struct fs_stat;
struct dirent;
struct stat;

void fs_inode_init(char *db_dir, int niothreads);
int fs_inode_create(char *key, size_t key_size, uint32_t uid, uint32_t gid,
	uint32_t mode, size_t chunk_size, const void *buf, size_t size);
int fs_inode_create_stat(char *key, size_t key_size, struct fs_stat *st,
	const void *buf, size_t size);
int fs_inode_stat(char *key, size_t key_size, uint32_t, struct fs_stat *stat);
int fs_inode_utimensat(char *key, size_t key_size, struct timespec times[2]);
int fs_inode_write(char *key, size_t key_size, const void *buf,
	size_t *size, off_t offset, uint32_t mode, size_t chunk_size);
int fs_inode_read(char *key, size_t key_size, void *buf, size_t *size,
	off_t offset);
int fs_inode_update_metadata(char *key, size_t key_size, size_t current_size,
	size_t write_size, off_t offset);
int fs_inode_truncate(char *key, size_t key_size, off_t len);
int fs_inode_remove(char *key, size_t key_size);
int fs_inode_unlink_chunk_all(char *path, int index);
int fs_inode_readdir(char *path,
	void (*cb)(struct dirent *, struct stat *, void *), void *arg);

int fs_inode_flush(void *key, size_t key_size);
int fs_inode_flush_enq(void *key, size_t key_size);

/* GPU I/O vtable pattern for backend abstraction */
#ifdef CHFS_HAVE_CUDA
/*
 * GPU I/O operations vtable
 * Each backend (POSIX, KV) provides its own implementation
 */
struct fs_gpu_ops {
	int (*gpu_read)(char *key, size_t key_size, void *ipc_handle,
		size_t ipc_offset, size_t *size, off_t offset,
		size_t chunk_size, int cuda_device, int *path_used);
	int (*gpu_write)(char *key, size_t key_size, void *ipc_handle,
		size_t ipc_offset, size_t *size, off_t offset,
		uint32_t emode, size_t chunk_size, int cuda_device,
		int *path_used);
};

/* Register backend-specific GPU operations */
void fs_gpu_ops_register(const struct fs_gpu_ops *ops);

/* Get current GPU operations (returns NULL if not registered) */
const struct fs_gpu_ops *fs_gpu_ops_get(void);
#endif

/* Get backend type (POSIX or PMEMKV) - implemented by each backend */
uint32_t fs_server_get_backend_type(void);
