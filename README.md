# CHFS - Parallel caching file system for node-local storages

CHFS is a parallel caching file system that is created instantly using node-local storage, such as persistent memory and NVMe SSD, across multiple compute nodes.  It leverages the performance of persistent memory with a persistent in-memory key-value store pmemkv.  For NVMe SSDs, it uses a POSIX I/F.  CHFS leverages RDMA for high performance data access.

CHFS provides a caching mechanism against a backend parallel file system.  Files in the backend parallel file system are automatically cached on demand or manually staged-in.  Output files are automatically flushed by I/O-aware flushing that maximizes the performance of CHFS.

## Quick installation steps

### Install development kits and required tools

```console
# apt install gcc g++ automake cmake libtool pkgconf \
    rdma-core librdmacm-dev \
    libfuse-dev fuse pandoc \
    git python3 bzip2 xz-utils vim
```

### Install Spack

```console
% git clone -c feature.manyFiles=true --depth 1 https://github.com/spack/spack.git
% . spack/share/spack/setup-env.sh
```

For details, see <https://spack.readthedocs.io/>

### Install Mochi-margo

```console
% git clone https://github.com/mochi-hpc/mochi-spack-packages.git
% spack repo add mochi-spack-packages
% spack external find autoconf automake libtool cmake m4 rdma-core pkgconf
% spack install mochi-margo ^mercury~boostsys ^libfabric fabrics=rxm,sockets,tcp,udp,verbs
```

For details, see <https://mochi.readthedocs.io/>

### Install CHFS

```console
% git clone https://github.com/otatebe/chfs.git
% cd chfs
% spack load mochi-margo
% autoreconf -i
% ./configure [--prefix=PREFIX] [--enable-zero-copy-read-rdma]
% make
# make install
```

If you use the pmemkv backend, install [pmemkv](https://github.com/pmem/pmemkv) and specify `--with-pmemkv` in configure.

### Building with GPU support

For GPU Direct Storage (GDS) support, configure with CUDA and optionally cuFile:

```console
% ./configure [--prefix=PREFIX] --with-cuda [--with-cufile]
```

- `--with-cuda` - Enable CUDA support for GPU memory handling
- `--with-cufile` - Enable NVIDIA GPUDirect Storage via cuFile (requires `--with-cuda`)

When built with CUDA support, the library provides GPU-aware I/O functions that can transfer data directly between GPU memory and CHFS storage.

## Quick installation steps by Spack

### Install development kits and required tools

see above

### Install Spack

see above

### Install CHFS

```console
% git clone https://github.com/tsukuba-hpcs/spack-packages
% spack repo add spack-packages
% spack external find autoconf automake libtool cmake m4 rdma-core pkgconf libfuse
% spack install chfs~pmemkv ^mercury~boostsys
```

To use chfs, `spack load chfs` is required.

## How to create file system

### Create CHFS

```console
% eval `chfsctl [-h hostfile] [-p verbs] [-c /dev/dax0.0] [-b /back/end/path] [-m /mount/point] start`
```

This executes chfsd servers and mounts the CHFS at /mount/point on hosts specified by the hostfile.  The -p option specifies a communication protocol.  The -c option specifies a devdax device or a scratch directory on each host.

The backend directory typically in a parallel file system can be specified by the -b option.  Files in the backend directory can be transparently accessed at the CHFS mount directory when the -m option is specified.  If all files in the backend file system need to be accessed, you can specify / as a backend directory.  For efficient access, files can be staged-in by `chstagein` command beforehand.  This is an example to stage-in all files in the backend directory.

```console
% cd /back/end/path
% find . | xargs [ mpirun ... ] chstagein
```

`chstagein` can be executed with and without mpirun.  The output files will be flushed automatically to the backend directory.  It is possible to ensure flushing all dirty files by `chfs_sync()` or `chfsctl stop`.

The -m option specifies the mount directory of CHFS.  When this option is specified, the subdirectory of CHFS that is the same directory as the mount directory is mounted.  That is, files in CHFS can be accessed using the same directory path by POSIX I/F via chfuse and CHFS APIs.

For devdax device, a pmem obj pool should be created with the layout pmemkv by `pmempool create -l pmemkv obj /dev/dax0.0`.  For user-level access, the permission of the device should be modified, and bad block check should be disabled by `pmempool feature --disable CHECK_BAD_BLOCKS /dev/dax0.0`.

chfsctl outputs the setting of CHFS_SERVER, CHFS_BACKEND_PATH, and CHFS_SUBDIR_PATH environment variables, which are used to execute chfuse and CHFS commands.

For details, see [manual page of chfsctl](doc/chfsctl.1.md).

### Mount the CHFS

CHFS is mounted by the -m option of chfsctl command.  If you need to mount it on other hosts, chfuse command is used;

```console
% chfuse -o direct_io /mount/point
```

When you want to mount the subdirectory of CHFS the same way chfsctl mounts, use subdir module like this.

```console
% export CHFS_SUBDIR_PATH=/mount/point
% chfuse -o direct_io,modules=subdir,subdir=$CHFS_SUBDIR_PATH $CHFS_SUBDIR_PATH
```

CHFS_SERVER and other environment variables, which are the output of chfsctl command, should be defined.

For details, see [manual page of chfuse](doc/chfuse.1.md).

## POSIX interface for CHFS

POSIX programs can access CHFS using CHFS-zpoline interception library without source-code modification and without mounting CHFS by chfuse.

### Install CHFS-zpoline

```console
% git clone --recursive https://github.com/otatebe/chfs-zpoline.git
% cd chfs-zpoline
% autoreconf -i
% ./configure [--prefix=PREFIX]
% make
# make install
```

### How to use CHFS-zpoline

When using CHFS-zpoline, CHFS is virtually mounted on /chfs, or / when specifying cached directories using LIBZPDIRS.  When LIBZPDIRS is specified, files in the specified directories are hooked.  Also you can access CHFS by a relative path.

```console
% sudo sysctl vm.mmap_min_addr=0
% export LIBZPHOOK=$PREFIX/lib/libcz.so
% export LIBZPDIRS="$PWD /data"
% LD_PRELOAD=$PREFIX/lib/libzpoline.so program ...
```

## CHFS commands

- [chlist(1)](doc/chlist.1.md) - list CHFS servers
- [chmkdir(1)](doc/chmkdir.1.md) - create a directory in CHFS
- [chrmdir(1)](doc/chrmdir.1.md) - remove a directory in CHFS
- [chfind(1)](doc/chfind.1.md) - search for files in CHFS
- [chstagein(1)](doc/chstagein.1.md) - stage-in files to CHFS

## Environment variable

- CHFS_SERVER - server addresses separated by ','
- CHFS_BACKEND_PATH - backend path
- CHFS_CHUNK_SIZE - chunk size
- CHFS_ASYNC_ACCESS - set 1 to enable asynchronous accesses
- CHFS_BUF_SIZE - buffer size
- CHFS_LOOKUP_LOCAL - set 1 to connect to a local chfsd only
- CHFS_LOOKUP_RELAY_GROUP - group number for relayed connections to chfsd
- CHFS_LOOKUP_RELAY_GROUP_AUTO - set 1 for setting group number automatically for relayed connections to chfsd
- CHFS_RDMA_THRESH - RDMA transfer is used when the size is larger than CHFS_RDMA_THRESH
- CHFS_RPC_TIMEOUT_MSEC - RPC timeout in milliseconds
- CHFS_NODE_LIST_CACHE_TIMEOUT - node list cache timeout in seconds
- CHFS_LOG_PRIORITY - maximum log priority to report

### GPU I/O environment variables

When CHFS is built with `--with-cuda`, the following environment variables control GPU I/O behavior:

- CHFS_GPU_IO - set 1 to enable GPU I/O paths (default: 0)
- CHFS_GPU_IO_POLICY - I/O path selection policy (default: auto)
  - `auto` - automatically select best available path
  - `gds` - prefer GPUDirect Storage (local cuFile)
  - `rdma` - prefer GPU RDMA for remote access
  - `bounce` - always use bounce buffers (safest, works everywhere)
- CHFS_GPU_REQUIRE_ODIRECT - set 1 to require O_DIRECT for GDS (default: 0)
  - **Recommended for optimal GDS performance** - see "Optimizing GPU Direct Storage" below
- CHFS_GPU_ALIGN - alignment requirement in bytes for GPU I/O (default: 4096)
- CHFS_GPU_STATS - set 1 to enable GPU I/O statistics collection (default: 0)
- CHFS_GPU_LOG_LEVEL - debug log level 0-5 (default: 0)

#### Optimizing GPU Direct Storage (GDS) Performance

NVIDIA cuFile/GDS achieves optimal performance when using O_DIRECT mode to bypass the kernel page cache. Without O_DIRECT, the bounce buffer fallback path pollutes the page cache with data that will only be used once, potentially evicting more useful cached data.

**Recommended configuration for GDS:**

```bash
# Enable O_DIRECT for GPU I/O operations
export CHFS_GPU_REQUIRE_ODIRECT=1
```

**Important notes:**

1. **Filesystem support**: O_DIRECT requires filesystem support. Most modern filesystems (ext4, XFS, NVMe) support it, but some network filesystems may not.

2. **Alignment requirements**: O_DIRECT requires properly aligned I/O (typically 512 bytes for block devices, 4096 bytes for some filesystems). CHFS handles alignment automatically, but performance is best when chunk sizes are multiples of 4096 bytes.

3. **Automatic fallback**: If O_DIRECT fails (e.g., filesystem doesn't support it), CHFS will automatically fall back to buffered I/O with a warning message.

4. **Page cache mitigation**: Even without O_DIRECT, CHFS attempts to reduce page cache pollution by calling `posix_fadvise(POSIX_FADV_DONTNEED)` after bounce buffer operations.

**Performance impact:**

- With O_DIRECT: Maximum GDS performance, no page cache pollution
- Without O_DIRECT: Reduced performance due to extra kernel copy, potential cache pollution

#### Expected behavior per backend

| Policy | Local POSIX + cuFile | Local pmemkv | Remote |
|--------|---------------------|--------------|--------|
| auto   | GDS direct I/O | pmem memcpy | RDMA or bounce |
| gds    | GDS direct I/O | fallback to bounce | fallback to bounce |
| rdma   | pmem memcpy | pmem memcpy | GPU RDMA |
| bounce | bounce buffer | bounce buffer | bounce buffer |

The bounce buffer path works universally but involves an extra memory copy through pinned host memory.

When you use pmemkv, devdax is desirable.  When you use fsdax, the following environment variable is recommended to touch every page of the persistent memory pool, while the start up time of chfsd becomes slow.

- PMEMOBJ_CONF="prefault.at_open=1;prefault.at_create=1"

## Open MPI with CHFS ADIO

ROMIO ADIO for CHFS is available.  With the ROMIO ADIO for CHFS, MPI-IO applications can access CHFS without any source code modification.  You can access CHFS by chfs:$MDIR/path/name or by specifying 'ROMIO_FSTYPE_FORCE=chfs:', where $MDIR is a mount directory of CHFS.

### Installation

```console
% apt install gfortran bzip2 flex libpmix-dev libnl-3-dev libibverbs-dev
% wget https://download.open-mpi.org/release/open-mpi/v4.1/openmpi-4.1.8.tar.bz2
% tar xfp openmpi-4.1.8.tar.bz2
% cd openmpi-4.1.8
% wget https://raw.githubusercontent.com/otatebe/chfs/cache/dev/ompi/ad_chfs.patch
% patch -p1 < ad_chfs.patch
% (cd ompi/mca/io/romio321/romio/ && ./autogen.sh)
% mkdir build && cd build
% ../configure --enable-mpirun-prefix-by-default --with-pmix=/usr/lib/x86_64-linux-gnu/pmix2 --with-io-romio-flags=--with-file-system=chfs+ufs+testfs
% make -j $(nproc)
# make install
```

### Install CHFS again with MPI for parallel find and parallel stage-in

```console
% cd chfs
% ./configure [--prefix=PREFIX] [--enable-zero-copy-read-rdma]
% make
# make install
```

### How to use

```console
% mpirun --mca io romio321 -x CHFS_SERVER -x CHFS_BACKEND_PATH -x CHFS_SUBDIR_PATH ...
```

## IOR and mdtest

### Installation

```console
% git clone https://github.com/hpc/ior.git
% cd ior
% ./bootstrap
% ./configure [--prefix=PREFIX]
% make
# make install
```

### How to use

```console
% mpirun -x CHFS_SERVER -x CHFS_BACKEND_PATH -x CHFS_SUBDIR_PATH ior -a CHFS [--chfs.chunk_size=SIZE]
```

Large chunk size, i.e. 1 MiB, should be specified for best performance.  If you are using Open MPI with CHFS ADIO, it is possible to use the MPIIO backend by `-a MPIIO` with `chfs:$MDIR/file` or with '-x ROMIO_FSTYPE_FORCE=chfs:' and a relative path, where $MDIR is a mount directory of CHFS.  If you are using CHFS-zpoline, it is possible to use POSIX backend with a relative path or /chfs$MDIR/file.

## CHFS API

The following APIs are supported.

```c
int chfs_init(const char *server);
int chfs_initialized();
int chfs_term();
int chfs_term_without_sync();
int chfs_size();
const char *chfs_version();
void chfs_set_chunk_size(int chunk_size);
void chfs_set_async_access(int enable);
void chfs_set_buf_size(int buf_size);
void chfs_set_stagein_buf_size(int buf_size);
void chfs_set_rdma_thresh(size_t thresh);
void chfs_set_rpc_timeout_msec(int timeout_msec);
void chfs_set_node_list_cache_timeout(int timeout_sec);

int chfs_create(const char *path, int32_t flags, mode_t mode);
int chfs_create_chunk_size(const char *path, int32_t flags, mode_t mode,
        int chunk_size);
int chfs_open(const char *path, int32_t flags);
int chfs_close(int fd);
char *chfs_path_at(int fd, const char *path);
int chfs_chdir(const char *path);
int chfs_fchdir(int fd);
ssize_t chfs_pwrite(int fd, const void *buf, size_t size, off_t offset);
ssize_t chfs_write(int fd, const void *buf, size_t size);
ssize_t chfs_pread(int fd, void *buf, size_t size, off_t offset);
ssize_t chfs_read(int fd, void *buf, size_t size);
off_t chfs_seek(int fd, off_t off, int whence);
int chfs_fsync(int fd);
int chfs_truncate(const char *path, off_t len);
int chfs_ftruncate(int fd, off_t len);
int chfs_unlink(const char *path);
int chfs_mkdir(const char *path, mode_t mode);
int chfs_rmdir(const char *path);
int chfs_stat(const char *path, struct stat *st);
int chfs_fstat(int fd, struct stat *st);
int chfs_lstat(const char *path, struct stat *st);
int chfs_access(const char *path, int mode);
int chfs_readdir(const char *path, void *buf,
        int (*filler)(void *, const char *, const struct stat *, off_t));
int chfs_readdir_index(const char *path, int index, void *buf,
        int (*filler)(void *, const char *, const struct stat *, off_t));
int chfs_symlink(const char *target, const char *path);
int chfs_readlink(const char *path, char *buf, size_t size);
void chfs_sync();
int chfs_stagein(const char *path);
```

### GPU I/O API

When built with `--with-cuda`, the following GPU-aware APIs are available (declared in `chfs_gpu.h`):

```c
/* Memory type for GPU buffers */
typedef enum {
    CHFS_MEM_HOST = 0,         /* Host memory */
    CHFS_MEM_CUDA_DEVICE = 1,  /* CUDA device memory */
    CHFS_MEM_CUDA_MANAGED = 2  /* CUDA managed memory */
} chfs_mem_type_t;

/* I/O policy selection */
typedef enum {
    CHFS_GPU_IO_POLICY_AUTO = 0,   /* Auto-select best path */
    CHFS_GPU_IO_POLICY_GDS = 1,    /* Prefer GPUDirect Storage */
    CHFS_GPU_IO_POLICY_RDMA = 2,   /* Prefer GPU RDMA */
    CHFS_GPU_IO_POLICY_BOUNCE = 3  /* Always use bounce buffers */
} chfs_gpu_io_policy_t;

/* Buffer descriptor */
typedef struct {
    void *ptr;
    chfs_mem_type_t mem_type;
} chfs_buf_t;

/* I/O options */
typedef struct {
    chfs_gpu_io_policy_t policy;
    int allow_fallback;
    int require_odirect;
    size_t align;
    int enable_stats;
    int cuda_device;
    void *stream;  /* CUDA stream for async operations */
} chfs_gpu_io_opts_t;

/* Initialize GPU I/O subsystem (reads environment variables) */
void chfs_gpu_init(void);

/* Query GPU capabilities */
int chfs_gpu_get_caps(chfs_gpu_caps_t *caps);

/* GPU-aware read/write with buffer descriptor */
ssize_t chfs_pread_buf(int fd, chfs_buf_t dst, size_t size, off_t offset,
    const chfs_gpu_io_opts_t *opts);
ssize_t chfs_pwrite_buf(int fd, chfs_buf_t src, size_t size, off_t offset,
    const chfs_gpu_io_opts_t *opts);

/* GPU-aware read/write (assumes CUDA device memory) */
ssize_t chfs_pread_gpu(int fd, void *dptr, size_t size, off_t offset,
    const chfs_gpu_io_opts_t *opts);
ssize_t chfs_pwrite_gpu(int fd, const void *dptr, size_t size, off_t offset,
    const chfs_gpu_io_opts_t *opts);

/* Statistics */
int chfs_gpu_get_stats(chfs_gpu_stats_t *stats);
void chfs_gpu_reset_stats(void);
```

## References

1. Osamu Tatebe, Kazuki Obata, Kohei Hiraga, Hiroki Ohtsuji, "[CHFS: Parallel Consistent Hashing File System for Node-local Persistent Memory](https://doi.org/10.1145/3492805.3492807)", Proceedings of the ACM International Conference on High Performance Computing in Asia-Pacific Region (HPC Asia 2022), pp.115-124, 2022

1. Osamu Tatebe, Hiroki Ohtsuji, "[Caching Support for CHFS Node-local Persistent Memory File System](https://doi.org/10.1109/IPDPSW55747.2022.00182)", Proceedings of 3rd Workshop on Extreme-Scale Storage and Analysis (ESSA 2022), pp.1103-1110, 2022

1. Osamu Tatebe, Kohei Hiraga, Hiroki Ohtsuji, "[I/O-Aware Flushing for HPC Caching Filesystem](https://doi.org/10.1109/CLUSTERWorkshops61457.2023.00012)", Proceedings of 3rd Workshop on Re-envisioning Extreme-Scale I/O for Emerging Hybrid HPC Workloads (REX-IO), pp.11-17, 2023

1. Haruka Miyauchi, Sohei Koyama (advisor), Osamu Tatebe (advisor), "[Design of Reliable and Efficient Syscall Hooking Library for a Parallel File System](https://sc24.supercomputing.org/proceedings/poster/poster_pages/post287.html)", The International Conference for High Performance Computing, Networking, Storage, and Analysis (SC), ACM Student Research Competition Undergraduate, Atlanta GA, November 19-21, 2024
