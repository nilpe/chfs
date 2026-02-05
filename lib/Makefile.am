lib_LTLIBRARIES = libchfs.la
include_HEADERS = chfs.h chfs_gpu.h
noinst_HEADERS = chfs_err.h chfs_internal.h ring_list.h ring_list_rpc.h \
	ring_types.h kv_types.h kv_err.h fs_err.h fs_rpc.h fs_types.h path.h \
	file.h backend.h shash.h md5.h murmur3.h koyama_hash.h key.h \
	timespec.h log.h

libchfs_la_SOURCES = chfs.c chfs_err.c chfs_gpu.c ring_list.c ring_list_rpc.c \
	kv_err.c fs_err.c fs_client.c path.c file.c backend.c shash.c \
	md5.c murmur3.c koyama_hash.c key.c timespec.c log.c

AM_CPPFLAGS = -Wall -pthread
AM_CFLAGS = @MARGO_CFLAGS@
if USE_CUDA
AM_CFLAGS += @CUDA_CFLAGS@
endif
AM_LDFLAGS = -pthread @MARGO_RPATH@
libchfs_la_LIBADD =
if USE_CUDA
libchfs_la_LIBADD += @CUDA_LIBS@
endif
if USE_CUFILE
libchfs_la_LIBADD += @CUFILE_LIBS@
endif
