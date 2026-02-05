#ifndef CHFS_INTERNAL_H
#define CHFS_INTERNAL_H

#include <sys/types.h>

/*
 * Internal helpers shared across libchfs modules.
 * Not part of the public API.
 */
int chfs_fd_info(int fd, char **path_out, int *chunk_size_out,
	mode_t *mode_out, int *cache_flags_out);

const char *chfs_client_addr(void);

#endif /* CHFS_INTERNAL_H */
