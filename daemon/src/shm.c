#include "shm.h"

#include "log.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

int shm_writer_open(shm_writer *w, const char *path)
{
    w->fd = -1;
    w->path = strdup(path);
    if (w->path == NULL) {
        return -1;
    }

    int fd = open(path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0) {
        LOG_ERROR("failed to open shared memory %s: %s", path, strerror(errno));
        free(w->path);
        w->path = NULL;
        return -1;
    }

    if (ftruncate(fd, 1) != 0) {
        LOG_WARN("ftruncate on %s failed: %s", path, strerror(errno));
    }

    w->fd = fd;
    return 0;
}

int shm_writer_write(shm_writer *w, hardware_state state)
{
    if (w->fd < 0) {
        return -1;
    }
    unsigned char byte = (unsigned char)state;
    if (lseek(w->fd, 0, SEEK_SET) < 0) {
        return -1;
    }
    if (write(w->fd, &byte, 1) != 1) {
        return -1;
    }
    fsync(w->fd);
    return 0;
}

void shm_writer_close(shm_writer *w)
{
    if (w->fd >= 0) {
        close(w->fd);
        w->fd = -1;
    }
    free(w->path);
    w->path = NULL;
}
