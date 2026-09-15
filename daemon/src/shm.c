#include "shm.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int shm_create(shm_t* s, const char* path)
{
  s->fd   = -1;
  s->byte = NULL;
  s->fd   = open(path, O_CREAT | O_RDWR, 0644);
  if (s->fd < 0)
  {
    fprintf(stderr, "shm: open %s: %s\n", path, strerror(errno));
    return -1;
  }
  if (ftruncate(s->fd, 1) != 0)
  {
    fprintf(stderr, "shm: ftruncate %s failed\n", path);
    close(s->fd);
    s->fd = -1;
    return -1;
  }
  s->byte = mmap(NULL, 1, PROT_READ | PROT_WRITE, MAP_SHARED, s->fd, 0);
  if (s->byte == MAP_FAILED)
  {
    fprintf(stderr, "shm: mmap %s failed\n", path);
    close(s->fd);
    s->fd   = -1;
    s->byte = NULL;
    return -1;
  }
  *s->byte = 0; /* initial value */
  return 0;
}

void shm_write(shm_t* s, unsigned char state)
{
  if (s->byte)
    *s->byte = state;
}

void shm_close(shm_t* s)
{
  if (s->byte)
    munmap((void*)s->byte, 1);
  if (s->fd >= 0)
    close(s->fd);
  s->byte = NULL;
  s->fd   = -1;
}
