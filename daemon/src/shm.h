#ifndef SHM_H
#define SHM_H

/*
 * Shared-memory state byte, docs/INTERFACES.md section 2: exactly 1 byte at
 * --shm-path (default /dev/shm/ebpf-telem-state), values 0-4. Created with
 * O_CREAT|O_RDWR 0644, ftruncate(1), mmap MAP_SHARED. Writes are single-byte
 * stores (atomic on x86). Initial value 0.
 */
typedef struct
{
  int                     fd;
  volatile unsigned char* byte;
} shm_t;

int  shm_create(shm_t* s, const char* path); /* 0 ok, -1 error */
void shm_write(shm_t* s, unsigned char state);
void shm_close(shm_t* s);

#endif /* SHM_H */
