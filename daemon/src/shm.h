#ifndef EBPF_TELEM_SHM_H
#define EBPF_TELEM_SHM_H

#include "state_machine.h"

typedef struct
{
  int   fd;
  char* path;
} shm_writer;

int  shm_writer_open(shm_writer* w, const char* path);
int  shm_writer_write(shm_writer* w, hardware_state state);
void shm_writer_close(shm_writer* w);

#endif
