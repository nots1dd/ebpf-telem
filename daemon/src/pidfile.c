#include "pidfile.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

int pidset_load(pidset_t* ps, const char* path)
{
  FILE* f;
  char  line[64];

  ps->pids = NULL;
  ps->n    = 0;
  f        = fopen(path, "r");
  if (!f)
    return 0; /* missing/unreadable file = empty set */
  while (fgets(line, sizeof(line), f))
  {
    char*  end;
    long   v;
    pid_t* grown;

    errno = 0;
    v     = strtol(line, &end, 10);
    /* accept only pure decimal lines (optional trailing whitespace) */
    while (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r')
      end++;
    if (errno != 0 || *end != '\0' || end == line || v <= 0)
      continue; /* malformed line: skip */
    grown = realloc(ps->pids, (ps->n + 1) * sizeof(pid_t));
    if (!grown)
    {
      pidset_free(ps);
      fclose(f);
      return -1;
    }
    ps->pids          = grown;
    ps->pids[ps->n++] = (pid_t)v;
  }
  fclose(f);
  return 0;
}

int pidset_contains(const pidset_t* ps, pid_t pid)
{
  size_t i;

  if (!ps)
    return 0;
  for (i = 0; i < ps->n; i++)
    if (ps->pids[i] == pid)
      return 1;
  return 0;
}

void pidset_free(pidset_t* ps)
{
  free(ps->pids);
  ps->pids = NULL;
  ps->n    = 0;
}
