#ifndef PIDFILE_H
#define PIDFILE_H

#include <sys/types.h>

/*
 * PID exclusion set (docs/INTERFACES.md section 3a): newline-separated
 * decimal PIDs of "our" pool-member processes whose VRAM must not count
 * toward other_proc_mem_mb. The controller rewrites the file whenever the
 * pool set changes (temp file + rename), so a plain open+read per NVML
 * cycle always sees a complete file.
 */
typedef struct
{
  pid_t* pids;
  size_t n;
} pidset_t;

/* Loads the set from PATH. A missing, unreadable or malformed file is not
 * an error: the set is empty (count everything). Malformed lines are
 * skipped individually. Returns 0 on success, -1 only on allocation
 * failure. */
int  pidset_load(pidset_t* ps, const char* path);
int  pidset_contains(const pidset_t* ps, pid_t pid);
void pidset_free(pidset_t* ps);

#endif /* PIDFILE_H */
