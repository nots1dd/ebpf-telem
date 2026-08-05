#include "perf_counter.h"

#include "log.h"

#include <errno.h>
#include <linux/perf_event.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#define PERF_FLAG_FD_CLOEXEC (1UL << 3)
#define PERF_ATTR_EXCLUDE_KERNEL (1ULL << 1)

#if defined(__x86_64__)
#define SYS_PERF_EVENT_OPEN 298
#elif defined(__aarch64__)
#define SYS_PERF_EVENT_OPEN 241
#else
#define SYS_PERF_EVENT_OPEN SYS_perf_event_open
#endif

static int perf_event_open_fd(const struct perf_event_attr *attr, int cpu)
{
    return (int)syscall(SYS_PERF_EVENT_OPEN, attr, -1, cpu, -1, PERF_FLAG_FD_CLOEXEC);
}

static int open_one_counter(perf_counter *pc, uint64_t config)
{
    long nr_cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (nr_cpus <= 0) {
        nr_cpus = 1;
    }

    pc->nfds = (int)nr_cpus;
    pc->prev = 0;
    pc->fds = calloc((size_t)nr_cpus, sizeof(int));
    if (pc->fds == NULL) {
        return -1;
    }

    int n_ok = 0;
    for (int cpu = 0; cpu < (int)nr_cpus; cpu++) {
        struct perf_event_attr attr;
        memset(&attr, 0, sizeof(attr));
        attr.type = PERF_TYPE_HARDWARE;
        attr.size = sizeof(attr);
        attr.config = config;

        int fd = perf_event_open_fd(&attr, cpu);
        if (fd < 0 && (errno == EPERM || errno == EACCES)) {
            memset(&attr, 0, sizeof(attr));
            attr.type = PERF_TYPE_HARDWARE;
            attr.size = sizeof(attr);
            attr.config = config;
            attr.exclude_kernel = 1;
            fd = perf_event_open_fd(&attr, cpu);
        }
        if (fd < 0) {
            if (n_ok == 0) {
                LOG_WARN("perf_event_open cpu %d config 0x%llx failed: %s", cpu,
                         (unsigned long long)config, strerror(errno));
            }
            break;
        }
        pc->fds[cpu] = fd;
        n_ok++;
    }

    if (n_ok == 0) {
        free(pc->fds);
        pc->fds = NULL;
        pc->nfds = 0;
        return -1;
    }
    if (n_ok < (int)nr_cpus) {
        LOG_WARN("perf_event_open: only %d/%ld CPUs opened for config 0x%llx", n_ok, nr_cpus,
                 (unsigned long long)config);
    }

    return 0;
}

int perf_counter_open_refs(perf_counter *pc)
{
    return open_one_counter(pc, PERF_COUNT_HW_CACHE_REFERENCES);
}

int perf_counter_open_misses(perf_counter *pc)
{
    return open_one_counter(pc, PERF_COUNT_HW_CACHE_MISSES);
}

uint64_t perf_counter_read_total(perf_counter *pc)
{
    uint64_t total = 0;
    for (int i = 0; i < pc->nfds; i++) {
        uint64_t value = 0;
        ssize_t n = read(pc->fds[i], &value, sizeof(value));
        if (n == (ssize_t)sizeof(value)) {
            total += value;
        }
    }
    return total;
}

uint64_t perf_counter_poll_delta(perf_counter *pc)
{
    uint64_t total = perf_counter_read_total(pc);
    uint64_t delta = total >= pc->prev ? total - pc->prev : 0;
    pc->prev = total;
    return delta;
}

void perf_counter_close(perf_counter *pc)
{
    for (int i = 0; i < pc->nfds; i++) {
        close(pc->fds[i]);
    }
    free(pc->fds);
    pc->fds = NULL;
    pc->nfds = 0;
}
