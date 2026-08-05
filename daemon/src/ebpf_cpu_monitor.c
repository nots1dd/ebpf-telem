#include "ebpf_cpu_monitor.h"

#include "log.h"

#include <bpf/libbpf.h>
#include <errno.h>
#include <linux/perf_event.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

extern const unsigned char _binary____ebpf_cpu_cache_monitor_o_start[];
extern const unsigned char _binary____ebpf_cpu_cache_monitor_o_end[];

#define PERF_FLAG_FD_CLOEXEC (1UL << 3)

#if defined(__x86_64__)
#define SYS_PERF_EVENT_OPEN 298
#elif defined(__aarch64__)
#define SYS_PERF_EVENT_OPEN 241
#else
#define SYS_PERF_EVENT_OPEN SYS_perf_event_open
#endif

static int perf_event_open_cpu(int cpu, uint64_t config)
{
    struct perf_event_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.type = PERF_TYPE_HARDWARE;
    attr.size = sizeof(attr);
    attr.config = config;
    attr.sample_period = 1;
    attr.wakeup_events = 1;

    return (int)syscall(SYS_PERF_EVENT_OPEN, &attr, -1, cpu, -1, PERF_FLAG_FD_CLOEXEC);
}

static int init_ebpf_backend(cpu_monitor *cm)
{
    const size_t blob_size =
        (size_t)(_binary____ebpf_cpu_cache_monitor_o_end - _binary____ebpf_cpu_cache_monitor_o_start);

    cm->obj = bpf_object__open_mem(_binary____ebpf_cpu_cache_monitor_o_start, blob_size, NULL);
    if (cm->obj == NULL) {
        LOG_WARN("bpf_object__open_mem failed");
        return -1;
    }

    if (bpf_object__load(cm->obj) != 0) {
        LOG_WARN("bpf_object__load failed: %s", strerror(errno));
        return -1;
    }

    long nr_cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (nr_cpus <= 0) {
        nr_cpus = 1;
    }
    cm->nr_cpus = (int)nr_cpus;
    cm->perf_event_fds = calloc((size_t)(2 * nr_cpus), sizeof(int));
    cm->perf_links = calloc((size_t)(2 * nr_cpus), sizeof(void *));
    if (cm->perf_event_fds == NULL || cm->perf_links == NULL) {
        return -1;
    }

    struct bpf_program *ref_prog =
        bpf_object__find_program_by_name(cm->obj, "handle_cache_ref");
    struct bpf_program *miss_prog =
        bpf_object__find_program_by_name(cm->obj, "handle_cache_miss");
    if (ref_prog == NULL || miss_prog == NULL) {
        LOG_WARN("eBPF programs handle_cache_ref/handle_cache_miss not found");
        return -1;
    }

    int n_fds = 0;
    int n_links = 0;
    for (int cpu = 0; cpu < cm->nr_cpus; cpu++) {
        int fd = perf_event_open_cpu(cpu, PERF_COUNT_HW_CACHE_REFERENCES);
        if (fd < 0) {
            LOG_WARN("perf_event_open cpu %d failed: %s", cpu, strerror(errno));
            return -1;
        }
        struct bpf_link *link = bpf_program__attach_perf_event(ref_prog, fd);
        if (link == NULL) {
            LOG_WARN("attach handle_cache_ref cpu %d failed: %s", cpu, strerror(errno));
            close(fd);
            return -1;
        }
        cm->perf_event_fds[n_fds++] = fd;
        cm->perf_links[n_links++] = link;
    }
    for (int cpu = 0; cpu < cm->nr_cpus; cpu++) {
        int fd = perf_event_open_cpu(cpu, PERF_COUNT_HW_CACHE_MISSES);
        if (fd < 0) {
            LOG_WARN("perf_event_open cpu %d failed: %s", cpu, strerror(errno));
            return -1;
        }
        struct bpf_link *link = bpf_program__attach_perf_event(miss_prog, fd);
        if (link == NULL) {
            LOG_WARN("attach handle_cache_miss cpu %d failed: %s", cpu, strerror(errno));
            close(fd);
            return -1;
        }
        cm->perf_event_fds[n_fds++] = fd;
        cm->perf_links[n_links++] = link;
    }
    cm->n_perf_event_fds = n_fds;

    struct bpf_map *map = bpf_object__find_map_by_name(cm->obj, "cpu_counters");
    if (map == NULL) {
        LOG_WARN("map cpu_counters not found");
        return -1;
    }
    cm->counters_map = map;

    LOG_INFO("eBPF loaded: %d CPUs, LLC cache ref/miss perf events attached", cm->nr_cpus);
    return 0;
}

static int read_proc_stat_run_queue(void)
{
    FILE *fp = fopen("/proc/stat", "r");
    if (fp == NULL) {
        return 0;
    }
    char line[256];
    int value = 0;
    while (fgets(line, sizeof(line), fp) != NULL) {
        if (strncmp(line, "procs_running", 13) == 0) {
            sscanf(line, "procs_running %d", &value);
            break;
        }
    }
    fclose(fp);
    return value;
}

static double read_proc_vmstat_numa_faults(void)
{
    FILE *fp = fopen("/proc/vmstat", "r");
    if (fp == NULL) {
        return 0.0;
    }
    char line[256];
    char key[64];
    double value = 0.0;
    while (fgets(line, sizeof(line), fp) != NULL) {
        if (strncmp(line, "numa_faults ", 12) == 0) {
            sscanf(line, "%63s %lf", key, &value);
            break;
        }
    }
    fclose(fp);
    return value;
}

static void read_common_metrics(cpu_monitor *cm, cpu_metrics *out)
{
    out->run_queue_length = read_proc_stat_run_queue();

    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    long long now_ns = (long long)now.tv_sec * 1000000000LL + now.tv_nsec;

    double faults = read_proc_vmstat_numa_faults();
    if (cm->prev_numa_time_ns > 0) {
        long long dt_ns = now_ns - cm->prev_numa_time_ns;
        if (dt_ns > 0 && faults >= cm->prev_numa_faults) {
            out->numa_faults_per_sec = (faults - cm->prev_numa_faults) * 1e9 / (double)dt_ns;
        }
    }
    cm->prev_numa_faults = faults;
    cm->prev_numa_time_ns = now_ns;
}

static int sum_counters_from_map(cpu_monitor *cm, struct cpu_counters *out)
{
    struct cpu_counters *values =
        calloc((size_t)cm->nr_cpus, sizeof(struct cpu_counters));
    if (values == NULL) {
        return -1;
    }

    uint32_t key = 0;
    size_t key_sz = sizeof(key);
    size_t value_size = (size_t)cm->nr_cpus * sizeof(struct cpu_counters);
    if (bpf_map__lookup_elem(cm->counters_map, &key, key_sz, values, value_size, 0) != 0) {
        free(values);
        return -1;
    }

    memset(out, 0, sizeof(*out));
    for (int i = 0; i < cm->nr_cpus; i++) {
        out->cache_refs += values[i].cache_refs;
        out->cache_misses += values[i].cache_misses;
    }
    free(values);
    return 0;
}

static int poll_ebpf(cpu_monitor *cm, cpu_metrics *out)
{
    struct cpu_counters current;
    if (sum_counters_from_map(cm, &current) != 0) {
        return -1;
    }

    uint64_t delta_refs = current.cache_refs - cm->prev.cache_refs;
    uint64_t delta_misses = current.cache_misses - cm->prev.cache_misses;
    cm->prev = current;

    out->llc_miss_rate_pct = delta_refs > 0 ? ((double)delta_misses / (double)delta_refs) * 100.0
                                            : 0.0;
    read_common_metrics(cm, out);
    return 0;
}

static int poll_perf(cpu_monitor *cm, cpu_metrics *out)
{
    uint64_t delta_refs = perf_counter_poll_delta(&cm->refs);
    uint64_t delta_misses = perf_counter_poll_delta(&cm->misses);

    out->llc_miss_rate_pct = delta_refs > 0 ? ((double)delta_misses / (double)delta_refs) * 100.0
                                            : 0.0;
    read_common_metrics(cm, out);
    return 0;
}

static int init_perf_backend(cpu_monitor *cm)
{
    if (perf_counter_open_refs(&cm->refs) != 0 ||
        perf_counter_open_misses(&cm->misses) != 0) {
        perf_counter_close(&cm->refs);
        perf_counter_close(&cm->misses);
        return -1;
    }
    LOG_INFO("perf counters attached for LLC cache-references/misses");
    return 0;
}

int cpu_monitor_init(cpu_monitor *cm)
{
    memset(cm, 0, sizeof(*cm));
    cm->counters_map = NULL;

    if (init_ebpf_backend(cm) == 0) {
        cm->backend = CPU_BACKEND_EBPF;
        return 0;
    }

    LOG_WARN("eBPF backend failed, falling back to perf counters");
    cpu_monitor_destroy(cm);

    memset(cm, 0, sizeof(*cm));
    cm->counters_map = NULL;

    if (init_perf_backend(cm) == 0) {
        cm->backend = CPU_BACKEND_PERF_COUNTERS;
        return 0;
    }

    LOG_WARN("perf counter backend unavailable, LLC metrics will be zero");
    memset(cm, 0, sizeof(*cm));
    cm->counters_map = NULL;
    cm->backend = CPU_BACKEND_NULL;
    return 0;
}

void cpu_monitor_destroy(cpu_monitor *cm)
{
    if (cm->backend == CPU_BACKEND_PERF_COUNTERS) {
        perf_counter_close(&cm->refs);
        perf_counter_close(&cm->misses);
    }
    if (cm->backend == CPU_BACKEND_EBPF) {
        for (int i = 0; i < cm->n_perf_event_fds; i++) {
            close(cm->perf_event_fds[i]);
        }
        free(cm->perf_event_fds);
        free(cm->perf_links);
        if (cm->obj != NULL) {
            bpf_object__close(cm->obj);
        }
    }
    cm->obj = NULL;
    cm->counters_map = NULL;
}

int cpu_monitor_poll(cpu_monitor *cm, cpu_metrics *out)
{
    switch (cm->backend) {
    case CPU_BACKEND_EBPF:
        return poll_ebpf(cm, out);
    case CPU_BACKEND_PERF_COUNTERS:
        return poll_perf(cm, out);
    case CPU_BACKEND_NULL:
    default:
        out->llc_miss_rate_pct = 0.0;
        read_common_metrics(cm, out);
        return 0;
    }
}
