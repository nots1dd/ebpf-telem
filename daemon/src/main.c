#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "config.h"
#include "ebpf_cpu_monitor.h"
#include "gpu.h"
#include "log.h"
#include "shm.h"
#include "state_machine.h"

#define DEFAULT_SHM_PATH "/dev/shm/ebpf-telem-state"
#define DEFAULT_CONFIG_PATH "config.toml"

static volatile sig_atomic_t g_running = 1;

static void handle_signal(int sig)
{
    (void)sig;
    g_running = 0;
}

static void print_usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s [options]\n"
            "\n"
            "Options:\n"
            "  -s, --shm-path PATH   shared memory state file (default: %s)\n"
            "  -g, --gpu-index N     NVML device index (default: 0)\n"
            "  -c, --config PATH     config file (default: %s)\n"
            "  -v, --verbose         enable debug logging\n"
            "  -h, --help            show this help\n",
            prog, DEFAULT_SHM_PATH, DEFAULT_CONFIG_PATH);
}

int main(int argc, char **argv)
{
    const char *shm_path = DEFAULT_SHM_PATH;
    const char *config_path = DEFAULT_CONFIG_PATH;
    unsigned int gpu_index = 0;
    int verbose = 0;

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "-s") == 0 || strcmp(arg, "--shm-path") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", arg);
                return 1;
            }
            shm_path = argv[++i];
        } else if (strcmp(arg, "-g") == 0 || strcmp(arg, "--gpu-index") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", arg);
                return 1;
            }
            gpu_index = (unsigned int)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(arg, "-c") == 0 || strcmp(arg, "--config") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", arg);
                return 1;
            }
            config_path = argv[++i];
        } else if (strcmp(arg, "-v") == 0 || strcmp(arg, "--verbose") == 0) {
            verbose = 1;
        } else if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "unknown argument: %s\n", arg);
            print_usage(argv[0]);
            return 1;
        }
    }

    log_init();
    if (verbose) {
        log_set_level(LOG_DEBUG);
    }

    LOG_INFO("Starting eBPF Telemetry Daemon");
    LOG_INFO("GPU index: %u, SHM path: %s", gpu_index, shm_path);

    config cfg;
    if (config_load(&cfg, config_path) != 0) {
        LOG_ERROR("failed to load config from %s", config_path);
        return 1;
    }
    LOG_INFO("poll interval: %llu ms, ema_alpha: %.2f, dwell in/out: %u/%u cycles",
             cfg.polling.ebpf_interval_ms, cfg.filter.ema_alpha,
             cfg.filter.enter_dwell_cycles, cfg.filter.exit_dwell_cycles);

    gpu_tier tier;
    if (gpu_detect_tier(gpu_index, &tier) != 0) {
        LOG_ERROR("failed to detect GPU tier");
        return 1;
    }
    LOG_INFO("Detected GPU tier: %s",
             tier == GPU_TIER_DATA_CENTER ? "DataCenter"
             : tier == GPU_TIER_MODERN_CONSUMER ? "ModernConsumer"
                                                : "Legacy");

    gpu_monitor gpu;
    if (gpu_monitor_init(&gpu, gpu_index, tier) != 0) {
        LOG_ERROR("failed to initialize GPU monitor");
        return 1;
    }

    shm_writer shm;
    if (shm_writer_open(&shm, shm_path) != 0) {
        gpu_monitor_destroy(&gpu);
        return 1;
    }

    cpu_monitor cpu;
    if (cpu_monitor_init(&cpu) != 0) {
        LOG_ERROR("failed to initialize CPU monitor");
        shm_writer_close(&shm);
        gpu_monitor_destroy(&gpu);
        return 1;
    }

    state_machine sm;
    state_machine_init(&sm, tier, &cfg.filter, &cfg.thresholds);

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    struct timespec interval;
    interval.tv_sec = (time_t)(cfg.polling.ebpf_interval_ms / 1000);
    interval.tv_nsec = (long)(cfg.polling.ebpf_interval_ms % 1000) * 1000000L;

    LOG_INFO("Entering main polling loop (interval: %llu ms)", cfg.polling.ebpf_interval_ms);

    while (g_running) {
        cpu_metrics c;
        gpu_metrics g;
        memset(&c, 0, sizeof(c));
        memset(&g, 0, sizeof(g));

        if (cpu_monitor_poll(&cpu, &c) != 0) {
            LOG_WARN("cpu_monitor_poll failed");
        }
        gpu_monitor_poll(&gpu, &g);

        hardware_state state = state_machine_evaluate(&sm, &c, &g);

        if (shm_writer_write(&shm, state) != 0) {
            LOG_WARN("shm_writer_write failed");
        }

        LOG_DEBUG("llc_miss=%.2f%% runq=%.0f thermal=%s state=%d", c.llc_miss_rate_pct,
                  c.run_queue_length, g.is_throttled ? "yes" : "no", (int)state);

        nanosleep(&interval, NULL);
    }

    LOG_INFO("Shutting down");
    cpu_monitor_destroy(&cpu);
    shm_writer_close(&shm);
    gpu_monitor_destroy(&gpu);
    return 0;
}
