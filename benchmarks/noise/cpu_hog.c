/* cpu_hog: CPU noise generator for the benchmark suite.
 *
 * Contract (docs/INTERFACES.md section 7):
 *   cpu_hog --threads N --mode spin|cache --size-mb M --nice N --duration S
 *   --duration 0 = run until SIGTERM. Prints READY on stdout when running.
 *   Handles SIGTERM/SIGINT, exits 0.
 *
 * spin:  each thread burns cycles in a tight loop.
 * cache: each thread strides over its own M-MB buffer with a 64-byte stride
 *        (one touch per cache line) to evict LLC for everyone else.
 *
 * Built by scripts/setup.sh: gcc -O2 -o benchmarks/noise/cpu_hog \
 *     benchmarks/noise/cpu_hog.c -lpthread
 */

#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#define CACHE_STRIDE 64

static volatile sig_atomic_t g_stop = 0;

struct worker_args {
    int mode_cache;       /* 0 = spin, 1 = cache */
    size_t buf_bytes;     /* per-thread buffer for cache mode */
    double deadline;      /* monotonic deadline, 0 = none */
};

static double now_monotonic(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static void on_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

static void *worker(void *argp) {
    struct worker_args *args = (struct worker_args *)argp;
    volatile uint64_t acc = 0;

    if (!args->mode_cache) {
        while (!g_stop &&
               (args->deadline == 0.0 || now_monotonic() < args->deadline)) {
            for (int i = 0; i < 100000; i++)
                acc += (uint64_t)i * 2654435761u;
        }
    } else {
        uint8_t *buf = malloc(args->buf_bytes);
        if (!buf) {
            fprintf(stderr, "cpu_hog: malloc(%zu) failed: %s\n",
                    args->buf_bytes, strerror(errno));
            g_stop = 1;
            return NULL;
        }
        memset(buf, 1, args->buf_bytes);
        size_t n = args->buf_bytes / CACHE_STRIDE;
        while (!g_stop &&
               (args->deadline == 0.0 || now_monotonic() < args->deadline)) {
            for (size_t i = 0; i < n; i++)
                acc += buf[i * CACHE_STRIDE];
        }
        free(buf);
    }
    /* keep the accumulator live so loops are not optimized away */
    if (acc == 42)
        fprintf(stderr, "cpu_hog: acc=%llu\n", (unsigned long long)acc);
    return NULL;
}

static void usage(FILE *out) {
    fprintf(out,
        "cpu_hog - CPU noise generator (benchmarks contract section 7)\n"
        "\n"
        "Usage: cpu_hog [options]\n"
        "  --threads N    worker threads (default 1)\n"
        "  --mode MODE    spin | cache (default spin)\n"
        "  --size-mb M    per-thread buffer MB for cache mode (default 64)\n"
        "  --nice N       nice level for worker threads (default 0)\n"
        "  --duration S   seconds to run; 0 = until SIGTERM (default 0)\n"
        "  -h, --help     this help\n"
        "\n"
        "Prints READY on stdout once all workers are running.\n"
        "SIGTERM/SIGINT shut down cleanly with exit code 0.\n");
}

int main(int argc, char **argv) {
    int threads = 1;
    int mode_cache = 0;
    long size_mb = 64;
    int nice_level = 0;
    double duration = 0.0;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        #define NEXT() (i + 1 < argc ? argv[++i] : NULL)
        if (!strcmp(a, "--threads")) {
            const char *v = NEXT();
            if (!v || (threads = atoi(v)) < 1) goto badarg;
        } else if (!strcmp(a, "--mode")) {
            const char *v = NEXT();
            if (!v) goto badarg;
            if (!strcmp(v, "spin")) mode_cache = 0;
            else if (!strcmp(v, "cache")) mode_cache = 1;
            else goto badarg;
        } else if (!strcmp(a, "--size-mb")) {
            const char *v = NEXT();
            if (!v || (size_mb = atol(v)) < 1) goto badarg;
        } else if (!strcmp(a, "--nice")) {
            const char *v = NEXT();
            if (!v) goto badarg;
            nice_level = atoi(v);
        } else if (!strcmp(a, "--duration")) {
            const char *v = NEXT();
            if (!v || (duration = atof(v)) < 0.0) goto badarg;
        } else if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            usage(stdout);
            return 0;
        } else {
            goto badarg;
        }
        #undef NEXT
    }

    if (nice_level != 0) {
        if (setpriority(PRIO_PROCESS, 0, nice_level) != 0)
            fprintf(stderr, "cpu_hog: setpriority(%d) failed: %s "
                    "(continuing)\n", nice_level, strerror(errno));
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);

    double deadline = duration > 0.0 ? now_monotonic() + duration : 0.0;

    pthread_t *tids = calloc((size_t)threads, sizeof(pthread_t));
    struct worker_args *wargs = calloc((size_t)threads,
                                       sizeof(struct worker_args));
    if (!tids || !wargs) {
        fprintf(stderr, "cpu_hog: out of memory\n");
        return 1;
    }
    for (int i = 0; i < threads; i++) {
        wargs[i].mode_cache = mode_cache;
        wargs[i].buf_bytes = (size_t)size_mb * 1024 * 1024;
        wargs[i].deadline = deadline;
        int rc = pthread_create(&tids[i], NULL, worker, &wargs[i]);
        if (rc != 0) {
            fprintf(stderr, "cpu_hog: pthread_create: %s\n", strerror(rc));
            g_stop = 1;
            threads = i;
            break;
        }
    }

    printf("READY\n");
    fflush(stdout);

    for (int i = 0; i < threads; i++)
        pthread_join(tids[i], NULL);

    free(tids);
    free(wargs);
    return 0;

badarg:
    usage(stderr);
    return 1;
}
