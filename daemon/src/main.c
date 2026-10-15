/*
 * ebpf-telem-daemon - unified telemetry daemon.
 *
 * Polls /proc/stat + eBPF sched_switch counters + perf LLC counters on the
 * CPU interval, NVML on the NVML interval, runs the filter pipeline and the
 * priority state machine, publishes the state byte to shared memory and one
 * JSONL telemetry row per NVML cycle. CLI per docs/INTERFACES.md section 4.
 */
#include "config.h"
#include "ebpf_cpu.h"
#include "nvml_gpu.h"
#include "perf_llc.h"
#include "pidfile.h"
#include "proc_cpu.h"
#include "shm.h"
#include "simulate.h"
#include "state.h"
#include "telemetry.h"
#include "watch.h"

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define EXIT_USAGE    1
#define EXIT_NVML     2
#define EXIT_INTERNAL 3

static volatile sig_atomic_t g_stop;

static void on_signal(int sig)
{
  (void)sig;
  g_stop = 1;
}

static long long now_mono_ms(void)
{
  struct timespec ts;

  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (long long)ts.tv_sec * 1000LL + ts.tv_nsec / 1000000LL;
}

static long long now_wall_ms(void)
{
  struct timespec ts;

  clock_gettime(CLOCK_REALTIME, &ts);
  return (long long)ts.tv_sec * 1000LL + ts.tv_nsec / 1000000LL;
}

static void sleep_ms(int ms)
{
  struct timespec ts;

  if (ms <= 0)
    return;
  ts.tv_sec  = ms / 1000;
  ts.tv_nsec = (long)(ms % 1000) * 1000000L;
  nanosleep(&ts, NULL); /* interrupted by signals: loop re-checks g_stop */
}

static void usage(FILE* out)
{
  fprintf(out, "ebpf-telem-daemon [options]\n"
               "  --shm-path PATH         state byte path (default "
               "/dev/shm/ebpf-telem-state)\n"
               "  --telemetry-out PATH    JSONL telemetry log (default "
               "results/telemetry.jsonl)\n"
               "  --cpu-interval-ms N     CPU/eBPF poll interval (default 10)\n"
               "  --nvml-interval-ms N    NVML poll interval (default 50)\n"
               "  --config FILE           key=value thresholds file (optional; "
               "defaults compiled in)\n"
               "  --exclude-pid-file PATH own-pool PID file, re-read every NVML "
               "cycle (default /dev/shm/ebpf-telem-exclude-pids)\n"
               "  --no-ebpf               skip BPF load even if permitted "
               "(degraded: /proc only)\n"
               "  --simulate FILE         read metric samples from FILE instead "
               "of hardware\n"
               "  --once                  single sample then exit (smoke test)\n"
               "  --verbose               debug logging to stderr\n"
               "  -h, --help              usage\n");
}

typedef struct
{
  const char* shm_path;
  const char* telemetry_out;
  const char* config_path;
  const char* simulate_path;
  const char* exclude_pid_file;
  int         cpu_interval_ms;
  int         nvml_interval_ms;
  int         no_ebpf;
  int         once;
} args_t;

static int parse_args(int argc, char** argv, args_t* a)
{
  int i;

  a->shm_path         = "/dev/shm/ebpf-telem-state";
  a->telemetry_out    = "results/telemetry.jsonl";
  a->config_path      = NULL;
  a->simulate_path    = NULL;
  a->exclude_pid_file = "/dev/shm/ebpf-telem-exclude-pids";
  a->cpu_interval_ms  = 10;
  a->nvml_interval_ms = 50;
  a->no_ebpf          = 0;
  a->once             = 0;

  for (i = 1; i < argc; i++)
  {
    const char* arg = argv[i];

    if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0)
    {
      usage(stdout);
      exit(0);
    }
    else if (strcmp(arg, "--verbose") == 0)
    {
      g_verbose = 1;
    }
    else if (strcmp(arg, "--once") == 0)
    {
      a->once = 1;
    }
    else if (strcmp(arg, "--no-ebpf") == 0)
    {
      a->no_ebpf = 1;
    }
    else if (i + 1 < argc)
    {
      if (strcmp(arg, "--shm-path") == 0)
        a->shm_path = argv[++i];
      else if (strcmp(arg, "--telemetry-out") == 0)
        a->telemetry_out = argv[++i];
      else if (strcmp(arg, "--cpu-interval-ms") == 0)
        a->cpu_interval_ms = atoi(argv[++i]);
      else if (strcmp(arg, "--nvml-interval-ms") == 0)
        a->nvml_interval_ms = atoi(argv[++i]);
      else if (strcmp(arg, "--config") == 0)
        a->config_path = argv[++i];
      else if (strcmp(arg, "--simulate") == 0)
        a->simulate_path = argv[++i];
      else if (strcmp(arg, "--exclude-pid-file") == 0)
        a->exclude_pid_file = argv[++i];
      else
      {
        fprintf(stderr, "unknown option: %s\n", arg);
        return -1;
      }
    }
    else
    {
      fprintf(stderr, "option %s needs a value\n", arg);
      return -1;
    }
  }
  if (a->cpu_interval_ms <= 0 || a->nvml_interval_ms <= 0)
  {
    fprintf(stderr, "intervals must be > 0\n");
    return -1;
  }
  return 0;
}

/* Build the state-machine input from the latest metric samples. */
static state_input_t make_input(const cpu_metrics_t* cpu, const gpu_sample_t* gpu)
{
  state_input_t in;

  memset(&in, 0, sizeof(in));
  in.runq                   = cpu->runq;
  in.busy_pct               = cpu->busy_pct;
  in.llc_avail              = cpu->llc_avail;
  in.llc_miss_pct           = cpu->llc_miss_pct;
  in.runq_lat_avail         = cpu->runq_lat_avail;
  in.runq_lat_ms            = cpu->runq_lat_ms;
  in.watched_runq_lat_avail = cpu->watched_runq_lat_avail;
  in.watched_runq_lat_ms    = cpu->watched_runq_lat_ms;
  in.watched_cpu_avail      = cpu->watched_cpu_avail;
  in.watched_cpu_pct        = cpu->watched_cpu_pct;
  in.watched_llc_avail      = cpu->watched_llc_avail;
  in.watched_llc_miss_pct   = cpu->watched_llc_miss_pct;
  in.foreign_hog_count      = cpu->foreign_hog_count;
  if (gpu->available)
  {
    in.util_gpu_pct      = gpu->util_gpu_pct;
    in.other_proc_count  = gpu->other_proc_count;
    in.mem_free_mb       = (double)gpu->mem_free_mb;
    in.other_proc_mem_mb = (double)gpu->other_proc_mem_mb;
    in.temp_c            = gpu->temp_c;
    in.sm_clock_mhz      = gpu->sm_clock_mhz;
    in.sm_clock_max_mhz  = gpu->sm_clock_max_mhz;
    in.throttle_thermal  = gpu->thermal_active;
  }
  else
  {
    /* GPU unavailable (NO_NVML build / init failure): neutral inputs so
     * states 2/3/4 never fire. */
    in.mem_free_mb = 1e9;
  }
  return in;
}

/* One decision cycle: state eval, shm byte, telemetry row. Shared by real
 * and simulate modes. */
static void run_cycle(state_machine_t* sm, shm_t* shm, telemetry_t* tel, const cpu_metrics_t* cpu,
                      const gpu_sample_t* gpu, int* prev_state)
{
  state_input_t   in = make_input(cpu, gpu);
  telemetry_row_t row;
  int             state = state_update(sm, &in);

  if (state != *prev_state)
  {
    VLOG("state: %s -> %s\n", state_name(*prev_state), state_name(state));
    shm_write(shm, (unsigned char)state);
    *prev_state = state;
  }

  memset(&row, 0, sizeof(row));
  row.ts_ms           = now_wall_ms();
  row.state           = state;
  row.cpu             = *cpu;
  row.gpu             = *gpu;
  row.runq_ema        = sm->runq_ema.value;
  row.llc_miss_ema    = sm->llc_ema.value;
  row.util_gpu_ema    = sm->util_ema.value;
  row.mem_free_ema_mb = sm->mem_free_ema.value;
  row.temp_ema        = sm->temp_ema.value;
  telemetry_write(tel, &row);
}

static int run_simulate(const args_t* a, const thresholds_t* th)
{
  sim_t*          sim = sim_open(a->simulate_path);
  shm_t           shm;
  telemetry_t     tel;
  state_machine_t sm;
  cpu_metrics_t   cpu;
  gpu_sample_t    gpu;
  int             sleep_amt, prev_state = STATE_HEALTHY, rc;

  if (!sim)
  {
    fprintf(stderr, "simulate: cannot open %s\n", a->simulate_path);
    return EXIT_USAGE;
  }
  if (shm_create(&shm, a->shm_path) != 0)
    return EXIT_INTERNAL;
  if (telemetry_open(&tel, a->telemetry_out, a->once) != 0)
  {
    fprintf(stderr, "telemetry: cannot open %s\n", a->telemetry_out);
    return EXIT_INTERNAL;
  }
  state_init(&sm, th);

  while (!g_stop)
  {
    rc = sim_next(sim, &cpu, &gpu, &sleep_amt);
    if (rc == 0)
      break; /* EOF: clean exit */
    if (rc < 0)
      continue; /* bad line already reported */
    run_cycle(&sm, &shm, &tel, &cpu, &gpu, &prev_state);
    if (a->once)
      break;
    sleep_ms(sleep_amt);
  }

  telemetry_close(&tel);
  shm_close(&shm);
  sim_close(sim);
  return 0;
}

static int run_real(const args_t* a, const thresholds_t* th)
{
  proc_cpu_t      proc;
  ebpf_cpu_t*     ebpf = NULL;
  perf_llc_t      perf;
  shm_t           shm;
  telemetry_t     tel;
  state_machine_t sm;
  cpu_metrics_t   cpu;
  gpu_sample_t    gpu;
  pidset_t        exclude;
  watch_t         watcher;
  int             prev_state = STATE_HEALTHY;

  memset(&cpu, 0, sizeof(cpu));
  memset(&gpu, 0, sizeof(gpu));
  memset(&exclude, 0, sizeof(exclude));
  watch_init(&watcher);

  nvml_gpu_init(); /* never fatal: GPU telemetry is optional */
  if (!nvml_gpu_available())
    fprintf(stderr, "no NVML: GPU telemetry disabled (CPU-inference mode)\n");
  if (proc_cpu_init(&proc) != 0)
  {
    fprintf(stderr, "proc: /proc/stat init failed\n");
    return EXIT_INTERNAL;
  }
  if (!a->no_ebpf)
    ebpf = ebpf_cpu_init(); /* degrades internally */
  perf_llc_init(&perf);     /* degrades internally */
  if (shm_create(&shm, a->shm_path) != 0)
    return EXIT_INTERNAL;
  if (telemetry_open(&tel, a->telemetry_out, a->once) != 0)
  {
    fprintf(stderr, "telemetry: cannot open %s\n", a->telemetry_out);
    return EXIT_INTERNAL;
  }
  state_init(&sm, th);

  if (a->once)
  {
    pidset_load(&exclude, a->exclude_pid_file);
    ebpf_cpu_set_watched(ebpf, &exclude);
    watch_update_set(&watcher, &exclude);
    /* Let one CPU interval elapse so delta metrics are real. */
    sleep_ms(a->cpu_interval_ms);
    proc_cpu_sample(&proc);
    cpu.runq             = proc.runq;
    cpu.busy_pct         = proc.busy_pct;
    cpu.per_cpu_busy_pct = proc.per_cpu_busy_pct;
    cpu.ncpu             = proc.ncpu;
    watch_sample(&watcher);
    cpu.watched_cpu_avail    = exclude.n > 0;
    cpu.watched_cpu_pct      = watcher.cpu_pct;
    cpu.watched_llc_avail    = exclude.n > 0 && watcher.llc_avail;
    cpu.watched_llc_miss_pct = watcher.llc_miss_pct;
    cpu.foreign_hog_count    = watcher.foreign_hog_count;
    if (ebpf_cpu_available(ebpf))
    {
      double     r = ebpf_cpu_ctx_rate(ebpf);
      runq_lat_t sys, watched;

      cpu.ctx_avail = r >= 0.0;
      cpu.ctx_per_s = (long)r;
      if (ebpf_cpu_runq_lat(ebpf, &sys, &watched) == 0)
      {
        cpu.runq_lat_avail         = 1;
        cpu.runq_lat_ms            = sys.avg_ms;
        cpu.watched_runq_lat_avail = exclude.n > 0;
        cpu.watched_runq_lat_ms    = watched.avg_ms;
      }
    }
    if (perf.available)
    {
      cpu.llc_miss_pct = perf_llc_sample(&perf);
      cpu.llc_avail    = cpu.llc_miss_pct >= 0.0;
    }
    nvml_gpu_sample(&gpu, &exclude);
    run_cycle(&sm, &shm, &tel, &cpu, &gpu, &prev_state);
    pidset_free(&exclude);
  }
  else
  {
    long long next_cpu  = now_mono_ms();
    long long next_nvml = next_cpu;

    /* Prime the watch set so the first CPU cycle already attributes. */
    pidset_load(&exclude, a->exclude_pid_file);
    ebpf_cpu_set_watched(ebpf, &exclude);
    watch_update_set(&watcher, &exclude);

    while (!g_stop)
    {
      long long now = now_mono_ms();
      long long next, delay;

      if (now >= next_cpu)
      {
        proc_cpu_sample(&proc);
        cpu.runq             = proc.runq;
        cpu.busy_pct         = proc.busy_pct;
        cpu.per_cpu_busy_pct = proc.per_cpu_busy_pct;
        cpu.ncpu             = proc.ncpu;
        watch_sample(&watcher);
        cpu.watched_cpu_avail    = exclude.n > 0;
        cpu.watched_cpu_pct      = watcher.cpu_pct;
        cpu.watched_llc_avail    = exclude.n > 0 && watcher.llc_avail;
        cpu.watched_llc_miss_pct = watcher.llc_miss_pct;
        cpu.foreign_hog_count    = watcher.foreign_hog_count;
        if (ebpf_cpu_available(ebpf))
        {
          double     r = ebpf_cpu_ctx_rate(ebpf);
          runq_lat_t sys, watched;

          cpu.ctx_avail = r >= 0.0;
          cpu.ctx_per_s = (long)r;
          if (ebpf_cpu_runq_lat(ebpf, &sys, &watched) == 0)
          {
            cpu.runq_lat_avail         = 1;
            cpu.runq_lat_ms            = sys.avg_ms;
            cpu.watched_runq_lat_avail = exclude.n > 0;
            cpu.watched_runq_lat_ms    = watched.avg_ms;
          }
        }
        if (perf.available)
        {
          cpu.llc_miss_pct = perf_llc_sample(&perf);
          cpu.llc_avail    = cpu.llc_miss_pct >= 0.0;
        }
        next_cpu = now + a->cpu_interval_ms;
      }
      if (now >= next_nvml)
      {
        /* Re-read the own-pool PID exclusion file every NVML cycle
         * (INTERFACES.md §3a); missing/malformed file = empty set. The same
         * set feeds the BPF watched-pid map (runqueue-latency attribution)
         * and the watched-PID CPU%/LLC tracker (state-1 gate + injury). */
        pidset_free(&exclude);
        pidset_load(&exclude, a->exclude_pid_file);
        ebpf_cpu_set_watched(ebpf, &exclude);
        watch_update_set(&watcher, &exclude);
        nvml_gpu_sample(&gpu, &exclude);
        run_cycle(&sm, &shm, &tel, &cpu, &gpu, &prev_state);
        next_nvml = now + a->nvml_interval_ms;
      }

      next  = next_cpu < next_nvml ? next_cpu : next_nvml;
      delay = next - now_mono_ms();
      if (delay > 0)
        sleep_ms((int)delay);
    }
  }

  telemetry_close(&tel);
  shm_close(&shm);
  pidset_free(&exclude);
  watch_destroy(&watcher);
  perf_llc_destroy(&perf);
  ebpf_cpu_destroy(ebpf);
  proc_cpu_destroy(&proc);
  nvml_gpu_shutdown();
  return 0;
}

int main(int argc, char** argv)
{
  args_t           args;
  thresholds_t     th;
  struct sigaction sa;
  int              rc;

  if (parse_args(argc, argv, &args) != 0)
  {
    usage(stderr);
    return EXIT_USAGE;
  }
  config_defaults(&th);
  if (args.config_path && config_load(&th, args.config_path) != 0)
  {
    fprintf(stderr, "config: cannot read %s\n", args.config_path);
    return EXIT_USAGE;
  }

  memset(&sa, 0, sizeof(sa));
  sa.sa_handler = on_signal; /* no SA_RESTART: nanosleep wakes on signal */
  sigaction(SIGINT, &sa, NULL);
  sigaction(SIGTERM, &sa, NULL);
  signal(SIGPIPE, SIG_IGN);

  if (args.simulate_path)
    rc = run_simulate(&args, &th);
  else
    rc = run_real(&args, &th);
  return rc;
}
