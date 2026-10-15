# ebpf-telem daemon. No root required to build; runtime capabilities are
# granted by scripts/setup.sh (setcap cap_bpf,cap_perfmon+ep).
#
# NVML=auto (default): build with NVML when nvml.h AND libnvidia-ml.so are
#   both found, else build the no-GPU variant (CPU-inference-only hosts).
# NVML=1: require NVML (build fails with a clear message if not found).
# NVML=0: force the no-NVML build (compiles -DNO_NVML, no -lnvidia-ml).

CC      ?= gcc
BPF_DIR := ../ebpf

# NVML detection ------------------------------------------------------------
NVML ?= auto
NVML_INC_DIRS := $(NVML_INC) /opt/cuda/targets/x86_64-linux/include \
                 /usr/local/cuda/include /usr/include
NVML_LIB_DIRS := $(NVML_LIB) /usr/lib /usr/lib/x86_64-linux-gnu /usr/lib64
NVML_HDR := $(firstword $(foreach d,$(NVML_INC_DIRS),$(wildcard $(d)/nvml.h)))
NVML_SO  := $(firstword $(foreach d,$(NVML_LIB_DIRS),$(wildcard $(d)/libnvidia-ml.so)))

ifeq ($(NVML),1)
  ifeq ($(and $(NVML_HDR),$(NVML_SO)),)
    $(error NVML=1 requested but nvml.h/libnvidia-ml.so not found (searched: $(NVML_INC_DIRS) / $(NVML_LIB_DIRS)))
  endif
  USE_NVML := 1
else ifeq ($(NVML),0)
  USE_NVML := 0
else ifeq ($(NVML),auto)
  USE_NVML := $(if $(and $(NVML_HDR),$(NVML_SO)),1,0)
else
  $(error NVML must be auto, 0 or 1 (got '$(NVML)'))
endif

CFLAGS  := -Wall -Wextra -O2 -g -Isrc -I$(BPF_DIR) \
           $(shell pkg-config --cflags libbpf)
LDLIBS  := $(shell pkg-config --libs libbpf) -lelf -lz -lm -lpthread

ifeq ($(USE_NVML),1)
  CFLAGS  += -I$(dir $(NVML_HDR))
  LDLIBS  += -L$(dir $(NVML_SO)) -lnvidia-ml
  $(info NVML support: ENABLED (header $(NVML_HDR), lib $(NVML_SO)))
else
  CFLAGS  += -DNO_NVML
  $(info NVML support: DISABLED (no-GPU stub; CPU-inference-only build))
endif

SRCS := src/config.c src/proc_cpu.c src/ebpf_cpu.c src/perf_llc.c \
        src/nvml_gpu.c src/filter.c src/state.c src/shm.c \
        src/telemetry.c src/simulate.c src/pidfile.c src/watch.c src/main.c
OBJS := $(SRCS:.c=.o)

DAEMON := ebpf-telem-daemon
TESTS  := tests/test_filter tests/test_state tests/test_pidfile tests/test_watch

all: $(DAEMON)

$(BPF_DIR)/llc_probe.skel.h:
	$(MAKE) -C $(BPF_DIR)

HDRS := $(wildcard src/*.h)

$(OBJS): src/%.o: src/%.c $(HDRS) $(BPF_DIR)/llc_probe.skel.h
	$(CC) $(CFLAGS) -c $< -o $@

$(DAEMON): $(OBJS)
	$(CC) $(CFLAGS) $^ -o $@ $(LDLIBS)

# Unit tests need only the pure logic objects (no libbpf/NVML).
tests/test_filter: tests/test_filter.c src/filter.o src/config.o
	$(CC) $(CFLAGS) $^ -o $@ -lm

tests/test_state: tests/test_state.c src/state.o src/filter.o src/config.o
	$(CC) $(CFLAGS) $^ -o $@ -lm

tests/test_pidfile: tests/test_pidfile.c src/pidfile.o
	$(CC) $(CFLAGS) $^ -o $@

tests/test_watch: tests/test_watch.c src/watch.o src/config.o
	$(CC) $(CFLAGS) $^ -o $@

test: $(TESTS)
	./tests/test_filter
	./tests/test_state
	./tests/test_pidfile
	./tests/test_watch

clean:
	rm -f $(OBJS) $(DAEMON) $(TESTS)

.PHONY: all test clean
