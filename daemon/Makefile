# ebpf-telem daemon. No root required to build; runtime capabilities are
# granted by scripts/setup.sh (setcap cap_bpf,cap_perfmon+ep).

CC      ?= gcc
NVML_INC ?= /opt/cuda/targets/x86_64-linux/include
NVML_LIB ?= /usr/lib
BPF_DIR  := ../ebpf

CFLAGS  := -Wall -Wextra -O2 -g -Isrc -I$(BPF_DIR) -I$(NVML_INC) \
           $(shell pkg-config --cflags libbpf)
LDLIBS  := $(shell pkg-config --libs libbpf) -L$(NVML_LIB) -lnvidia-ml \
           -lelf -lz -lm -lpthread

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
