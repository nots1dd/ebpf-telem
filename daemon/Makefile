CC ?= cc
LD ?= ld
CLANG ?= clang
# Added CLANG_FORMAT variable for flexibility
CLANG_FORMAT ?= clang-format
CFLAGS ?= -O2 -g -Wall -Wextra -Wno-unused-parameter
CFLAGS += -std=gnu11

LIBBPF_CFLAGS := $(shell pkg-config --cflags libbpf)
LIBBPF_LIBS := $(shell pkg-config --libs libbpf)
NVML_CFLAGS := -I/opt/cuda/targets/x86_64-linux/include
NVML_LIBS := -L/usr/lib -lnvidia-ml

INCLUDES := -Isrc $(LIBBPF_CFLAGS) $(NVML_CFLAGS)
LIBS := $(LIBBPF_LIBS) $(NVML_LIBS) -pthread
LDFLAGS ?= -no-pie

EBPF_OBJ := ../ebpf/cpu_cache_monitor.o
BLOB_OBJ := ebpf_prog_blob.o

SRCS := \
	src/main.c \
	src/config.c \
	src/log.c \
	src/filter.c \
	src/state_machine.c \
	src/gpu.c \
	src/perf_counter.c \
	src/ebpf_cpu_monitor.c \
	src/shm.c

OBJS := $(SRCS:.c=.o)
FORMAT_FILES := $(SRCS) $(wildcard src/*.h) $(wildcard tests/*.c)

all: ebpf-telem-daemon

$(EBPF_OBJ):
	$(MAKE) -C ../ebpf

$(BLOB_OBJ): $(EBPF_OBJ)
	$(LD) -r -b binary -o $@ $<

src/%.o: src/%.c
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

ebpf-telem-daemon: $(OBJS) $(BLOB_OBJ)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $(OBJS) $(BLOB_OBJ) $(LIBS)

tests/test_filter: tests/test_filter.c src/filter.c src/log.c
	$(CC) $(CFLAGS) -Isrc -o $@ tests/test_filter.c src/filter.c src/log.c

tests/test_state_machine: tests/test_state_machine.c src/filter.c src/state_machine.c src/config.c src/log.c
	$(CC) $(CFLAGS) -Isrc -o $@ tests/test_state_machine.c src/filter.c src/state_machine.c src/config.c src/log.c

test: tests/test_filter tests/test_state_machine
	./tests/test_filter
	./tests/test_state_machine

format:
	$(CLANG_FORMAT) -i $(FORMAT_FILES)

clean:
	rm -f ebpf-telem-daemon $(OBJS) $(BLOB_OBJ)
	rm -f tests/test_filter tests/test_state_machine

.PHONY: all test clean format
