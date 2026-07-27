CC = clang
BPFTOOL = bpftool
CFLAGS = -O2 -g -Wall -target bpf -I/usr/include/$(shell uname -m)-linux-gnu
LIBBPF_INCLUDES = $(shell pkg-config --cflags libbpf 2>/dev/null || echo "-I/usr/include/bpf")

all: cpu_cache_monitor.o

cpu_cache_monitor.o: cpu_cache_monitor.c
	$(CC) $(CFLAGS) $(LIBBPF_INCLUDES) -c $< -o $@

generate_skel: cpu_cache_monitor.o
	$(BPFTOOL) gen skeleton $< > cpu_cache_monitor_skel.h

clean:
	rm -f *.o *.skel.h

.PHONY: all clean generate_skel
