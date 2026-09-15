# Builds the CO-RE eBPF blob and its libbpf skeleton.
# Requires: clang (BPF target), bpftool, /sys/kernel/btf/vmlinux.
# No root needed for building; loading needs CAP_BPF at runtime.

CLANG   ?= clang
BPFTOOL ?= bpftool
VMLINUX_BTF ?= /sys/kernel/btf/vmlinux

all: llc_probe.skel.h

vmlinux.h:
	$(BPFTOOL) btf dump file $(VMLINUX_BTF) format c > $@

llc_probe.bpf.o: llc_probe.bpf.c vmlinux.h
	$(CLANG) -target bpf -O2 -g -Wall -Wextra -Wno-missing-declarations -I. -c $< -o $@

llc_probe.skel.h: llc_probe.bpf.o
	$(BPFTOOL) gen skeleton $< > $@

clean:
	rm -f vmlinux.h llc_probe.bpf.o llc_probe.skel.h

.PHONY: all clean
