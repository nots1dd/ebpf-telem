#
# Top-level build for the eBPF telemetry project.
# Builds the eBPF program and the C telemetry daemon, and runs tests.
#

.PHONY: all ebpf daemon test clean

all: ebpf daemon

ebpf:
	$(MAKE) -C ebpf

daemon: ebpf
	$(MAKE) -C daemon

test:
	$(MAKE) -C daemon test

clean:
	$(MAKE) -C ebpf clean
	$(MAKE) -C daemon clean
