"""Benchmark suite for telemetry-guided adaptive LLM serving.

Implements the paired interleaved protocol from docs/METHODOLOGY.md against
the contract in docs/INTERFACES.md section 7. Stdlib only (except
benchmarks/noise/gpu_burn.py, which runs under triton-env/bin/python).
"""
