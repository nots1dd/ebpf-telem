- [x] runtime migrated: vLLM plugin replaced with llama.cpp controller (`llama_cpp_plugin/`)
      (vLLM's AttentionBackend wiring was never implemented; the new consumer works end to end)

- [x] read and verify daemon code

- [ ] implement cupti monitoring (stub currently; L2/VRAM states never fire)

- [x] verify benchmarks and logic

- [x] read and verify triton kernels (now legacy/reference only)

- [x] validate llama.cpp default profiles (docs/vllm_vs_llamacpp.md: the
      state -> profile mapping is heuristic and unproven; run
      benchmarks/llama_cpp_runner.py to check whether adaptive beats static)
      --> DONE. 6 full runs on the GTX 1650 (incl. production-faithful
      co-tenant mode). Verdict: adaptive does NOT beat static on this HW.
      Evidence: docs/why_adaptive_switch_does_not_help.md.

- [x] co-tenant benchmark mode (--co-tenant-server): a real second llama-server
      holds GPU VRAM and runs sustained completions during the noise scenarios,
      replacing synthetic torch noise. Implemented in benchmarks/llama_cpp_runner.py,
      validated end-to-end (results/llamacpp_benchmark_cotenant.json).

- [ ] REDUNDANCY NOTE: triton_kernels/attention_{cpu_starved,l2_thrashed,
      vram_saturated,thermal}.py are thin parameter-variant wrappers over the
      single kernel in attention_optimistic.py (same _launch, different
      default BLOCK_M/BLOCK_N/num_warps/num_stages). Kept deliberately as
      legacy reference (README/DESIGN say so); each wrapper JIT-compiles its
      own constexpr specialization. Do not "optimize" by inlining them.

- [ ] Cleanup: stale root benchmark_results_llamacpp.json (pre-fix, failed
      l2_thrashed/vram_saturated profiles) was removed from git; the canonical
      llama.cpp results live under results/ (gitignored).
