- [x] runtime migrated: vLLM plugin replaced with llama.cpp controller (`llama_cpp_plugin/`)
      (vLLM's AttentionBackend wiring was never implemented; the new consumer works end to end)

- [x] read and verify daemon code

- [ ] implement cupti monitoring (stub currently; L2/VRAM states never fire)

- [x] verify benchmarks and logic

- [x] read and verify triton kernels (now legacy/reference only)

- [ ] validate llama.cpp default profiles (docs/vllm_vs_llamacpp.md: the
      state -> profile mapping is heuristic and unproven; run
      benchmarks/llama_cpp_runner.py to check whether adaptive beats static)
