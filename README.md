# RDNA4 ROCm Playbook

System bring-up, validation, and ROCm ecosystem evaluation playbook for AMD RDNA4 (gfx1201) GPUs

## Guides

- [AMD Radeon RX 9070 XT (`gfx1201`) ROCm 10.2 Setup & Validation Guide (2026-12-15)](./docs/amd-radeon-9070xt-rocm-setup-validation-1215.md)
- [AMD RDNA4 Model Weight-Formats Guide](./docs/rdna4-moe.md)
- [AI调研：多卡 gfx1201 (RDNA4) 大语言模型部署现状调研](https://sammysun0711.github.io/rdna4-rocm-playbook/assets/rdna4_multi_gpu_llm_report.html)
- [AI调研：RDNA4 多卡小团队部署：PP 还是 TP？](https://sammysun0711.github.io/rdna4-rocm-playbook/assets/rdna4_pp_vs_tp_prefix_cache.html)
- [AI调研：多卡 RDNA4 部署 LLM：模型压缩方案调研](https://sammysun0711.github.io/rdna4-rocm-playbook/assets/rdna4_model_compression_quark.html)
- [AI调研：个人开发者的radiance-vllm-mxfp4（ggz14）主要贡献总结](https://sammysun0711.github.io/rdna4-rocm-playbook/assets/radiance_vllm_mxfp4_summary.html)

## Evaluation reports

- [AMD Radeon RX 9070 XT (`gfx1201`) FP8 GEMM Performance & Power Analysis (2026-12-16)](./docs/fp8-gemm-gfx1201-investigation-1216.md)
- [AMD Radeon RX 9070 XT (`gfx1201`) Inter-Connectivity, Memory Bandwidth & GPU-Initiated Transfer Analysis (2026-12-17)](./docs/inter-connectivity-gfx1201-investigation-1217.md)
- [AMD Radeon RX 9070 XT (`gfx1201`) FP8 blockscale W8A8 MoE PR#74902/75022/72047 Comparison (2026-12-17)](./docs/fp8-moe-r9700-pr74902-pr75022-pr72047-repro.md)
- [AMD Radeon RX 9070 XT (`gfx1201`) MXFP4 MoE PR#74379 (W4A8) and PR#72613+72625 (W4A4) vs. FP8 Comparison (2026-12-17)](./docs/mxfp4-moe-r9700-pr74379-pr72625-repro.md)
- [AMD Radeon RX 9070 XT (`gfx1201`) Post-Dispatch Stall Investigation (2026-12-24)](./docs/kernel-dispatch-stall-gfx1201-investigation-1222.md)

## Repository Layout
- `docs/` — Step-by-step setup guides and evaluation reports
- `scripts/` — Setup, benchmark, and helper scripts to reproduce results in `docs/`
- `logs/` — Raw validation and benchmark logs collected by `scripts/` and referenced by `docs/`
- `assets/` — AI investigation reports
