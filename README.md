# RDNA4 ROCm Playbook

System bring-up, validation, and ROCm ecosystem evaluation playbook for AMD RDNA4 (gfx1201) GPUs

## Guides

- [AMD Radeon RX 9070 XT (`gfx1201`) ROCm 10.2 Setup & Validation Guide (2026-12-15)](./docs/amd-radeon-9070xt-rocm-setup-validation-1215.md)
- [AMD RDNA4 Model Weight-Formats Guide](./docs/rdna4-moe.md)

## Evaluation reports

- [AMD Radeon RX 9070 XT (`gfx1201`) FP8 GEMM Performance & Power Analysis (2026-12-16)](./docs/fp8-gemm-gfx1201-investigation-1216.md)
- [AMD Radeon RX 9070 XT (`gfx1201`) Inter-Connectivity, Memory Bandwidth & GPU-Initiated Transfer Analysis (2026-12-17)](./docs/inter-connectivity-gfx1201-investigation-1217.md)

## Repository Layout
- `docs/` — Step-by-step setup guides and evaluation reports
- `scripts/` — Setup, benchmark, and helper scripts to reproduce results in `docs/`
- `logs/` — Raw validation and benchmark logs collected by `scripts/` and referenced by `docs/`
- `assets/` — AI investigation reports
