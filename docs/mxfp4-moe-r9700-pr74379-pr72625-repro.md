# PR #74379 (W4A8) and PR #72613 + #72625 (W4A4): MXFP4 MoE vs. the Fastest FP8 Arm on gfx1201

**Date:** 2026-12-17  
**Target GPU:** AMD Radeon RX 9070 XT (`gfx1201`, R9700-class)  
**Scope:** Operator-level benchmark of one MXFP4 MoE layer with the two RDNA4 MXFP4 MoE kernel PRs, called through vLLM's modular MoE kernel as in a served model, side by side with the fastest arm of the [FP8 W8A8 MoE comparison](./fp8-moe-r9700-pr74902-pr75022-pr72047-repro.md). Same shape (Qwen4-35B-A3B at TP2: 256 experts, top-k 8, hidden 2048, intermediate 256 per GPU), same method, and same parameters as that report.


## RDNA4 MXFP4 MoE PRs

- [Add native HIP MXFP4 MoE for RDNA4](https://github.com/vllm-project/vllm/pull/74379) (W4A8)
- [Add W4A4 MXFP4 MoE decode kernel for RDNA4](https://github.com/vllm-project/vllm/pull/72613) (W4A4, 1–64 tokens)
- [Add W4A4 MXFP4 MoE prefill kernels for RDNA4](https://github.com/vllm-project/vllm/pull/72625) (W4A4, above 64 tokens; stacked on PR 72613)
- [Custom FlyDSL W4A8 MoE](../scripts/w4a8-flydsl/) (W4A8, all M; follows the A8W4 flow of [luocheng25/aiter@luocheng/gemm-a8w4](https://github.com/luocheng25/aiter/tree/luocheng/gemm-a8w4); this report's own implementation, not a vLLM PR; section 11)

## 核心结论（Key Findings）

口径：单层 MoE 算子（Qwen4-35B-A3B TP2：256 专家、top-k 8、hidden 2048、每卡 intermediate 256），方法与参数同 FP8 报告。加速 = 最快 FP8 arm 的延迟 / 本 arm 的延迟，大于 1× 即比 FP8 快。

| | M=1–4 | M=8–64 | M=128–1024 | M=2048–8192 |
|---|---|---|---|---|
| W4A4 对 FP8 加速 | 1.46–1.71× | 1.80–1.93× | 1.61–1.65× | 0.87–1.48× |
| W4A8 对 FP8 加速 | 0.71–1.19× | 1.48–1.74× | 1.12–1.69× | 0.39–0.73× |
| 自定义 W4A8 对 FP8 加速 | 1.97–2.00× | 1.93–2.05× | 1.90–2.02× | 1.69–1.89× |
| 达到 roofline：W4A4 | 52–83% | 88–93% | 70–79% | 28–53% |
| 达到 roofline：W4A8 | 25–57% | 72–86% | 48–83% | 13–26% |
| 达到 roofline：自定义 W4A8 | 72–97% | 95–101% | 81–100% | 50–68% |
| 达到 roofline：最快 FP8 | 68–91% | 90–92% | 79–93% | 33–66% |
| 主要限制：PR 与 FP8 | 小 kernel 延迟与 launch 间隔 | 权重读带宽，已接近上限 | 权重读带宽 | slot 结果往返显存、长 kernel 后空闲、GEMM 效率 |
| 主要限制：自定义 W4A8 | 单个 kernel 的固定延迟（M=1） | 权重读带宽，已到上限（95–101%） | 权重读带宽加算力，不超过两者之和 | down 的 slot 行往返与冷 w2 读取 |

roofline = max(字节 / 599 GB/s, FLOPs / 250 TFLOPS)，达到 roofline = roofline 时间 / 实测延迟。字节只计被路由专家的权重和 BF16 输入输出，FP8 按它自己的权重字节算；599 GB/s 是实测拷贝带宽（第 7.2 节），250 TFLOPS 是本卡 317 W 下 FP8 GEMM 实测的可持续算力（[FP8 GEMM 报告](./fp8-gemm-gfx1201-investigation-1216.md)第 7 节）。M=8192 受算力限制，其余受带宽限制。自定义 W4A8 在加载时把权重转成每专家 816,128 B 的格式，比 MXFP4 少 2.3%，它的 roofline 仍按 MXFP4 字节算。

- **自定义 W4A8（FlyDSL，第 11 节）在 14 个 M 上都最快**：按 aiter A8W4 的计算流程实现，对 W4A4 快 1.03–1.93×，对 PR 74379 快 1.16–4.38×，对最快 FP8 快 1.69–2.05×。M=4–64 达到 roofline 的 95–101%；M=64–2048 低于 mem-bound 与 compute-bound 之和（字节 / 599 GB/s + FLOPs / 250 TFLOPS），为其 0.95–0.97×；M=4096 为其 0.99×，M=8192 是 compute-bound 的 1.82×，差距主要在 down 的 slot 行往返。权重全冷（16 组）时 M=1–4 慢 9–12%，仍比 W4A4 快 1.15–1.34×，全程仍最快。它的 kernel 都短于 1 ms，不受第 7.4 节的空闲影响。可选的 FP8 slot 行（每 64 列一个 2 的幂缩放，默认关闭；开启后不再与 `moe_sum` 逐位一致）把 slot 往返的字节减半，M=1024–8192 快 4–9%（M=8192：1,502 → 1,396 µs，16 组权重成对测量），对 FP32 参考的误差从 0.045 增到 0.052（第 11.8 节）。收益远小于字节比例：M=8192 时 BF16 slot 经过 Infinity Cache 的往返大部分与其他 workgroup 的 GEMM 和 w2 读取重叠，每次 down launch 只暴露约 12 µs；FP8 的量化和反量化又要占用已经半忙的 SIMD。
- **PR 实现中 W4A4 几乎全程最快**：在两个 PR arm 和最快 FP8 中，14 个 M 中 12 个最快（M=128 时 W4A8 快 5%，M=8192 时 FP8 最快）。M=8–64 达到 roofline 的 88–93%，加速接近 FP8 与 MXFP4 权重的字节比 1.88×。权重全冷时，M=1–4 的加速降到 1.36–1.59×（第 7.5 节）。
- **W4A4 在 M=8192 输给 FP8 主要因为 GPU 空闲**：W4A4 融合了 SiLU、量化和 top-k sum，kernel 总时间比 FP8 少 3%，但两个超过 1 ms 的 GEMM 之后各有约 0.28 ms GPU 空闲（第 7.4 节）。
- **精度与适用格式**：W4A4 的激活是 MXFP4，对 FP32 参考的相对 L2 误差为 0.20–0.22，是 W4A8 和 FP8（0.04）的 5 倍，输出与 vLLM 的 W4A4 仿真逐位一致。PR 74379 用于 weight-only MXFP4 checkpoint，需 `--moe-backend rdna4` 开启；PR 72613 + 72625 用于 W4A4 checkpoint，vLLM 默认选中。自定义 W4A8 与 PR 74379 数值语义相同（MXFP4 权重、FP8 激活），误差同为 0.040–0.046，输出与它自己的 torch 仿真逐位一致（仅 M=4096 有一行例外，源于仿真自身 GEMM 的 fp32 累加顺序，第 11.5 节）；目前是独立算子，未接入 vLLM。

### 距 roofline 差距大、值得深入优化的点

**共性问题**

1. **slot 结果在显存里往返（M≥2048）。** down GEMM 先把每个路由 slot（token × 专家）的 BF16 结果写回显存，再读出来做 top-k 求和。M=8192 时这些结果有 268 MB，往返一次按 599 GB/s 约 0.9 ms，已超过整层的 roofline（0.82 ms）。FP8 C（PR 75022）的 down（741 µs）和 top-k sum（553 µs）都接近满带宽，流量大部分就是这次往返；W4A8 的 top-k sum 也要 654 µs。W4A4 在 down kernel 内求和，但为了与 `moe_sum` 逐位一致，仍先写出再读回：按约 650 MB 流量估算需 1.09 ms，与实测 down 的 1.11 ms（62 TFLOPS）接近。方向：在寄存器或 LDS 内归约、FP32 原子累加（放弃逐位一致），或按 64 MB Infinity Cache 分块。自定义 W4A8 已按 Infinity Cache 分块（每次 down launch 256 列），M=8192 的 down 仍要 687 µs（第 11.4 节）；本卡 L2 原子加只有约 8.4 G 次/s，原子累加不现实（第 11.1 节）；可选的 FP8 slot 行（放弃逐位一致）把往返字节减半，M=8192 整层快 7%（第 11.8 节）。
2. **超过 1 ms 的 kernel 之后约 0.28 ms 空闲。** W4A4 在 M=8192 因此损失 0.56 ms（19%），扣除后约 2.35 ms，比 FP8 快约 1.08×；W4A8 在 M=4096 和 8192 分别损失约 0.28 和 0.55 ms。PyTorch 和纯 HIP 程序都能复现，原因未明（第 7.4 节）。方向：定位驱动或固件的根因，或验证把长 kernel 拆短能否规避。

**W4A8（PR 74379）**

3. **大 M 的 GEMM 效率低，down 最差。** 整体算力从 M=1024 起停在 31–35 TFLOPS。M=8192 时 down GEMM 用 3,603 µs、19 TFLOPS，只有 250 TFLOPS 的 8%；同 arm 的 gate_up 有 105 TFLOPS，FP8 C 的 down 写出同样 268 MB 只要 741 µs。M=4096 时 down（1.72 ms）比 FLOPs 多一倍的 gate_up（0.79 ms）还慢。hybrid kernel 和块尺寸阈值是按 GPT-OSS-20B（K=2880）调的；本层 down 的 K 只有 256，每个 workgroup 只跑 2 个 K-stage，A 的 gather、B 的解码、barrier 和逐元素写出的 epilogue 都摊不薄（据代码推断，未用计数器验证）。
4. **中间激活的 FP8 量化耗时是同数据量输入量化的 4.3 倍。** M=8192 时量化 SiLU 输出（65,536 行 × 256）用 374 µs，有效带宽 135 GB/s；元素数相同的输入量化（8,192 行 × 2,048）只要 88 µs，接近 84 µs 的带宽下限。原因是 `scaled_fp8_quant` 每行启动一个 256 线程的 block，行长 256 时只有 16 个线程在读写。SiLU-and-mul 另占一个 kernel（153 µs）。方向：把 SiLU-and-mul 和量化融合，或像 W4A4 一样放进 gate_up 的 epilogue，约可省 0.4 ms。
5. **decode（M=1–4）只达到 roofline 的 25–57%。** M=1 时 43.9 µs，roofline 为 11.2 µs：每次调用 9 个 kernel，辅助 kernel 和 launch 间隔共约 24 µs，gate_up 读权重也只有 378 GB/s（第 7.3 节）。PR 自带的 direct routing、SWMMAC 和融合加权归约的 decode 路径只对 GPT-OSS-20B 的形状（E=32、top-k 4、2880×2880、SwiGLU-OAI）开放。方向：推广到本层形状（SiLU、E=256、top-k 8）。

**W4A4（PR 72613 + 72625）**

6. **FlyDSL 路径（M>64）效率偏低。** M 从 64 到 128 时由 HIP decode 切到 FlyDSL，达到 roofline 的比例从 88% 降到 79%（同区间 W4A8 为 86%→83%，FP8 为 92%→93%）；M=128–1024 只有 70–79%（FP8 为 79–93%）。若像 FP8 一样达到 85%，M=512 的加速可从 1.61× 提到约 1.87×。M≥1536 时 gate_up 停在 120–135 TFLOPS，约为 250 TFLOPS 的一半（FP8 C 的 Triton kernel 为 164 TFLOPS）。同一专家多个行块的权重重复读取命中 L2 或 Infinity Cache，不占显存带宽；限制在 W 解码的 VALU，每条 WMMA 约配 10 条 VALU（第 7.3 节）。FlyDSL 的行块固定为 32 行，而 M≥2048 时每个专家平均有 64 行以上：更大的行块能把解码摊到更多行上，但 gate_up 已用 255 个 VGPR，需要重新划分 tile（第 11 节的 64 行块 gate_up 在 M=4096–8192 达到 186–199 TFLOPS）。
7. **M=1 只达到 roofline 的 52%。** 3 个 kernel 共 17.3 µs（roofline 11.2 µs），其中 down kernel 只读 2.2 MB 权重，带宽只有 328 GB/s（第 7.3 节）。方向：gate_up 运行时预取 down 的权重，或把两步合进一个 kernel。

**自定义 W4A8（第 11 节）**

8. **大 M 的 down 受 slot 行搬运和冷权重流限制。** M=4096 为 mem-bound 与 compute-bound 之和的 0.99×，M=8192 是 compute-bound 的 1.82×。gate_up 用 64 行块已到 186–199 TFLOPS，down 只有 90–100 TFLOPS。M=8192 时每次 256 列的 down launch 写出并读回 33.5 MB 的 BF16 slot 行，再 gather 16.8 MB 的 hq 行；去掉 GEMM 计算后时间几乎不变。每次调用还要从显存读 67 MB 冷的 w2：让 down 只读 4 个专家的 w2（结果错误，仅测时间），整层快 80–88 µs。给权重读取加 gfx12 的 `TH_LOAD_RT_NT` 提示（L2 照常缓存，Infinity Cache 不保留）后，M=4096 和 8192 快 2–3%，已默认用于 M≥2048。剩下的 53–72 µs 用向量或标量预取、其他缓存提示都收不回来；骨架里让 w2 绕过全部缓存也一样慢，代价来自从显存取 w2 本身，不是缓存污染，也不是功耗墙下的降频，具体原因未明。按 aiter MegaMoEGfx942 做的 persistent down（一个 launch 跑完所有列组，down GEMM 与 top-k 求和作为 task 交替、两份环形 slot 缓冲）只访存不算 GEMM 就要 398 µs（M=4096）和 758 µs（M=8192），与现在带 GEMM 的 down 一样慢，因此放弃；w2 常驻 L2 时同一骨架只要 207 和 528 µs，说明限制在冷 w2，而不是 launch 尾巴和 fence（第 11.4 节）。M=4096 已让两个 down launch 同时运行（两份 slot 缓冲、两个 stream），整层快 2%；把 token 分成两块、在两个 stream 上让一块的 gate_up 与另一块的 down 重叠，反而慢 23–76%；hq 按行块连续存放也更慢。gate_up 在 316 W 功耗墙下运行：去掉解码（结果错误）快 16%，去掉 epilogue 快 14%，两者都去掉达到 246 TFLOPS，与本卡最好的 FP8 GEMM 相当。epilogue 里编译器生成的 `exp`、IEEE 除法和带 NaN 检查的 BF16 转换占了大头；改用 `v_exp_f32`、`v_rcp_f32` 加一次 FMA 余数修正算 SiLU（对全部有限 BF16 输入与 torch 逐位一致）、三条整数指令做 BF16 舍入后，gate_up 快 8%，整层在 M=4096–8192 快 3.8%。剩下的大头是解码，约占 gate_up 的五分之一：每 8 个码 7 条 VALU，已是 4 位码加每组 `v_perm` 查表这种布局的下限（`v_perm` 只能用干净的 3 位索引查 8 个字节，带符号的表要 16 项）。把解码摊到更多 token 需要更多累加寄存器：128 行块（每个 wave 2 个行 tile）每条 WMMA 的解码减半，但 X 读取翻倍、WMMA 依赖更近，只快 2.4%，且要 down 配合，未采用；让每个 K block 的 WMMA 排在下一个之前（`sched_barrier`）后，整层在 M=4096–8192 又快 0.8–1.0%（第 11.4 节）。方向：同共性问题 1；冷 w2 的代价需要先弄清原因（本卡 rocprofv3 的 GL2C 等缓存计数器读数为 0）；Infinity Cache 的 no-alloc 页属性只在 DRM 接口里，KFD 没有开放。
9. **M=1–2 只达到 roofline 的 72–87%。** M=1 时唯一的融合 kernel 用 14.3 µs 读 6.5 MB 权重（按 599 GB/s 约 11 µs），多出的是 DRAM 延迟、split-K 汇合和 down workgroup 的等待；加上 CUDA graph 的 launch 间隔，单次调用 15.58 µs。

## 1. Benchmark Arms

| Arm | Source | Mechanism |
|---|---|---|
| W4A8: PR 74379 | PR head `e75320613425bd884e0c87631d4eadd205bd1c42` | MXFP4 weights; activations quantized to FP8 per token. HIP GEMM op `moe_mxfp4_gemm_rdna4` with WMMA kernels for 16/32/64-row blocks and a hybrid LDS kernel for 256-row blocks, plus separate routing, quantization, SiLU-and-mul, and top-k sum kernels |
| W4A4: PR 72613 + 72625 | PR 72625 head `74269ba747a1dc7fb23b1b0233604bf3a16145c4`, which contains PR 72613 | MXFP4 weights and MXFP4 activations, as Quark W4A4 checkpoints define them. HIP decode op `moe_mxfp4_decode_rdna4` (FP16 dot products) for 1–64 tokens; above that, FlyDSL kernels on FP8 WMMA: activation quantization, gate_up with SiLU-and-mul and MXFP4 quantization in its epilogue, and down with the router weights and the top-k sum |
| FP8 baseline | [FP8 report](./fp8-moe-r9700-pr74902-pr75022-pr72047-repro.md), section 8 | At each M, the fastest of that report's four block-FP8 arms: D (PR 72047, HIP decode kernel) at M=1–8, B (PR 74902, tuned JSON) or C (PR 75022, wave32 default rules) above |

vLLM selects the two MXFP4 arms differently. PR 74379 is opt-in: `--moe-backend rdna4` maps to the `RDNA4_MXFP4` backend and the `RDNA4Mxfp4Experts` class, for weight-only MXFP4 checkpoints. PR 72613 adds `RDNA4Mxfp4W4A4Experts`, which vLLM's MXFP4 oracle lists first for the `EMULATION` backend when a layer declares MXFP4 activations (Quark's `w_mxfp4_a_mxfp4` scheme) on RDNA4, so it is the default for W4A4 checkpoints such as `amd/Qwen4-35B-A3B-Quark-MXFP4`. PR 72625 adds the FlyDSL kernels to that class. The class falls back to vLLM's OCP MX emulation for anything its kernels do not take.

PR 74379's 8-row SWMMAC decode path applies only to GPT-OSS-20B's shape (32 experts, top-k 4, 2880×2880, SwiGLU-OAI); this layer runs its WMMA and hybrid kernels at every M. PR 72613 + 72625 target this layer's shape.

The two PR trees sit on different upstream main: PR 74379 on main from 2026-12-14, and PR 72625 on main from 2026-12-07, older than the FP8 report's base nightly (2026-12-13). The kernels that every arm shares take the same time in every tree (section 7.3: routing sort 33–35 µs and output copy 93–95 µs at M=8192). PR 72625's branch has since merged newer main (head `8cb8d4fb`, 2026-12-16). This report pins `74269ba7`; the PR's kernel and experts files are the same in both.

补充信息：
- [native HIP MXFP4 MoE for RDNA4](https://github.com/vllm-project/vllm/pull/74379)（MXFP4 × FP8，open，GPT-OSS-20B 单卡 c=1 比 Triton W4A16 高 16%）
  - 将激活per-token量化为 FP8 E4M3；
  - 路由：大批量按专家排序、补齐；激活和再次量化分开执行，最终归约另行处理
  - 路由：小批量单 token 可直接路由，并融合 down 加权归约
  - 按路由结果分组，为每个专家处理最多 8 个 routed slots，SWMMAC 指令要求 A 操作数符合 2:4 sparse 格式，因此内核把 8 个逻辑 token 行映射到 16 个 sparse rows；（大批量模式走普通 WMMA；256 行一块）
  - MXFP4权重即时解码为 E5M2，并将组 scale 折进 E5M2 指数（大批量模式权重解码后放 LDS，跨 8 个 wave 复用）
  - 每组执行一次 16×16×32 的 FP8/BF8 SWMMAC，累加器为 FP32
  - epilogue：应用折叠 scale 和激活 scale，再按需加专家 bias、乘 top-k 权重，写回输出

- [amd/Qwen4-35B-A3B-Quark-MXFP4专用优化](https://github.com/vllm-project/vllm/issues/72498) #72613 + #72625，但数值语义是 Quark 针对支持mxfp4 mfma之类的MI355转换后的 `W4A4`格式，该PR严格遵循了Quark的要求，也就是 **权重天然是mxfp4，激活也动态量化为mxfp4**，计算方式是**权重解压缩为FP8/FP16,激活动态量化为mxfp4再反量化到FP8/FP16，然后用fp8_wmma/fp16_pair_dot指令计算**，这种严格仿真mxfp4 mfma的行为保证精度跟Quark承诺的一致，但是如果简化激活不经过mxfp4的动态量化+反量化过程未必就会精度下降（待验证）；

- [Radiance](https://github.com/magiccodingman/vllm-radiance) 目前没有专门的 W4A8 MoE kernel。 仓库的 W4A8 实现用于普通 MXFP4 线性层；MoE 专家另走 AITER Triton 的 W4A16 路径（MXFP4 权重、BF16 激活），适用于 gfx1201 上符合条件的专家层。


## 2. Benchmark Problem and Method

All arms use the FP8 report's problem:

- `E=256` experts, `top-k=8`
- `K=2048` hidden size, `N=256` intermediate size (`w13` is `[256, 512, 2048]`, `w2` is `[256, 2048, 256]`)
- MXFP4 weights: E2M1 values with one E8M0 scale per 32 values along K, in the checkpoint layout (`[E, rows, K/2]` codes, low nibble first, and `[E, rows, K/32]` scales). Each weight set draws N(0, 0.05²) weights and quantizes them by the OCP MX rule (scale 2^(floor(log2 amax) − 2), nearest E2M1 value). Exact midpoints go to the smaller value, where the OCP rule rounds 0.75, 1.75 and 3.5 up to the even code; that affects 35 of the 402.7M values of a weight set.
- BF16 hidden states. W4A8 quantizes them to FP8 E4M3 per token; W4A4 quantizes them to MXFP4, as vLLM's W4A4 emulation does; SiLU-and-mul
- Random routing: each token picks 8 distinct experts with softmax weights. The seeds are the FP8 report's, so the hidden states and routings are identical

Tested M values, both arms:

```text
1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192
```

Method of [`bench_pr74379_pr72625_mxfp4_moe.py`](../scripts/vllm/bench_pr74379_pr72625_mxfp4_moe.py), which follows the FP8 benchmark, one process per arm run:

- **Serving path.** The layer is built as vLLM's MXFP4 MoE quantization methods build it. `select_mxfp4_moe_backend()` picks the backend and experts class, given `moe_backend="rdna4"` (what `--moe-backend rdna4` sets) in arm W4A8, and the activation key `kMxfp4Dynamic` (what Quark's `w_mxfp4_a_mxfp4` scheme passes) in arm W4A4. Then `convert_weight_to_mxfp4_moe_kernel_format()` converts the weights, the quant config is the one Quark's OCP MX MoE method builds, `make_mxfp4_moe_kernel()` builds the modular kernel, and the call goes through `FusedMoEKernel.apply()`. The script stops unless vLLM selects (`RDNA4_MXFP4`, `RDNA4Mxfp4Experts`) in arm W4A8 and (`EMULATION`, `RDNA4Mxfp4W4A4Experts`) in arm W4A4.
- **Cold weights.** A timed round is 32 calls, each with its own hidden states and routing, alternating between two weight sets. MXFP4 weights are about half the size of FP8 weights, so one round reads 164–408 MB of distinct expert weights, 2.6–6.4× the 64 MB Infinity Cache (FP8: 309–768 MB). Section 7.5 repeats the run with 16 weight sets.
- **CUDA graph replay.** The round is captured in one CUDA graph and replayed, so host launch gaps are not timed. Per-call time is replay time / 32; each process takes the median of 10 trials of at least 50 ms each.
- **Checked call.** Before timing, one call per M records which PR kernels ran (`kernel_hit`, `path`, `kernel_calls`), PR 74379's row-block size (`block_size_m`), and the relative L2 error against an FP32 reference with dequantized weights and unquantized activations. Arm W4A4 is also compared with vLLM's OCP MX emulation experts (`OCP_MXQuantizationEmulationTritonExperts`), whose results its kernels replace.
- **Order.** A fresh process per arm run, in `W4A8-W4A4-W4A4-W4A8` order (section 6). Each result is the median of an arm's two process runs.
- **FP8 side.** The FP8 numbers are the FP8 report's. A rerun of its runner in the same session as this run reproduces them (section 7.6).

## 3. Environment and Source Preparation

### 3.1 Host and containers

Same host and image as the FP8 report: one RX 9070 XT (`gfx1201`, 16 GiB VRAM, 64 MB Infinity Cache, 317 W power cap) and a Ryzen 7 9800X3D, whose iGPU (`gfx1036`) `HIP_VISIBLE_DEVICES=0` keeps out of the containers. The GPU is shared, so check before every run that no other process uses it:

```bash
rocm-smi --showpids
```

Each PR gets its own container from the same image, with `$HOME/work` mounted at `/work`:

```bash
export IMG=vllm/vllm-openai-rocm:nightly-5a571ad7f7cbdfbd64085ec3302778e4de522409
mkdir -p "$HOME/work"

start_ctr() {  # $1 = container name
  docker run -d --name "$1" --ipc=host --shm-size 16g \
    --device /dev/kfd --device /dev/dri --group-add video \
    --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
    -v "$HOME/work:/work" -e HIP_VISIBLE_DEVICES=0 \
    --entrypoint sleep "$IMG" infinity
}
start_ctr w4a8-pr74379   # arm W4A8
start_ctr w4a8-pr72625   # arm W4A4
```

Do not add `--network=host` to the rootless Docker container; in this environment it hid `/sys/class/kfd`. The FP8 control runs of sections 7.5 and 7.6 also need the FP8 report's containers (`w4a8-base`, `w4a8-pr75022`, `w4a8-pr72047`, built as in its section 3).

The image already contains FlyDSL 0.5.5, which PR 72625's kernels need. Software versions are those of the FP8 report: PyTorch `2.14.0+rocm10.1.0`, HIP `7.16.26385`, Triton `3.8.0+git669b31ac.rocm10.1.0`, ROCm `10.1.0`. Every Python process in this image prints a rocprofiler `[queue-intercept]` warning at start; it comes from the image and appears in all arms, the FP8 ones included.

### 3.2 PR source trees

Use the vLLM clone of the FP8 report's section 3.2 (`/work/vllm-src`) and add a worktree for each PR inside a container, so the worktrees record `/work/...` paths:

```bash
docker exec -w /work/vllm-src w4a8-pr74379 bash -lc '
  git config --global --add safe.directory "*"
  git fetch origin pull/74379/head:pr74379 pull/72625/head:pr72625
  git worktree add /work/vllm-74379 e75320613425bd884e0c87631d4eadd205bd1c42
  git worktree add /work/vllm-72625 74269ba747a1dc7fb23b1b0233604bf3a16145c4
'
```

`74269ba7` is still in PR 72625's history after the later merge of main. If a pinned SHA is no longer reachable after a force-push, use the current PR head and record its SHA with the results.

### 3.3 Build PR 74379 and PR 72625

Build each PR tree editably in its own container:

```bash
for pr in 74379 72625; do
  docker exec -w /work/vllm-$pr w4a8-pr$pr bash -lc '
    git config --global --add safe.directory "*"
    pip uninstall -y vllm
    export VLLM_TARGET_DEVICE=rocm PYTORCH_ROCM_ARCH=gfx1201 MAX_JOBS=10
    pip install -e . --no-build-isolation --no-deps -v
  ' 2>&1 | tee "$HOME/work/build-$pr.log"
done
```

If the build stops on a missing build tool (for example `cmake`, `ninja`, or `setuptools_scm`), install only that tool; do not reinstall torch, triton, or flydsl. Then check the builds (from `/tmp`; the image's `/app` holds a `vllm` folder that shadows the package):

```bash
for c in w4a8-pr74379 w4a8-pr72625; do
  docker exec -i -w /tmp $c python3 - <<'EOF'
import torch, vllm, vllm._rocm_C  # noqa: F401
from importlib.metadata import version
ops = [op for op in ("moe_mxfp4_gemm_rdna4", "moe_mxfp4_decode_rdna4") if hasattr(torch.ops._rocm_C, op)]
print(version("vllm"), vllm.__file__, "PR ops:", ops, "flydsl:", version("flydsl"))
EOF
done
```

Expected output:

```text
0.35.0rc1.dev1007+ge75320613.rocm101 /work/vllm-74379/vllm/__init__.py PR ops: ['moe_mxfp4_gemm_rdna4'] flydsl: 0.5.5
0.35.0rc1.dev452+g74269ba74.rocm101 /work/vllm-72625/vllm/__init__.py PR ops: ['moe_mxfp4_decode_rdna4'] flydsl: 0.5.5
```

## 4. Benchmark Procedure

[`run_pr74379_pr72625_mxfp4_moe.sh`](../scripts/vllm/run_pr74379_pr72625_mxfp4_moe.sh) checks that each container runs the expected vLLM build (`+ge75320613`, `+g74269ba74`), copies the benchmark into the containers, runs the four processes of section 6, and compares each M with the fastest arm of the FP8 report's `summary.jsonl`. It does not create or remove containers, and it deletes its files in the containers afterwards.

```bash
rocm-smi --showpids    # GPU 0 must be idle
scripts/vllm/run_pr74379_pr72625_mxfp4_moe.sh
```

Settings are environment variables, and the defaults are the values used here: `MS=1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192`, `ROUTINGS=32`, `WEIGHT_SETS=2`, `TRIALS=10`, `OUT=logs/pr74379-pr72625-mxfp4-moe-r9700`, and `FP8_SUMMARY=logs/pr74902-pr75022-fp8-moe-r9700/summary.jsonl`. The run took about 1.5 minutes.

The runner writes to `$OUT`:

- `74379.jsonl`, `72625.jsonl`: one row per process run and M, two runs per arm
- `summary.jsonl`: per M, the fastest FP8 arm and its time, each MXFP4 arm's two runs, their median, and the speedup over the fastest FP8 arm
- `console.log`: benchmark output, including each process's vLLM and FlyDSL versions, the selected backend and experts class, and W4A4's kernel limits

The checks of sections 7.5 and 7.6 ran right after, in this order:

```bash
L=$PWD/logs/pr74379-pr72625-mxfp4-moe-r9700
OUT=$L/fp8-control scripts/vllm/run_pr74902_pr75022_fp8_moe.sh                        # FP8, 2 weight sets
OUT=$L/ws16/fp8 WEIGHT_SETS=16 scripts/vllm/run_pr74902_pr75022_fp8_moe.sh             # FP8, 16 weight sets
OUT=$L/ws16 WEIGHT_SETS=16 FP8_SUMMARY=$L/ws16/fp8/summary.jsonl \
  scripts/vllm/run_pr74379_pr72625_mxfp4_moe.sh                                        # MXFP4, 16 weight sets
```

Each took about 1.5–2 minutes. To run one arm by hand, use the container with the arm's build, for example:

```bash
docker cp scripts/vllm/bench_pr74379_pr72625_mxfp4_moe.py w4a8-pr72625:/tmp/
docker exec -w /tmp w4a8-pr72625 python3 bench_pr74379_pr72625_mxfp4_moe.py \
  --arm 72625 --M 1 --M 64 --M 128 --M 8192 --out /tmp/72625.jsonl
```

Arm W4A8 runs in `w4a8-pr74379` with `--arm 74379`. `--out` appends, so delete the file before a new run.

## 5. Reproduction Files

- Benchmark: [`scripts/vllm/bench_pr74379_pr72625_mxfp4_moe.py`](../scripts/vllm/bench_pr74379_pr72625_mxfp4_moe.py)
- Runner: [`scripts/vllm/run_pr74379_pr72625_mxfp4_moe.sh`](../scripts/vllm/run_pr74379_pr72625_mxfp4_moe.sh)
- Kernel-trace analysis (section 7.3): [`scripts/vllm/kernel_trace_per_call.py`](../scripts/vllm/kernel_trace_per_call.py)
- FP8 benchmark and runner: those of the [FP8 report](./fp8-moe-r9700-pr74902-pr75022-pr72047-repro.md), section 6
- FlyDSL W4A8 (section 11): [`scripts/w4a8-flydsl/`](../scripts/w4a8-flydsl/)
- Raw logs: [`logs/pr74379-pr72625-mxfp4-moe-r9700/`](../logs/pr74379-pr72625-mxfp4-moe-r9700/)

## 6. Run Order

The runner executes four fresh processes:

```text
W4A8 (PR 74379)
W4A4 (PR 72613 + 72625)
W4A4 (PR 72613 + 72625)
W4A8 (PR 74379)
```

Both arms run every M in `MS`. For each arm, it uses the median of its two process runs. The mirrored order gives both arms the same average position in the sequence, so slow drift in GPU temperature or clocks affects both alike.

## 7. Results

### 7.1 Side by side with the fastest FP8 arm

Each cell is the median per-call latency in `µs`. The factor in parentheses is the speedup over the fastest FP8 arm at the same M, `FP8 µs / arm µs`; above 1× is faster than FP8. **Bold** marks the fastest of the three. FP8 arms: A base, B PR 74902, C PR 75022, D PR 72047. The last two columns show the PR kernels that ran in the checked call.

| M | Fastest FP8 (`µs`) | W4A8: PR 74379 (`µs`) | W4A4: PR 72613 + 72625 (`µs`) | W4A8 kernels | W4A4 kernels |
|---:|---:|---:|---:|---|---|
| 1 | 31.14 (D) | 43.89 (0.71×) | **21.28 (1.46×)** | WMMA, 16-row blocks | HIP decode |
| 2 | 50.33 (D) | 52.13 (0.97×) | **30.33 (1.66×)** | WMMA, 16-row blocks | HIP decode |
| 4 | 88.25 (D) | 74.45 (1.19×) | **51.60 (1.71×)** | WMMA, 16-row blocks | HIP decode |
| 8 | 164.38 (D) | 111.19 (1.48×) | **90.70 (1.81×)** | WMMA, 16-row blocks | HIP decode |
| 16 | 299.88 (B) | 173.98 (1.72×) | **155.26 (1.93×)** | WMMA, 16-row blocks | HIP decode |
| 32 | 466.67 (B) | 270.90 (1.72×) | **246.90 (1.89×)** | WMMA, 16-row blocks | HIP decode |
| 64 | 634.34 (C) | 363.83 (1.74×) | **353.22 (1.80×)** | WMMA, 16-row blocks | HIP decode |
| 128 | 714.03 (C) | **423.10 (1.69×)** | 444.14 (1.61×) | WMMA, 16-row blocks | FlyDSL |
| 256 | 753.48 (B) | 474.37 (1.59×) | **463.14 (1.63×)** | WMMA, 16-row blocks | FlyDSL |
| 512 | 799.58 (B) | 509.22 (1.57×) | **496.35 (1.61×)** | WMMA, 32-row blocks | FlyDSL |
| 1024 | 871.11 (B) | 774.91 (1.12×) | **527.94 (1.65×)** | WMMA, 32-row blocks | FlyDSL |
| 2048 | 1064.33 (B) | 1460.49 (0.73×) | **721.04 (1.48×)** | WMMA, 64-row blocks | FlyDSL |
| 4096 | 1500.03 (C) | 3270.78 (0.46×) | **1302.18 (1.15×)** | hybrid, 256-row blocks | FlyDSL |
| 8192 | **2532.19 (C)** | 6574.70 (0.39×) | 2902.69 (0.87×) | hybrid, 256-row blocks | FlyDSL |

PR 74379 picks the row-block size from the routed slots per expert, `M × 8 / 256`: 16 rows up to 8 slots, 32 up to 32, 64 up to 96, and 256 above (`mxfp4_moe_block_size_rdna4` in `csrc/rocm/moe_mxfp4_gemm_rdna4.cu`). Blocks of 16–64 rows run the WMMA kernel, blocks of 256 rows the hybrid kernel, which stages the decoded weights in LDS.

### 7.2 Bandwidth and compute

| M | Experts/call | Weight GB/s: FP8 best | Weight GB/s: W4A8 | Weight GB/s: W4A4 | TFLOPS: FP8 best | TFLOPS: W4A8 | TFLOPS: W4A4 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8.0 | 404 (63%) | 152 (24%) | 314 (49%) | 0.81 | 0.57 | 1.18 |
| 2 | 15.8 | 495 (77%) | 254 (40%) | 436 (68%) | 1.00 | 0.97 | 1.66 |
| 4 | 30.6 | 546 (85%) | 344 (54%) | 496 (77%) | 1.14 | 1.35 | 1.95 |
| 8 | 57.6 | 551 (86%) | 433 (68%) | 531 (83%) | 1.22 | 1.81 | 2.22 |
| 16 | 103.0 | 540 (84%) | 495 (77%) | 554 (87%) | 1.34 | 2.31 | 2.59 |
| 32 | 163.3 | 551 (86%) | 504 (79%) | 553 (86%) | 1.73 | 2.97 | 3.26 |
| 64 | 222.4 | 552 (86%) | 511 (80%) | 526 (82%) | 2.54 | 4.43 | 4.56 |
| 128 | 251.8 | 555 (87%) | 497 (78%) | 474 (74%) | 4.51 | 7.61 | 7.25 |
| 256 | 255.9 | 534 (83%) | 451 (70%) | 462 (72%) | 8.55 | 13.58 | 13.91 |
| 512 | 256.0 | 504 (79%) | 420 (66%) | 431 (67%) | 16.11 | 25.30 | 25.96 |
| 1024 | 256.0 | 462 (72%) | 276 (43%) | 405 (63%) | 29.58 | 33.26 | 48.81 |
| 2048 | 256.0 | 378 (59%) | 146 (23%) | 297 (46%) | 48.42 | 35.29 | 71.48 |
| 4096 | 256.0 | 268 (42%) | 65 (10%) | 164 (26%) | 68.72 | 31.52 | 79.16 |
| 8192 | 256.0 | 159 (25%) | 33 (5%) | 74 (12%) | 81.42 | 31.36 | 71.02 |

How the columns are estimated:

- **Experts/call:** distinct experts that one call routes to, averaged over the 32 routings of each M. The routings are the FP8 report's, so the counts are those of its section 8.
- **Weight GB/s:** Experts/call × bytes per expert / latency, as a percentage of the 640 GB/s GDDR6 spec (measured copy bandwidth: 599 GB/s, 94% of spec). An MXFP4 expert is 835,584 bytes (`w13` and `w2` codes plus one E8M0 byte per 32 weights, 0.53 byte per weight); an FP8 expert is 1,573,248 bytes, 1.88× more. The column counts only the expert weights. They are most of the traffic up to a few hundred tokens; above that, activation and intermediate buffers, which the column leaves out, grow with M.
- **TFLOPS:** useful FLOPs, `2 × M × 8 × (512 × 2048 + 2048 × 256)`, divided by the latency. The FP8 dense spec is 389.3 TFLOPS; the W4A8 GEMMs and the W4A4 FlyDSL GEMMs run on the same FP8 matrix instructions.

From M=4 to M=64, W4A4 reads the weights at 77–87% of the spec bandwidth, about as fast as the fastest FP8 arm reads its own weights (84–86%), so it gains close to the full 1.88× byte ratio. W4A8 reads them at 68–80% from M=8 to M=128. Above M=512, both MXFP4 arms fall off: W4A8's compute stays at 31–35 TFLOPS from M=1024 to M=8192, and W4A4's at 71–79 TFLOPS from M=2048 up, where the fastest FP8 arm runs at 48–81 TFLOPS.

### 7.3 Where the time goes

Per-kernel times from `rocprofv3` kernel traces of one benchmark process per arm and M, as medians over the timed calls. The tracer adds about 3 µs of idle time between kernels, so the traced call is longer than the benchmark latency. To reproduce, trace one M and split the trace into calls at a kernel that runs once per call:

```bash
docker cp scripts/vllm/bench_pr74379_pr72625_mxfp4_moe.py w4a8-pr72625:/tmp/
docker cp scripts/vllm/kernel_trace_per_call.py w4a8-pr72625:/tmp/
docker exec -w /tmp w4a8-pr72625 rocprofv3 --kernel-trace -d /tmp/rp -o run --output-format csv -- \
  python3 /tmp/bench_pr74379_pr72625_mxfp4_moe.py --arm 72625 --M 8192 --trials 3 --out /tmp/rp.jsonl
docker exec -w /tmp w4a8-pr72625 python3 /tmp/kernel_trace_per_call.py /tmp/rp/run_kernel_trace.csv moe_align_block_size
```

Marker kernels: `moe_align_block_size` for W4A8 at any M, for W4A4 above 64 tokens, and for FP8 arm C; `gate_up_kernel` for W4A4 up to 64 tokens; `per_token_group_quant` for FP8 arm D (use the FP8 benchmark in the FP8 containers).

At M=1 (`µs`):

| Per call | FP8 D: PR 72047 | W4A8: PR 74379 | W4A4: PR 72613 |
|---|---:|---:|---:|
| Kernels | 4 | 9 | 3 |
| gate_up kernel | 14.7 | 11.8 | 9.4 |
| down kernel | 8.1 | 7.9 | 6.8 |
| Other kernels | 2.5 | 10.5 | 1.0 |
| Kernel time | 25.2 | 30.2 | 17.3 |
| Benchmark latency (no tracer) | 31.1 | 43.9 | 21.3 |
| Latency minus kernel time | 5.9 | 13.7 | 4.0 |

The other kernels are FP8 D's input quantization and output copy, W4A4's output copy, and W4A8's routing sort (2), FP8 quantization of the input and of the SiLU output (2), SiLU-and-mul, top-k sum, and output copy. In the CUDA graph, each kernel adds about 1.5 µs of launch gap, so the kernel count matters at M=1. The MXFP4 kernels do not read their weights faster than the FP8 HIP kernels: the gate_up kernels read at 571 GB/s (FP8 D, 8.4 MB), 378 GB/s (W4A8, 4.5 MB), and 474 GB/s (W4A4, 4.5 MB). W4A4 is faster because it reads half the bytes and launches three kernels.

At M=8192 (`µs`; TFLOPS of the GEMMs in parentheses):

| Per call | FP8 C: PR 75022 | W4A8: PR 74379 | W4A4: PR 72613 + 72625 |
|---|---:|---:|---:|
| Routing sort | 35 | 33 | 34 |
| Input quantization | 88 | 88 | 80 |
| gate_up GEMM | 839 (164) | 1,305 (105) | 1,079 (127) |
| SiLU-and-mul and its quantization | 131 | 153 + 374 | in the gate_up epilogue |
| down GEMM | 741 (93) | 3,603 (19) | 1,113 (62) |
| Top-k sum | 553 | 654 | in the down GEMM |
| Output copy and other | 94 | 95 | 94 |
| Kernel time | 2,481 | 6,304 | 2,400 |
| Idle after the kernels longer than 1 ms | none | 556 (278 + 278) | 556 (279 + 278) |
| Traced call | 2,531 | 6,893 | 2,974 |
| Benchmark latency (no tracer) | 2,532 | 6,575 | 2,903 |

W4A4 fuses SiLU-and-mul, its quantization, the router weights, and the top-k sum into its two GEMMs, so its kernels take 3% less time than FP8 C's although each of its GEMMs is slower. Both of its GEMMs run longer than 1 ms, and the 0.56 ms of idle time after them (section 7.4) makes the call 15% slower than FP8. W4A8's down GEMM runs at 19 TFLOPS, and its separate SiLU, quantization, and top-k sum kernels add another 1.2 ms. The W4A8 process traced here is 4.8% slower than the benchmark median; W4A8's two benchmark runs at M=8192 differ by 4.0% (section 7.6).

W4A4 from M=128 to M=8192 (`µs`, one traced process per M). TFLOPS count the padded rows (row blocks × 32); the slot traffic is the BF16 slot rows that down writes and reads back for the top-k sum; other kernels are the routing sort, input quantization, counter reset, and output copy:

| M | Row blocks per expert | gate_up (TFLOPS) | down (slot traffic, MB) | Other kernels | Traced call | Weight GB/s (7.2) |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1.00 | 282 (60) | 137 (8) | 9 | 452 | 474 |
| 512 | 1.00 | 300 (57) | 167 (34) | 16 | 505 | 431 |
| 1024 | 1.46 | 282 (89) | 202 (67) | 29 | 535 | 405 |
| 1536 | 2.00 | 290 (119) | 239 (101) | 39 | 590 | – |
| 2048 | 2.47 | 344 (123) | 284 (134) | 50 | 701 | 297 |
| 4096 | 4.48 | 619 (124) | 535 (268) | 98 | 1,284 | 164 |
| 8192 | 8.49 | 1,079 (135) | 1,111 (537) | 208 | 2,974 (556 idle) | 74 |

- From M=1024 to M=8192 the call grows by 2,438 µs: gate_up +797, down +910, other kernels +179, idle after the long kernels +550.
- **gate_up turns from weight-bound to compute-bound at M≈1024**, where an expert has 32 rows on average, FlyDSL's fixed row block. Up to M=512 every expert has one block and gate_up takes the time of reading `w13` (about 500 GB/s). From M=512 to M=1536 the block count doubles but gate_up stays at 282–300 µs, so an expert's repeated weight reads hit L2 or the Infinity Cache. From M=1536 up it stays at 120–135 TFLOPS. A static count of the dumped ISA gives about 10 VALU instructions per WMMA, most of them the E2M1→E4M3 decode, issued on the same SIMDs as the WMMAs (`SQ_INSTS_*` counters read 0 on this system, so this is not counter-verified).
- **down moves the slot rows through memory.** Each token writes 8 BF16 rows and reads them back for the top-k sum, 64 KB per token: 67 MB at M=1024, as much as `w2` (71 MB), and 537 MB at M=8192. Counted as a full round trip, M=512–4096 reach 642–753 GB/s, above the 599 GB/s copy bandwidth, so part of the read-back hits the Infinity Cache; at M=8192 a column group's slot rows (about 67 MB) exceed the 64 MB cache and the rate drops to 577 GB/s.
- **Section 7.2's weight GB/s is fixed weight bytes / latency.** It measures weight reads only while they dominate, up to M≈1024; above that it halves with each doubling of M.

### 7.4 Kernels longer than 1 ms

In every trace, the next kernel starts 3–12 µs after the previous one ends, except after kernels that run longer than about 1 ms, where it starts 272–283 µs later. This happens after W4A4's two GEMMs at M=8192 (1.08 and 1.11 ms) but not at M=6144 (0.89 and 0.74 ms), and after W4A8's down GEMM at M=4096 (1.72 ms) but not after its gate_up GEMM there (0.79 ms). No FP8 kernel runs longer than 1 ms at M≤8192.

It is not specific to the PR kernels, to CUDA graphs, or to the tracer. A PyTorch elementwise kernel shows it, traced (0.88 ms kernel: 12.6 µs idle after it; 1.33 ms kernel: 276 µs) and timed without the tracer. A plain HIP program without PyTorch shows it too, 200–230 µs per kernel. Running the benchmark round eagerly instead of as a CUDA graph does not remove it. The cause was not identified; it may be specific to this driver and firmware. It costs W4A4 about 0.55 ms at M=8192 (19% of its latency), and W4A8 about 0.28 ms at M=4096 and 0.55 ms at M=8192.

The [ROCm/rocm-systems#13775](https://github.com/ROCm/rocm-systems/issues/13775) reports & tracks the same issue, and [PR #10](https://github.com/sammysun0711/rdna4-rocm-playbook/pull/10) of this repository investigates it further.

<details>
<summary>Reproduce the idle time after long kernels</summary>

Run in any of the containers. Without the effect, the second kernel takes 1.5× the first:

```bash
docker exec -i -w /tmp w4a8-base python3 - <<'EOF'
import torch

res = []
for n in (2**27, 3 * 2**26):  # x.mul_() over 128M and 192M BF16 values: about 0.9 and 1.35 ms
    x = torch.ones(n, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        x.mul_(1.0001)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(20):
        x.mul_(1.0001)
    e.record()
    e.synchronize()
    res.append(s.elapsed_time(e) * 1e3 / 20)
print(f"128M: {res[0]:.1f} us, 192M: {res[1]:.1f} us, excess over 1.5x: {res[1] - 1.5 * res[0]:.1f} us")
EOF
```

Here it printed `128M: 892.1 us, 192M: 1583.9 us, excess over 1.5x: 245.7 us`. The same test as a HIP program (a grid-stride `x[i] *= 1.0001f` over 64M, 96M, and 128M floats, 20 launches each, built with `hipcc --offload-arch=gfx1201`) gave 927.9, 1619.3, and 2057.3 µs per kernel: 227 and 201 µs above linear scaling.

</details>

### 7.5 Cold-weight check: 16 weight sets

With two weight sets, a call can find part of its weights in the Infinity Cache when the same weight set ran two calls earlier and the calls are small. Smaller weights make this more likely, and MXFP4 weights are half the size of FP8 weights. With 16 weight sets, a round reads 202–3,264 MB, and the same weight set returns only every 16 calls. The run used the commands of section 4.

| M | Fastest FP8, 16 sets (`µs`) | W4A8, 16 sets (`µs`) | vs. 2 sets | W4A4, 16 sets (`µs`) | vs. 2 sets |
|---:|---:|---:|---:|---:|---:|
| 1 | 31.20 | 43.40 (0.72×) | -1.1% | **22.89 (1.36×)** | +7.6% |
| 2 | 50.40 | 52.22 (0.97×) | +0.2% | **33.50 (1.50×)** | +10.4% |
| 4 | 88.28 | 74.65 (1.18×) | +0.3% | **55.58 (1.59×)** | +7.7% |
| 8 | 164.46 | 115.01 (1.43×) | +3.4% | **91.90 (1.79×)** | +1.3% |
| 16 | 299.71 | 181.76 (1.65×) | +4.5% | **155.42 (1.93×)** | +0.1% |
| 32 | 466.81 | 284.58 (1.64×) | +5.0% | **247.33 (1.89×)** | +0.2% |
| 64 | 634.30 | 382.44 (1.66×) | +5.1% | **354.18 (1.79×)** | +0.3% |
| 128 | 714.45 | **444.20 (1.61×)** | +5.0% | 444.71 (1.61×) | +0.1% |
| 256 | 753.63 | 493.60 (1.53×) | +4.1% | **462.35 (1.63×)** | -0.2% |
| 512 | 800.73 | 528.18 (1.52×) | +3.7% | **494.77 (1.62×)** | -0.3% |
| 1024 | 871.10 | 779.62 (1.12×) | +0.6% | **528.13 (1.65×)** | 0.0% |
| 2048 | 1064.33 | 1471.26 (0.72×) | +0.7% | **723.97 (1.47×)** | +0.4% |
| 4096 | 1501.57 | 3257.62 (0.46×) | -0.4% | **1304.99 (1.15×)** | +0.2% |
| 8192 | **2560.98** | 6603.23 (0.39×) | +0.4% | 2909.72 (0.88×) | +0.2% |

- **W4A4, M=1–4:** 7.6–10.4% slower with 16 weight sets, so with two sets part of its weights came from the Infinity Cache. Its speedup over FP8 drops from 1.46–1.71× to 1.36–1.59×. A served model reads every layer's experts once per step, with gigabytes of other weights in between, so the 16-set numbers are the closer estimate there. In an earlier exploratory run, 32 weight sets gave the same W4A4 times as 16 (within 0.1% at M=1–16).
- **W4A8, M=8–512:** 3.4–5.1% slower with 16 weight sets. Cache reuse does not explain this: from M=128 up, every call reads all 256 experts of its weight set (214 MB, 3.3× the Infinity Cache) with either setting. The cause was not investigated. W4A8 at M=1–4 and both arms from M=1024 up change by at most 1.1%.
- **FP8:** the fastest FP8 arm changes by at most 0.12% against the same-session run with two weight sets, so the comparison above is like for like. Its M=8192 time is 1.1% above the FP8 report's in both same-session runs (section 7.6).

### 7.6 Checks

All from the runs of sections 7.1 and 7.5:

- All 56 rows of each run (2 arms × 14 M × 2 process runs) ran as CUDA graph replays.
- `kernel_hit` is true in every row. W4A8 ran `moe_mxfp4_gemm_rdna4` twice per call with the block sizes of section 7.1. W4A4 ran `moe_mxfp4_decode_rdna4` once per call up to M=64 and the FlyDSL `mxfp4_moe` above. W4A4's kernel limits, chosen from the weight scales at load, were 64 tokens for the decode op and 65,535 for the FlyDSL kernels, both with folded weight scales.
- The two process runs of an arm differ by at most 0.22% (W4A4) and at most 1.16% (W4A8, M≤4096). W4A8 at M=8192 is the exception: 6,445.5 vs. 6,703.9 µs (4.0%), and 4.2% with 16 weight sets, although within each process its 10 trials agree within 0.2%. Within a process, the 10 trials span at most 2% except at M=1 (up to 6.1%).
- The relative L2 error against the FP32 reference is 0.040–0.046 for W4A8, the size of the FP8 activation-quantization error (the FP8 arms: 0.041–0.045), and 0.202–0.217 for W4A4, the size of the MXFP4 activation-quantization error. W4A4's output is bit-identical to vLLM's OCP MX emulation experts at every M (relative error 0.0), as PR 72613 and PR 72625 state for their test cases.
- FP8 control: the FP8 report's runner, rerun in the same session, reproduces that report's numbers within 0.38% for every arm at M≤4096, and within 1.1% at M=8192. The fastest FP8 arm's time differs by at most 0.14% at M≤4096.
- Cross-check: PR 72613 reports this MoE layer (Qwen4-35B-A3B at TP2 on R9700s) at 17 µs for 1 token, 56 µs for 4, and 366 µs for 64; here W4A4 takes 21.3, 51.6, and 353.2 µs, and its kernels take 17.3 µs at M=1 (section 7.3). PR 72625 reports 0.90 ms at 2,491 tokens; here W4A4 takes 0.72 ms at 2,048 and 1.30 ms at 4,096 tokens.

## 8. Interpretation

- **M=1–8 (decode): W4A4 is the fastest.** It is 1.46–1.81× faster than the fastest FP8 arm, PR 72047's HIP decode path (1.36–1.79× with cold weights). Its decode op launches two kernels, which read the MXFP4 weights directly. W4A8 is slower than FP8 at M=1 (0.71×) and equal at M=2 (0.97×): its two GEMMs are faster than FP8 D's (19.7 vs. 22.8 µs at M=1), but its nine kernels per call add about 24 µs. It passes FP8 from M=4 (1.19×) and reaches 1.48× at M=8.
- **M=16–512: both MXFP4 arms are 1.57–1.93× faster than FP8**, close to the 1.88× ratio of weight bytes. W4A4 is 1.61–1.93× and W4A8 1.57–1.74× faster (1.52–1.66× with cold weights). From M=64 to M=512 the two are within 3% of each other, except at M=128, where W4A8 is 5% faster.
- **M=1024–8192: W4A4 keeps most of its lead, W4A8 loses it.** W4A4 is 1.65× faster at M=1024, 1.48× at M=2048, and 1.15× at M=4096. At M=8192 it reaches 0.87× of FP8's speed: the 0.56 ms of idle time after its two GEMMs (section 7.4) outweighs its 3% shorter kernel time. W4A8 is 1.12× faster at M=1024 and reaches 0.39–0.73× of FP8's speed from M=2048 up: its compute stays at 31–35 TFLOPS, its down GEMM runs at 19 TFLOPS at M=8192, and its separate SiLU, quantization, and top-k sum kernels cost 1.2 ms there.
- **W4A8 vs. W4A4:** W4A4 is faster at 13 of 14 batch sizes: by 2–12% from M=16 to M=512 except M=128, and by 1.2–2.5× at M=1–8 and M≥1024. PR 74379 was tuned on GPT-OSS-20B, whose decode steps take its SWMMAC path; this layer never does.
- **The formats are not interchangeable.** PR 74379 serves weight-only MXFP4 checkpoints (W4A16 semantics, run as W4A8) and has to be enabled with `--moe-backend rdna4`. PR 72613 + 72625 serve W4A4 checkpoints, which define MXFP4 activations; vLLM picks them for such checkpoints by default. A W4A4 checkpoint's accuracy is set by its quantization, not by these kernels: on random data, its MXFP4 activations give a 0.20–0.22 layer error against FP32 where FP8 activations give 0.04.

## 9. Limitations

- Operator-level benchmark of one MoE layer. No model loading, attention, KV cache, sampling, or end-to-end serving.
- Synthetic weights (N(0, 0.05²) quantized to MXFP4) and uniform random routing. Real routing is skewed, which changes how many experts a step touches. The relative errors are for random data and do not measure model accuracy.
- One RX 9070 XT (317 W power cap). The PRs target the Radeon AI PRO R9700, which has the same chip but different power and clock limits.
- Each result is the median of two process runs. Differences below about 1% are within run-to-run variation, except for W4A8 at M=8192 (4%).
- The idle time after kernels longer than 1 ms (section 7.4) is a property of this system. On a system without it, W4A4 at M=8192 and W4A8 at M≥4096 would be about 0.28 ms faster per long kernel.
- The arms run on vLLM trees with different upstream bases (section 1). PR 72625's branch has merged newer main since; its kernels are unchanged, but its oracle file now comes from newer main, and its selection there was not rerun.
- In the PR 74379 tree, the compressed-tensors MXFP4 MoE method (`PackedMxfp4MoEMethod`) builds its quant config with GPT-OSS's SwiGLU constants (`swiglu_limit=7.0`) for every model, so a SiLU layer loaded that way runs a clamped SiLU-and-mul. This benchmark uses the quant config of Quark's `w_mxfp4` method, which has no clamp. The clamp changes only the activation kernel and was not measured.
- PR 74379's limits: gfx12 only, SiLU or SwiGLU-OAI, no expert parallelism, and weight scales within 26 E8M0 steps per output column (checked at load). PR 72613 + 72625's limits: SiLU, BF16 input, no bias or LoRA, hidden and intermediate sizes the kernels cover, weight scales up to 2^125 (decode) and 2^121 (FlyDSL), and above 64 tokens FlyDSL installed and no expert parallelism; everything else runs the emulation.

## 10. Raw Logs

- [`logs/pr74379-pr72625-mxfp4-moe-r9700/`](../logs/pr74379-pr72625-mxfp4-moe-r9700/): the run behind sections 7.1 and 7.2 (`74379.jsonl`, `72625.jsonl`, `summary.jsonl`, `console.log`)
- [`fp8-control/`](../logs/pr74379-pr72625-mxfp4-moe-r9700/fp8-control/): the same-session FP8 rerun with two weight sets (section 7.6)
- [`ws16/`](../logs/pr74379-pr72625-mxfp4-moe-r9700/ws16/) and [`ws16/fp8/`](../logs/pr74379-pr72625-mxfp4-moe-r9700/ws16/fp8/): the MXFP4 and FP8 runs with 16 weight sets (section 7.5)
- [`logs/w4a8-flydsl-r9700/`](../logs/w4a8-flydsl-r9700/): the FlyDSL W4A8 run of section 11 (`flydsl-w4a8.jsonl`, `console.log`), and in [`ws16/`](../logs/w4a8-flydsl-r9700/ws16/) its run with 16 weight sets

## 11. FlyDSL W4A8 Following aiter's A8W4 Flow

A W4A8 MoE for this layer in FlyDSL 0.5.5 (the version in this report's image), run with this report's problem and method: [`scripts/w4a8-flydsl/`](../scripts/w4a8-flydsl/). Its GEMMs follow the computation flow of the gfx942 A8W4 GEMM in [luocheng25/aiter@luocheng/gemm-a8w4](https://github.com/luocheng25/aiter/tree/luocheng/gemm-a8w4) (`aiter/ops/flydsl/kernels/gemm_a8w4_ptpc`, tag `gemm-a8w4-M13`, commit `661cc60`); the MoE parts (routing, SiLU-and-mul, top-k sum) are added around them. It is a standalone op with the benchmark's interface, not a vLLM backend.

### 11.1 Computation flow

| Step | aiter A8W4 (gfx942) | This implementation (gfx1201) |
|---|---|---|
| Activations | per-token FP8 E4M3FNUZ, scale = amax / FP8 max | per-token FP8 E4M3FN (max 448), IEEE division, round to nearest even |
| Weights at load | MXFP4 codes in MFMA operand order; per-32 group delta = min(row max E8M0 − group E8M0, 11), groups further down flushed to 0; row factor 2^(row max − 132) | the same in WMMA 16×16×16 operand order; row factor 2^(row max − 133) for E4M3FN |
| Decode | 8-entry `v_perm` table per group, the delta folded into the exponent byte, sign OR'ed in | the same table |
| GEMM | FP8 MFMA, fp32 accumulation over all K, no per-group FMA | FP8 WMMA (`v_wmma_f32_16x16x16_fp8_fp8`), the same |
| Epilogue | × row factor × token scale | the same; gate_up adds SiLU-and-mul (BF16 roundings as vLLM) and per-row FP8 quantization of the intermediate; down adds the router weight and the top-k sum |

The task allows weight preprocessing at load time to speed up decoding. Beyond the reference:

- **Code bytes**: byte `i` of a dword holds `|k[i]|` in bits 0–2, the sign of `k[i]` in bit 7, `|k[i+4]|` in bits 4–6, and the sign of `k[(i+3) % 4 + 4]` in bit 3, so the dword rotated right by 4 has the same form for `k[4..7]`. Eight codes take 7 VALU instructions to decode instead of 8.
- **Deltas in 4 bits** (a delta never exceeds 11), half the bytes of the E8M0 scales, and **row factors in BF16** (powers of two, exact). An expert takes 816,128 bytes instead of MXFP4's 835,584 (−2.3%).
- **Epilogue arithmetic without `exp` and division.** The compiler's `exp` (range reduction and overflow checks), IEEE division (`v_div_scale`, `v_div_fmas`, `v_div_fixup`), and BF16 conversion (with a NaN check) made up most of gate_up's epilogue. SiLU is computed as (g/4) / (d/4), with d/4 = 2^(−g·log₂e − 2) + 1/4 from `v_exp_f32` (exponent clamped at 127, so d/4 stays finite) and the quotient from `v_rcp_f32` plus one FMA residual correction; working on d/4 keeps the reciprocal normal while d < 2^128. The result equals torch's SiLU rounded to BF16 for all 65,280 finite BF16 inputs (`test_w4a8_moe.py` checks every one). BF16 rounding is three integer instructions, and the FP8 bytes are packed by two `v_cvt_pk_fp8_f32` per dword. The epilogue shrinks from about 4,900 to 2,600 instructions per wave and block (section 11.4).

The top-k sum runs in the down kernel: down writes BF16 slot rows (router weight applied), and the last workgroup to write a token's rows for its column group, found with a per-token arrival counter, sums them in fp32 in slot order, the numerics of vLLM's `moe_sum`. L2 atomics are slow on this GPU (about 8.4 G ops/s), so the sum does not use atomic adds.

### 11.2 Kernels by M

| M (slot rows) | Launches per call | gate_up | down |
|---|---|---|---|
| 1–8 (≤ 64) | 1 | split-K, 16 workgroups per slot row; each quantizes the token's x itself, the last one runs the epilogue | in the same launch, token-major: a workgroup per (token, 16 columns) loads its `w2` tile, then waits on a per-token flag; top-k sum in LDS |
| 16 (≤ 128) | 1 | split-K, 4 per slot row | 32 columns per workgroup |
| 32–512 (≤ 4,096) | 3: quant with the routing sort, gate_up, down | 16-row blocks, X loaded from global, two 64-K chunks in flight | 16-row blocks × 512 columns in one launch |
| 1024 (≤ 8,192) | 3 | 32-row blocks | 32-row blocks |
| 2048 (≤ 16,384) | 6 | 32-row blocks | the block's hq rows in LDS, one launch per 512 columns; two `[rows, 512]` slot buffers (2 × 16.8 MB), launches alternating between two streams |
| 4096–8192 | 10 | 64-row blocks, X double-buffered in LDS, padding row tiles skipped | 64-row blocks, one launch per 256 columns, so the `[rows, 256]` slot buffer stays in the Infinity Cache; at M=4096 two such buffers, with the launches alternating between two streams so that two run at once |

The routing sort runs in the quant launch: its first workgroups, one per 2,048 slots, build the layout of vLLM's `moe_align_block_size` (section 11.4). From M=2048 the weight code loads of gate_up and down carry the gfx12 load hint `TH_LOAD_RT_NT` (regular in L0 and L2, non-temporal in the Infinity Cache), which makes M=4096–8192 2–3% faster (section 11.4).

### 11.3 Results

One process run with 10 trials per M, otherwise the method of section 2: the same weights, hidden states, and routings, two weight sets, CUDA graph replay. Mem + compute is the sum of the two roofline terms, bytes / 599 GB/s + FLOPs / 250 TFLOPS. The speedups are over the latencies of section 7.1.

| M | Roofline (`µs`) | Mem + compute (`µs`) | FlyDSL W4A8 (`µs`) | Of roofline | / (mem + compute) | vs. W4A8 PR 74379 | vs. W4A4 | vs. fastest FP8 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11.2 | 11.3 | 15.58 | 72% | 1.38 | 2.82× | 1.37× | 2.00× |
| 2 | 22.1 | 22.3 | 25.54 | 87% | 1.14 | 2.04× | 1.19× | 1.97× |
| 4 | 42.8 | 43.2 | 44.07 | 97% | 1.02 | 1.69× | 1.17× | 2.00× |
| 8 | 80.5 | 81.3 | 84.96 | 95% | 1.05 | 1.31× | 1.07× | 1.93× |
| 16 | 143.9 | 145.5 | 150.02 | 96% | 1.03 | 1.16× | 1.03× | 2.00× |
| 32 | 228.3 | 231.5 | 228.02 | 100% | 0.98 | 1.19× | 1.08× | 2.05× |
| 64 | 311.1 | 317.5 | 308.78 | 101% | 0.97 | 1.18× | 1.14× | 2.05× |
| 128 | 353.0 | 365.9 | 353.18 | 100% | 0.97 | 1.20× | 1.26× | 2.02× |
| 256 | 360.5 | 386.3 | 373.62 | 96% | 0.97 | 1.27× | 1.24× | 2.02× |
| 512 | 364.1 | 415.7 | 402.16 | 91% | 0.97 | 1.27× | 1.23× | 1.99× |
| 1024 | 371.1 | 474.2 | 458.24 | 81% | 0.97 | 1.69× | 1.15× | 1.90× |
| 2048 | 385.1 | 591.3 | 564.20 | 68% | 0.95 | 2.59× | 1.28× | 1.89× |
| 4096 | 413.1 | 825.4 | 820.70 | 50% | 0.99 | 3.99× | 1.59× | 1.83× |
| 8192 | 824.6 | 1,293.8 | 1,502.09 | 55% | 1.16 | 4.38× | 1.93× | 1.69× |

- **M=4–64: 95–101% of the roofline.** The roofline's 599 GB/s is the measured copy bandwidth (read and write); M=32–64, which mostly read, reach it. M=1 reaches 72%: one 14.3 µs kernel for 6.5 MB of weights (11 µs at 599 GB/s), plus DRAM latency, the split-K arrival, the down workgroups' wait, and the graph's launch gap.
- **M=64–2048: 3–5% below mem + compute (0.95–0.97×).** At M=128, gate_up reads `w13` at 610 GB/s and down reads `w2` at 548 GB/s.
- **M=4096: 1% below mem + compute. M=8192: 1.82× the compute bound.** gate_up reaches 186–199 TFLOPS with 64-row blocks (2.6 VALU instructions per WMMA in its K loop, against about 10 in W4A4's, section 7.3), down only 90–100 TFLOPS.
- **Cold weights.** With 16 weight sets ([`logs/w4a8-flydsl-r9700/ws16/`](../logs/w4a8-flydsl-r9700/ws16/)), M=1–4 take 9–12% longer (17.02, 28.50, and 48.30 µs), M=8 2% longer, and M≥16 within 0.3% of the two-set times. Against the 16-set runs of section 7.5 it stays the fastest at every M: 1.04–1.93× over W4A4 and 1.70–2.05× over the fastest FP8.

### 11.4 Where the time goes

Traced as in section 7.3 with `bench_w4a8_flydsl_moe.py` (marker kernel `w4a8_small` up to M=16, `w4a8_quant` above), `µs`, TFLOPS in parentheses:

| Per call | M=1 | M=128 | M=2048 | M=4096 | M=8192 |
|---|---:|---:|---:|---:|---:|
| Quant with the routing sort | in the fused kernel | 2.2 | 20.4 | 43.0 | 89.2 |
| gate_up | 14.3 (fused kernel) | 221.5 | 272.5 (126) | 369.8 (186) | 690.6 (199) |
| down | in the fused kernel | 125.9 | 4 × 64 = 255 (67) | 8 launches, two at a time: 381 (90) | 8 × 85.8 = 687 (100) |
| Benchmark latency (no tracer) | 15.58 | 353.2 | 564.2 | 820.7 | 1,502.1 |

The M=2048–8192 columns are traced with the Infinity Cache hint of section 11.2. The M=8192 gate_up varies between traced runs without code changes (710, 745, 751, and 752 µs in four runs with the old epilogue before the hint, 758 µs in one after it).

- **The routing sort runs inside the quant launch.** vLLM's `moe_align_block_size` takes two kernels (M=128: 2.4 + 1.3 µs; M=8192: 22.9 + 12.2 µs). On a side stream next to the quant kernel it saved only 2–12 µs per call (M=32–8192), and a CUDA graph with a second stream runs on HIP's segmented graph executor (`AMD_LOG_LEVEL=3` prints its sync plan): in some processes every kernel of such a graph then starts about 15 µs after the previous one instead of 3 µs (traced). Whether a process hit this depended on the M values run before in it: M=32 took 297 µs instead of 240, M=4096 941 instead of 884, and M=8192 1,746 instead of 1,641 (`DEBUG_HIP_FORCE_GRAPH_QUEUES=1` removed it at M=8192). Instead, the first workgroups of the quant launch, one per 2,048 slots, build the same layout in any order within an expert: ranks by LDS atomics, one global atomic per expert and workgroup for the workgroup's base, a barrier among the sort workgroups (at most two per multiprocessor, so all resident; section 11.7), a scan of the padded counts, and the scatter. The launch takes as long as the quant kernel alone (M=128: 2.2 against 2.3 µs; M=8192: 88.8 against 88.7 µs) or 1.5 µs longer (M=2048), the graphs have one stream (except the M=4096 down launches), and a call is 6–30 µs faster than with vLLM's sort in order before the quant kernel (M=32–8192). Ascending, descending, and single-M runs agree within 0.5%.
- **down at large M is bound by data movement, not by its GEMM.** Each 256-column launch at M=8192 writes 33.5 MB of BF16 slot rows, reads them back for the sum, and gathers 16.8 MB of hq rows. In debug builds of one launch (89.8 µs, before the cache hint): without the fence, arrival atomic, and top-k sum 68.5 µs; without the GEMM math (loads kept) 88.7 µs; with only the `w2` loads and slot stores 43.4 µs. The slot rows of all 8 launches, 268 MB written and read back, are what keeps M=4096–8192 from the target. An expert-major GEMM cannot reduce them on-chip; atomic accumulation is slow on this GPU and lower-precision slots change the numerics (FP8 slots as an option: section 11.8).
- **The cold `w2` stream costs more than its bytes.** Each down launch reads its 8.4 MB of `w2` from DRAM (the weights are cold, 67 MB per call). A debug build whose down reads the `w2` of experts e mod 4 only (wrong results, `w2` stays in L2) makes the call 88 µs faster at M=4096 (781 against 869 µs) and 80 µs at M=8192 (1,523 against 1,603). The load hint `TH_LOAD_RT_NT` on the weight code loads (`MALL_NT` in the module: regular in L0 and L2, so the row blocks of an expert still share a slice through L2, non-temporal in the Infinity Cache) recovers part of it: paired runs, two weight sets, M=4096 874 → 856 µs, M=8192 1,613 → 1,568 µs (`w2` alone: 858 and 1,584); with 16 weight sets 877 → 860 and 1,619 → 1,580; M=2048 −1%. Below M=2048 it does not help with 16 weight sets (M=32 233.4 → 232.8 µs, M=512 and M=1024 +1.3%), so it is used from M=2048 on. The same hint on the `x` loads or the `out` stores changes nothing; `TH_LOAD_NT` (non-temporal in L2 too) is slower (M=8192 1,629 µs), and so are `TH_LOAD_NT_RT` and `TH_LOAD_NT_HT` (table below).
- **The rest of the `w2` cost resists everything tried.** With the hint, the e mod 4 build is still 67, 72, and 53 µs faster at M=2048, 4096, and 8192 (the same for `w13` in gate_up: 28, 20, and 8 µs). Fetching the slices earlier does not help: vector loads of later blocks' or of the next launch's slices are slower (the release fence then waits for them), and scalar prefetches (`s_prefetch_data`, which nothing waits for) 16–256 blocks ahead change nothing (table below). In the memory-only skeleton below, loading each slice once per expert instead of once per block costs the same whatever the hint, even with `TH_LOAD_BYPASS` at system scope (735–736 µs, against 528 with `w2` in L2), so the cost comes with fetching `w2` from DRAM, not with polluting the caches. It is not a clock effect either: the layer runs at the 316 W power cap with or without the stream (sclk 2.52–2.54 GHz with it, 2.48–2.49 GHz without). The driver has a no-allocate page flag for the Infinity Cache (`AMDGPU_VM_PAGE_NOALLOC`) only in the DRM GEM VA interface; KFD's allocation flags have none, so HIP allocations cannot use it.
- **A persistent down does not pay off (memory-only skeleton).** One launch over all column groups with dynamic tickets, `G(0) | G(1) + S(0) | … | S(NG−1)` as in aiter's MegaMoEGfx942: G(g, b) writes block b's slot rows of column group g into one of two ring buffers and counts `done[g]`; S(g, j) waits for `done[g]`, sums 64 tokens in slot order, and counts `sumdone[g]`, which G(g + 2) waits for before reusing the buffer. Without the GEMM math (W2 and hq loads kept, slot stores, sums), with ring buffers that fit the Infinity Cache (BN = 256 columns at M=4096, 128 at M=8192), it takes 398 µs at M=4096 and 758 µs at M=8192, as long as the real down launches with their GEMMs (405 and 740 µs before the cache hint); 64–512 workgroups, cached waits, prefetched tickets, and batched sum loads all stay within 3%. With `w2` kept in L2 (experts e mod 4) the skeleton takes 207 and 528 µs: the tails and fences that the persistent kernel removes are not what limits the down; fetching `w2` from DRAM is (previous bullet). At M=8192 the 128-column groups also read hq 16 times instead of 8. A first version hung: with `if tid == 0:` around the ticket atomic, LLVM merged the ticket takes before the loop and in its latch into an irreducible loop whose fix-up ran lane 0's atomic after an inner loop holding the barriers, so lanes 1–31 looped on a stale ticket; only wave-uniform branches (`readfirstlane`) may surround barriers in such a loop.
- **M=4096 runs two down launches at a time.** A token's top-k sum runs when the last of its 8 slot rows is written; with the 8 rows in random blocks, more than half of a launch's sums come in its last tenth, when fewer and fewer workgroups are left. At M=4096 two `[rows, 256]` slot buffers (2 × 16.8 MB) fit in the Infinity Cache, so even launches write buffer 0 on the main stream, odd launches buffer 1 on a second stream, and two launches share the GPU. The 8 launches span 405 µs (first start to last end; before the cache hint) against 416 µs back to back, and the call takes about 20 µs less. At M=8192 the two buffers (67 MB) do not fit, and the call takes 1,930 µs instead of 1,634 µs.
- **gate_up runs at the power cap; its epilogue cost a seventh of it.** gate_up holds the 316 W cap (sclk about 2.45 GHz at M=8192). Debug builds of the standalone kernel with the old epilogue (M=8192, two weight sets, wrong results): without the decode (the raw code dwords as WMMA operands) 666 instead of 790 µs, without the epilogue 678, without both 559 (246 TFLOPS, as fast as the best FP8 GEMM on this card, 249–258 TFLOPS). The old epilogue took about 4,900 instructions per wave and block for its 64 values per lane, most of them in `exp`, IEEE division, and the BF16 conversion's NaN check. With the epilogue of section 11.1 (about 2,600 instructions) the standalone kernel takes 723 instead of 789 µs at M=8192 (174 → 190 TFLOPS) and 371 instead of 397 µs at M=4096. In full benchmark runs (before the per-block `sched_barrier` of the next bullet) the call got 3.8% faster at M=4096–8192 and 2% at M=2048 with both weight-set counts (3.3% and 1.5% in paired runs), and 0.2–1% faster at M≤1024. The outputs are bit-identical to the old ones.
- **The decode is a fifth of gate_up, and its 7 instructions per 8 codes are the floor of this layout.** Debug builds of the standalone gate_up (M=8192, 736 µs, wrong results): decoding a dword with 5 instead of 7 instructions (no sign merge) 683 µs, with 3 (one mask, two table lookups) 650 µs; decoding half (a quarter) of the row tiles and reusing their values for the others 660 (597) µs, so the whole decode costs about 150–180 µs; a constant table instead of the per-group one 710 µs; half the X LDS reads 719 µs. `v_perm` looks up 8 bytes with a clean 3-bit selector (any higher selector bit gives 0x00, 0xFF, or a sign byte), and a table with signs would need 16 entries, so each half of a dword needs a mask, the odd half a shift (the rotation also aligns its signs), and each output dword its signs merged: 7 instructions, at 18–20 µs each here. What is left is amortizing the decode over more token tiles, which needs more accumulators per wave. 128-row blocks with two row tiles per wave (16 waves, `waves_per_eu` 8 for 192 VGPRs) halve the decode per WMMA and double the X reads; with the K blocks decoded in pairs and X read 16 bytes per token tile they are 2.4% faster than 64-row blocks (720 against 737 µs), and in that build halving the decode again still saves 62 µs: each decode instruction costs about twice as much there, as the scheduler packs WMMAs that depend on a just-decoded operand or on each other only 2 apart. Not adopted, since down's 64-row blocks would then need a second sort or a down that reads 128-row blocks. Adopted instead: a `sched_barrier` after each K block of the tile loops, so that a block's WMMAs all come before the next block's (the scheduler had put WMMAs on the same accumulator 4 apart): standalone −1.5%, per call −1.0% at M=8192, −0.8% at M=4096, −1.7% at M=32, −0.9% at M=64, −0.5% at M=1024, and within 0.4% elsewhere (section 11.3 against the runs before, both weight-set counts). The table and loop variants below did not help; at the power cap the clock follows the work (with the new epilogue gate_up runs at 2.43 instead of 2.48 GHz).

Tried and rejected (`µs` per call; the baseline at the time was 880–899 at M=4096 and 1,631–1,634 at M=8192):

| Tried | M=4096 | M=8192 | Note |
|---|---:|---:|---|
| Load a token's 8 slot rows for the sum in batches of 2 or 4 | no change | no change | |
| Sum a launch's tokens at the start (end) of the next launch, without arrival counters | 955 (939) | 2,050 (2,058) | |
| Row blocks in order of their index within the expert, so that tokens complete throughout a launch | 1,139 | 2,095 | in 2 or 3 coarser parts, a launch at M=8192 takes 108 or 126 µs instead of 90 |
| `waves_per_eu` 14 for down | 960 | 1,751 | 96 VGPRs, 28 spills |
| `waves_per_eu` 7 or 8 for gate_up | 930 or 1,192 | 1,708 or 2,138 | spills |
| Two token chunks, the gate_up of one next to the down of the other on a second stream | 1,551 | 2,004 | each chunk reads all the weights again; the kernels share the CUs and the Infinity Cache |
| hq rows in the order of the sorted row blocks, so down loads a block's rows contiguously | +10 | +13 | gate_up 5 µs faster, but each down launch at M=8192 2.7 µs slower: padding rows become real loads instead of repeats of row 0 |
| gate_up with 128-row blocks, 16 waves of one gate and one up row tile (1.5 VALU instructions per WMMA instead of 2.6) | gate_up 452 instead of 394 | gate_up 810 instead of 707 | 216 VGPRs leave one workgroup per WGP; with `waves_per_eu` 8 (192 VGPRs, no spills) 406 and 709, as fast as 64-row blocks, so fewer decode instructions per WMMA do not make gate_up faster; down's 64-row blocks also need a second sort (16 and 35 µs) |
| Persistent down over all column groups (memory-only skeleton, see above) | down 398 (no GEMM) | down 758 (no GEMM) | the real down launches with GEMMs: 405 and 740; not continued |
| Each down workgroup also loads one dword per 128-byte line of the `w2` slice of block b + 32 … 256 (if that block is its expert's first) | 880–962 | 1,612–1,673 | baseline 869 and 1,602; the farther ahead, the slower |
| The first block of each expert also loads one dword per line of the expert's next-launch `w2` slice (hints `TH_LOAD_RT`, `NT_RT`, `NT_HT`) | +55 to +56 | +94 to +105 | M=2048 +50 to +54 |
| Scalar prefetch (`s_prefetch_data`) of block b + 16 … 256's `w2` slice | no change | no change | M=2048 +8 to +10 |
| `w2` loads with `TH_LOAD_NT_RT` or `TH_LOAD_NT_HT` instead of `TH_LOAD_RT_NT`; `w13` with `TH_LOAD_NT_RT` | +27 to +36; +7 | +51 to +55; +26 | M=2048 +7 to +14 |
| Re-checked with the hint: one slot buffer at M=4096; 128-column down launches with one or two buffers; 64-row blocks with 256- or 512-column down launches at M=2048 | 878; 929–930 | 1,673–1,741 | M=2048 597–630 instead of 576 |
| down prologue: all row ids loaded together, hq gather issued before the `w2` loads | −1 | −5 | within run-to-run noise |
| Decode table in 5 instead of 7 instructions (magnitudes stored as table index (m − 1) mod 8, so the zero entry needs no byte mask), new epilogue | gate_up 372 instead of 371 | gate_up 726 instead of 723 | standalone gate_up; the K loop's VALU −9% |
| Four 64-K chunks per K-loop iteration, each chunk's loads into the registers freed two chunks earlier (no copies of the prefetched weights), new epilogue | gate_up 376 instead of 373 | gate_up 747 instead of 728 | standalone gate_up; 256 VGPRs, 9 spilled |
| gate_up with 128-row blocks re-checked with the new epilogue: as before; X read 16 bytes per token tile; K blocks decoded in pairs and X read per pair of token tiles | | gate_up 738; 719; 720 instead of 737 | standalone, `waves_per_eu` 8; the scheduler keeps WMMAs on one accumulator only 2 apart |
| `sched_group_barrier` interleaves in the tile loop: [1 WMMA, 2 VALU] × 64; [14 VALU, 8 WMMA] × 8; LDS reads first, then [2 WMMA, 4 VALU] × 32 | | gate_up 794; 782; 798 instead of 737 | standalone |
| Both chunks' decode tables built at the start of the loop iteration | | gate_up 756 instead of 737 (730 instead of 726 with the per-block `sched_barrier`) | standalone |
| W loads of chunk k+2 issued after chunk k, into its registers (one chunk of lookahead, to free registers for more token tiles) | | gate_up 736 instead of 736 | standalone; 234 instead of 239 VGPRs, the copies stay |

### 11.5 Checks

- The output equals the torch emulation of the kernels' numerics (`emulate()` in the module: the same quantizations, BF16 roundings, and slot-order sum, with fp32 GEMMs in torch) at every M, except one token row at M=4096 in the run of section 11.3 (relative 1.0×10⁻⁵; M=1024 in other processes). There the emulation's GPU fp32 GEMMs round a BF16 value differently from its CPU version; the kernel output equals the CPU version at every M.
- The relative L2 error against the FP32 reference is 0.040–0.046, as for W4A8 PR 74379 (0.040–0.046) and FP8 (0.041–0.045).
- [`test_w4a8_moe.py`](../scripts/w4a8-flydsl/test_w4a8_moe.py) also checks every kernel path at M values that do not fill blocks (3, 5, 300, 3000), the intermediate `xq`/`xs` and `hq`/`hs`, the routing sort against vLLM's `moe_align_block_size` (the same block experts and slots per expert, padding after a block's rows), and the kernels' SiLU against torch's for every finite BF16 input. It exits with status 1 if any check fails. Tolerances cover the gate_up's fp32 sum order:
  - up to one `hq` mismatch per million values (one FP8 step), plus the values of rows whose maximum lands a BF16 step apart (their `hs` moves by 2^-8; at most one row in 10,000);
  - error against the emulation up to 1e-3 (0 without such mismatches; at most 9.9e-5 measured, at H=4096 and M=3000);
  - error against the FP32 reference up to 0.1.

### 11.6 Reproduce

From the repository root, with any container of section 3.1 (default `w4a8-pr72625`):

```bash
OUT=$PWD/logs/w4a8-flydsl-r9700 scripts/w4a8-flydsl/run_w4a8_flydsl_moe.sh   # all M; or add --M 1 --M 8192
docker exec w4a8-pr72625 mkdir -p /tmp/w4a8
docker cp scripts/w4a8-flydsl/. w4a8-pr72625:/tmp/w4a8/
docker exec -w /tmp/w4a8 w4a8-pr72625 python3 test_w4a8_moe.py --M 1 --M 16 --M 300 --M 4096
```

The runner prints the table of section 11.3 against `logs/pr74379-pr72625-mxfp4-moe-r9700/summary.jsonl`. `tune.py` times alternative kernel configurations, and `isa_stats.py` dumps the ISA with the instruction mix of the hot loops.

### 11.7 Limitations

- One process run per M; the PR arms are medians of two.
- Shapes: intermediate size 256 per GPU (8 waves × 32 rows), hidden size a multiple of 512, top-k up to 8, SiLU, BF16 input. As in the reference, E8M0 scales more than 11 steps below their row's maximum are flushed to zero.
  - The kernels for up to 128 slot rows need a hidden size that is a multiple of 2048; other hidden sizes take the sorted path there.
  - The fused one also needs top-k 8 (one wave per slot); other top-k take its two-launch version.
  - `test_w4a8_moe.py` passes at hidden sizes 1024, 1536, 2560, 4096, 8192 and 8704, and at top-k 1, 2, 4 and 6 (`--H`, `--topk`; 64 experts, M=1–8192; `logs/w4a8-flydsl-r9700/robustness/test_shapes.txt`).
- Workgroups that wait for other workgroups:
  - **M≤16 kernel.** Its down workgroups spin until the gate_up workgroups of the same launch finish, which assumes in-order dispatch, as persistent kernels do. `W4A8MoE(..., ticket=True)` (`--ticket` in `test_w4a8_moe.py`) removes that assumption: each workgroup takes its role from an atomic ticket instead of its block index.
    - Cost with 16 weight sets: 0.2–1.4 µs (M=1: 20.4 → 21.8 µs; M=16: 150.0 → 151.0), so it is off by default.
    - Separate gate_up and down launches would cost 2.3–10.5 µs.
  - **Routing sort.** Its workgroups wait for each other, so all of them must be resident. `W4A8MoE` allows at most two per multiprocessor (64 here, up to M=16384); beyond that it uses vLLM's sort, which costs about 1.5% (M=8200 and M=16384).
  - **Other work on the GPU.** Both waits assume that the workgroups they wait for get onto the CUs. Kernels on other streams that hold CUs and wait themselves can delay that or stall it: persistent kernels, or several of these calls at once with large routing sorts. Keep this in mind when integrating `w4a8_moe_rdna4.py` into vLLM with concurrent streams.
- **Concurrent calls.** Calls on one stream run in order and leave the self-resetting counters at zero. Each stream has its own set, so calls on different streams can run at the same time; `test_w4a8_moe.py` runs 12 overlapping calls on two streams and checks their outputs (`logs/w4a8-flydsl-r9700/robustness/`). A CUDA graph keeps the set of the stream it was captured on, so graphs captured on one stream must not be replayed concurrently.
- The down launches at M=1025–4096 use a second stream (with FP8 slot rows, M=513–8192). On this ROCm build, CUDA graphs with a second stream can run with about 15 µs between kernels depending on the process's queue assignment (section 11.4); it did not happen in these runs.
  - This matches [ROCm/TheRock#9297](https://github.com/ROCm/TheRock/issues/9297): on gfx1201, a pending wait (`BARRIER_AND`) on another queue adds about 5–17 µs to each small kernel, and reports there tie it to queues that share one of the two compute pipes. It is also a likely cause of the bimodal vLLM decode speed in [ROCm/TheRock#9228](https://github.com/ROCm/TheRock/issues/9228). AMD reports a MEC firmware fix in progress.
  - The workaround there is `GPU_MAX_HW_QUEUES=2` or lower. For this kernel `=2` costs nothing (M=2048: 553 µs, M=4096: 817–821 µs; unset: 553–555 and 815–820), while `=1` puts both streams on one queue and the two down launches no longer overlap (572 and 857 µs; `logs/w4a8-flydsl-r9700/robustness/gpu_max_hw_queues.txt`).
- Not wired into vLLM's modular MoE kernel.

### 11.8 Option: FP8 slot rows

`W4A8MoE(..., slot_fp8=True)` (`--slot-fp8` in `test_w4a8_moe.py` and `bench_w4a8_flydsl_moe.py`) makes the down kernels store their slot rows in FP8 E4M3 with one scale per slot row and 64 columns instead of BF16. It is off by default, since the top-k sum then no longer has the numerics of vLLM's `moe_sum`. Up to 128 slot rows (M≤16) the top-k sum stays in LDS and nothing changes.

- **Format.** The slot values are rounded to BF16 as before (router weight applied). For each 64 columns, the scale p is the smallest power of two with amax / p ≤ 448 (at least 2⁻¹²⁶), taken from the bits of the BF16 amax; the bytes are y / p rounded to nearest even by `v_cvt_pk_fp8_f32`, the scales fp32. The sum converts each FP8 byte with `v_cvt_f32_fp8` (byte select), multiplies it by its p (exact), and adds the 8 slots in fp32 in slot order as before. In the 256-column launches a 64-column segment spans two waves, which exchange their row maxima through LDS. `emulate(..., slot_fp8=True)` applies the same rounding, and the kernel output equals it at every M tested (1–8192, all paths). In the benchmark's check at M=4096, 33 values of one row differ from the emulation run on the GPU (relative 4.3×10⁻⁵) and none from the emulation run on the CPU: the GPU fp32 GEMM case of section 11.5, where one changed BF16 value can now move a value by an FP8 step.
- **Error.** The relative L2 error against the FP32 reference grows from 0.040–0.046 to 0.052–0.053 for M≥32 (M≤16 unchanged). The FP8 rounding (3 mantissa bits) adds about 0.027 in quadrature.
- **Bytes.** 64 + 4 bytes per row and segment instead of 128: at M=8192 the slot rows written and read back shrink from 268 MB to 143 MB.
- **Kernel choice.** With half-size slot buffers, two buffers with the launches alternating between two streams (section 11.4) also fit at M=8192 (2 × 17.8 MB with 256-column launches), and from M=1024 the LDS down with 512-column launches and two buffers is faster (M=1024: 442 against 460 µs with the single-launch down, before the byte-select conversion below; with BF16 slots it is slower there, 463 against 458). Up to M=512 the single-launch down stays: two buffers would be 0.6–2.1% faster, too little to put a second stream into the CUDA graphs of decode-size batches (section 11.4).

Paired runs, three rounds alternating between BF16 and FP8 slots, 16 weight sets, medians in `µs` ([`logs/w4a8-flydsl-r9700/slot-fp8/`](../logs/w4a8-flydsl-r9700/slot-fp8/), which also holds a run of all M with the method of section 11.3):

| M | BF16 slots | FP8 slots | Change | down with FP8 slots |
|---:|---:|---:|---:|---|
| 32 | 227.9 | 228.2 | +0.1% | single launch |
| 128 | 353.3 | 351.6 | −0.5% | single launch |
| 512 | 402.5 | 401.6 | −0.2% | single launch |
| 1024 | 457.0 | 439.2 | −3.9% | LDS, 512-column launches, two buffers |
| 2048 | 562.9 | 514.2 | −8.6% | LDS, 512-column launches, two buffers |
| 3072 | 690.1 | 643.4 | −6.8% | LDS, 256-column launches, two buffers |
| 4096 | 820.3 | 772.1 | −5.9% | LDS, 256-column launches, two buffers |
| 8192 | 1,501.9 | 1,395.9 | −7.1% | LDS, 256-column launches, two buffers (BF16: one) |

- Up to M=512 the down is bound by the `w2` stream; the slot rows (at most 17 MB in BF16) stay in the Infinity Cache either way.
- **The gain is far below the bytes.** At M=8192, 268 → 143 MB of slot traffic at Infinity Cache bandwidth (about 2.1 TB/s write, 1.4 TB/s read) would be about 150 µs per call. With one slot buffer, as BF16 uses there, FP8 saves 68 µs (1,501.9 → 1,434.1 µs), and the second buffer that now fits another 35 (1,399.2). Traced per 256-column down launch (one buffer):

  | down launch at M=8192 (`µs`) | BF16 slots | FP8, generic FP8 → f32 conversion | FP8, byte-select conversion |
  |---|---:|---:|---:|
  | as is | 84.4 | 80.0 | 75.0 |
  | slot rows folded onto 1,024 rows (same instructions, footprint in L2) | 72.6 | 81.2 | 75.0 |

  Only 11.8 µs of a BF16 launch depend on the slot rows' 67 MB passing through the Infinity Cache, not the 40 µs their bandwidth would take: the stores and the sums' loads mostly overlap the GEMMs and the `w2` stream of other workgroups. FP8 removes that part (folding its rows changes nothing), but its instructions cost time: the down's SIMDs are about half busy with WMMAs and decode (9.65 GFLOP per launch, 27–39 µs at 358–250 TFLOPS). The first version converted FP8 to f32 as the compiler lowers `.to(Float32)`: each byte extracted, shifted, and converted by a two-value `v_cvt_pk_f32_fp8` with one result unused, 3,192 instructions in the sum part instead of 1,324 for BF16, 6.2 µs per launch. One `v_cvt_f32_fp8` with a byte select per value removes it (`v_cvt_pk_f32_fp8` called directly is emitted in a VOP1 form that does not assemble for gfx1201); the remaining 2.4 µs are the epilogue's amax, scale, and packing and the scale loads. Per workgroup (wave 0's clock, first version), the store phase (epilogue, stores, fence, barrier) went from 2.8 to 2.0 µs and the GEMM phase from 3.9 to 4.4 µs, as more workgroups then share the SIMDs and the `w2` stream.
- At M=2048 two buffers also help BF16 slots: 563.5 → 552.9 µs (2 × 16.8 MB). Adopted for BF16 too from M=1025 (rows > 8192): paired, 16 weight sets, M=1536 516.7 → 508.0 µs, M=2048 563.1 → 552.8 µs; outputs unchanged.
- Other configurations with FP8 slots (three rounds each, generic conversion): M=8192 with one buffer 1,472 µs (two: 1,425), with 512-column launches 1,503 (one buffer) and 1,525 (two); M=3072 and 4096 with one buffer 721 and 849 (two: 651 and 785), with 512-column launches 669 and 816 (two buffers), 708 and 845 (one); M=2048 with 256-column launches 527 (32-row blocks) and 534 (the large-M configuration), against 519; M=1024 with the single-launch down 460, with the LDS down and 512-column launches 469 (one buffer) and 442 (two).
- In the run of all M (two weight sets): M=2048 513.6 µs (0.87× mem + compute), M=4096 771.5 µs (0.93×), M=8192 1,397.7 µs (1.08×, 1.69× the compute bound).
