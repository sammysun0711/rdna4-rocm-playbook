# RDNA4 Model weights format Guide

## Qwen4-35B-A3B

| 模型模块（参数量） | Qwen 官方原版 BF16 | Qwen 官方 FP8 | AMD 官方 Quark-MXFP4 | kutup-project 改进版 |
| :--- | :--- | :--- | :--- | :--- |
| **Hugging Face Model ID** | `Qwen/Qwen4-35B-A3B` | `Qwen/Qwen4-35B-A3B-FP8` | `amd/Qwen4-35B-A3B-Quark-MXFP4` | `kutup-project/Qwen4-35B-A3B-Quark-MXFP4` |
| **MoE 路由专家** (~32B) | BF16 (~64 GB) | FP8 (~32 GB) | **MXFP4 (~17 GB)** | **MXFP4 (~17 GB)** |
| **N-gram 嵌入表 / PLE** (20.5B) | BF16 (41.0 GB) | **FP8 (20.5 GB)** | BF16 未量化 (41.0 GB) | **FP8 (20.5 GB)** |
| **Attention / 共享专家 / MTP 等** (~4B) | BF16 (~8.7 GB) | BF16 (~7.7 GB) | BF16 (~3.8 GB，部分剔除/保留) | FP8 + BF16 (~6.9 GB) |
| **GSM8K 成绩**| 97.07% | 未单独公布(估计无损)| 96.82% <br> 4-shot 全量实测（约 1319 题中仅多错 3 题）| 未单独公布 | 
| **总文件大小** | **113.7 GB** | **60.2 GB** | **61.8 GB** | **44.4 GB** |

> 为何N-gram表未作FP8量化：AMD 工程师站在数据中心视角，认为动这个 41 GB 的表既不省显存、也不提速度，还可能惹出框架兼容性的麻烦，干脆保留原版。而社区（如 kutup-project）面向的是消费级/工作站环境，磁盘空间和内存带宽更紧张，才专门补上了这一刀。

## DeepSeek-V4.1-Flash

| 维度 / 模块 | DeepSeek 官方原版 (1214 最新) | NVIDIA 官方 NVFP4 (初版) | AMD 官方 Quark-MXFP4 (初版) | 社区 EXL3 3.07bpw (1214) | Unsloth Dynamic GGUF (1214) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Hugging Face Model ID** | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | `nvidia/DeepSeek-V4.1-Flash-NVFP4` | `amd/DeepSeek-V4.1-Flash-Quark-MXFP4` | `cglab-org/DeepSeek-V4.1-Flash-1214-EXL3-3.07bpw` | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` |
| **存储格式** | `.safetensors` (48 分片) | `.safetensors` | `.safetensors` | `.safetensors` (41 分片 + 官方 Engram) | `.gguf` (多分片) |
| **MoE 路由专家精度** | **原生 MXFP4** | **NVFP4** (Blackwell 优化) | **MXFP4** (CDNA 4 优化) | **3.07 bpw 整数 EXL3** | 动态混合 (`IQ1_S` ~ `Q4_K_XL`) |
| **Engram 记忆表 (196.6B)** | **MXFP8 / INT8** (~197 GB) | **MXFP4** (~100 GB) | **8-bit / 原始格式** | 复用官方 8-bit 分片 (~197 GB) | 随档位量化 (~110 GB 起) |
| **总下载体积** | **510.3 GB** | **~410+ GB** | **~510 GB** | **~405 GB** (主干 207.7 GiB + 表) | **185.9 GB ~ 550+ GB** |
| **适用硬件与框架** | H100/B200/MI300X (SGLang / vLLM) | NVIDIA Blackwell (B200 / GB200) | AMD Instinct MI300X / MI355X | 双卡 DGX Spark (256GB) / ExLlamaV3 | 单机大内存 / Mac Studio / `llama.cpp` |

> 原生已经是MXFP4了为何quark版本的amd/DeepSeek-V4.1-Flash-Quark-MXFP4还要再转换一版：`显式定义激活量化策略`:AMD 的 Quark 配置模板（LLMTemplate(model_type="deepseek_v41")）在导出时显式绑定了激活值的动态分组量化参数（group_size=32, scale_dtype=E8M0），确保运行时激活张量按正确的字节序和缩放粒度送入算子；`避免加载期在线重排（Repack）耗时`:如果直接加载非 Quark 布局的 500GB 权重，推理框架在启动时需要在 GPU 上耗费大量时间做在线反量化再重新打包。AMD 官方提前用 Quark 跑一遍 direct_quantize_checkpoint，相当于把权重离线重打包为 AMD AITER 内核可直接零拷贝读取的布局; `共享专家（shared_experts）纳入 MXFP4`：原版 DeepSeek 将共享专家保留为高精度，而 AMD 模板顺带把共享专家也转成了 MXFP4，使整个 MoE FFN 块都能走统一的 W4A4 融合算子；`路由专家无损映射`：因为源权重本身就是 group_size=32 的 OCP MXFP4，Quark 的 direct_quantize_checkpoint 检测到相同的 MXFP4 格式时，本质上是在做格式对齐与重封装，因此其 DeepSWE 基准恢复率达到了 100.8%

## GLM-5.3

| 维度 / 模块 | 智谱官方原版 (FP8) | AMD 官方 Quark 版 | NVIDIA 官方 NVFP4 版 | 社区 EXL3 / GGUF |
| :--- | :--- | :--- | :--- | :--- |
| **Hugging Face Model ID** | `zai-org/GLM-5.3` | `amd/GLM-5.3-Quark-MXFP4-AttnFP8` | `nvidia/GLM-5.3-NVFP4` | `unsloth/GLM-5.3-GGUF` |
| **适用AMD平台** | Instinct MI300X / MI325X（CDNA 3，原生 FP8 强于 MXFP4） | Instinct MI350X / MI355X（CDNA 4，具备原生 MXFP4 指令 | ... | ... |
| **存储格式** | `.safetensors` (原生 FP8) | `.safetensors` (Quark 混合精度) | `.safetensors` (ModelOpt) | `.gguf` (多分片) |
| **MoE 路由专家** (~730B) | **FP8 (E4M3, 128×128 块)** | **MXFP4 (W4A4, group 32)** | **NVFP4** | 动态混合 (`IQ2` ~ `Q4_K_XL`) |
| **Attention / MTP 等密集层** | FP8 + BF16 | **FP8 (AttnFP8)** + BF16 | FP8 + BF16 | 保留高精度 (`Q6_K`/`Q8_0`) |
| **总文件大小** | **~755 GB** | **~410 GB** | **~405 GB** | **~260 GB ~ 420 GB** |
| **AMD 硬件最低部署门槛** | 8× MI300X (192GB) / 4× MI355X | **4× MI350X (128GB)** 起步 | 需转制，不建议直接跑 | 512GB 统一内存工作站 |

>  Quark 版除了将 MoE 专家量化为 W4A4 MXFP4 外，AMD 官方命名中的 AttnFP8 表示它将稀疏注意力投影层也进一步量化为 FP8，相比只量化专家的版本进一步压缩了显存与带宽开销; MI300X 适合用原版：拥有原生 FP8 矩阵核心，但不具备 CDNA 4 的原生 MXFP4 指令；直接运行官方原生 FP8 权重无需反量化转换，配合 8× MI300X（单机 1.5 TB 显存，按 TP=8 切分，每卡仅占约 95 GB 权重）即可开启 SGLang 的单算子融合加速与 MTP 投机解码，性能与无损精度兼具

> 模型太大而且没有N-gram部分可以offload到系统内存，因此不适合RDNA4，建议改用zai-org/GLM-5.3-Flash

## general guide line
- **BF16/FP16 models: use INT4 + FP8 (W4A8)**  
  Prefer Quark's `int4_fp8` format on RDNA4. It combines 4-bit weights, 8-bit floating-point activations, and native RDNA4 FP8 WMMA throughput. This is typically the best balance of accuracy and speed.

- **Quark INT4 + FP8 activation granularity**  
  The built-in `int4_fp8` template uses dynamic per-tensor FP8 activations. Using dynamic per-token FP8 activation quantization can improve accuracy, but should be benchmarked against the target model.

- **Native MXFP4 weights: preserve the weights**  
  For models published as native MXFP4 checkpoints, keep the MXFP4 weights and E8M0 block scales unchanged. On platforms without native MXFP4 matrix instructions, run the weights as **MXFP4 + FP8 activation (W4A8)** or **MXFP4 + BF16 activation (W4A16)** rather than requantizing the weights.

- **Quark W4A4 is usually not the RDNA4 default**  
  Quark-produced W4A4 has little to gain on RDNA4: RDNA4 does not provide native MXFP4 × MXFP4 matrix instructions, and W4A4 commonly loses more accuracy than INT4/FP8 on small and medium-sized models.

Running with native MXFP4 activations and weights is mainly useful on platforms that provide hardware MXFP4 matrix support, such as MI350/MI355 and Blackwell-class GPUs.

Using FP8 or BF16 activations with native MXFP4 weights does not automatically reduce accuracy. It can improve it because it removes the additional activation-quantization error. W4A4 is therefore mainly required when the target hardware must execute native MXFP4 × MXFP4 kernels, not merely to preserve model quality.

Quark W4A4 checkpoints may also apply SmoothQuant or Hadamard transformations to move activation outliers into the weights. These calibration changes are checkpoint-specific and do not guarantee that lowering the activation precision below FP8/BF16 will improve or preserve accuracy.

## Do Not Convert Native MXFP4 Weights to INT4

Do not apply `int4_fp8` directly to a checkpoint whose weights are already native MXFP4:

- MXFP4 uses the nonuniform E2M1 values: `0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6`.
- The typical INT4 grid is uniform, spanning approximately `-8` to `+7`.
- Repacking these weight values onto a different grid can introduce a second, irreversible quantization error.

If native MXFP4 weights must be deployed on RDNA4 or another non-native platform:

1. Keep the MXFP4 weights and E8M0 scales unchanged.
2. Dynamically quantize activations to FP8 E4M3 for W4A8, or keep BF16 activations for W4A16.
3. Decode the MXFP4 E2M1 values into FP8 or BF16 only as needed by the matrix kernel.
4. Do not require additional AWQ/GPTQ-style weight conversion merely to downgrade activations.

## Quick Decision Table

| Input checkpoint | Target hardware | Recommended format |
|---|---|---|
| BF16/FP16 | RDNA4 | Quark `int4_fp8` (W4A8), or `int4_wo_128` (W4A16) |
| Native MXFP4 | MI350/MI355/Blackwell | Native MXFP4 W4A4 |
| Native MXFP4 | RDNA4, MI300X, or Hopper | Preserve MXFP4 weights; use FP8 activations (W4A8) or BF16 activations (W4A16) |


GLM-5.3-Flash（328 GB 原版 FP8）
 - 核心优势：采用纯粹的 MIT 协议，商用无限制。320B 参数中每次仅激活 18B，在代码工程（SWE 类任务）和复杂推理上接近旗舰水平，同时 1M 上下文的 KV Cache 极省显存（约 5.8 GB）。
 - AMD 适配：原版即为 FP8，在 2× MI300X (384GB) 或 4× MI350X (512GB) 上无需重量化即可直接通过 SGLang / vLLM 高速运行；若用 AMD Quark 转为 4-bit，体积可进一步压至 200 GB 以内。

MiniMax-M3.1-Flash（428B / A23B）
 - 原生支持文本、图像与长达 30 分钟的视频理解，专门针对 Computer Use（电脑自主操作） 和长程工具调用做过强化学习优化。
 - 需直接拉取官方/社区的 MXFP8（约 430 GB） 或 4-bit 量化版（约 220 GB） 以控制在 500 GB 以内

Qwen3.8-Flash-Next（185 GB 原版 FP8）
 - 核心优势：与你之前调研的 Qwen4-35B-A3B 一脉相承（包含 125B 主干 + 51B 外置嵌入表），官方直接提供 FP8 版本（约 185 GB）。
 - AMD 适配：推理时可将外置嵌入表卸载到主机内存，主干模型在单张 MI300X (192GB) 或双卡 Radeon AI PRO R9700 (64GB) 配合 4-bit 量化下就能轻松跑满速度。


# RDNA4上的MoE权重选型：

 - 小规模模型原生需要高精度(例如Qwen4-35B-A3B)，量化到fp4掉精度会比大模型更显著，选择FP8_blockscale对精度更友好；
 - 中大规模模型，支持mxfp4的动态反量化版本（权重加载阶段预处理为类似megamoe-gfx942中的fd2格式，激活灵活选用per-token或者per_1x128的FP8量化）
 - 可能可以进一步开发mega版本，融合PCIE通讯


# PCIE互联下通算融合可行性（例如megamoe） 

 - 理想路徑：PCIe P2P（Peer-to-Peer）直連
   - 原理： GPU 0 透過內建的 DMA（直接記憶體存取）引擎，經由 CPU 內部的 PCIe Root Complex（或主機板上的 PCIe Switch 晶片），直接將資料寫入 GPU 1/2/3 的顯存（VRAM），完全繞過系統主記憶體（System RAM）與 CPU 核心。
   - 頻寬表現： 在 PCIe 5.0 x16 下，單向理論頻寬高達 64 GB/s（雙向 128 GB/s）。
   - 硬體限制： 消費級顯示卡（如 RTX 4090 / 5090）在 NVIDIA 官方驅動層級常被限制或停用原生 PCIe P2P 支援；工作站專業卡（如 RTX PRO / Radeon PRO）則完整開放。

 - 降級路徑：SHM（Shared Memory / Host Memory Bounce）
   - 原理： 若硬體、驅動或 IOMMU 設定阻擋了 P2P，資料必須先從 GPU 0 複製到 CPU 的鎖頁記憶體（Pinned RAM），再由其他 GPU 從該記憶體讀取。
   -  效能影響： 資料多走一趟記憶體匯流排，延遲明顯增加，且會受限於 CPU 的記憶體通道頻寬（這也是推薦 WRX90 8通道或 EPYC 12通道的原因之一）。

無論走 P2P 還是 SHM，上層推論框架（如 SGLang、vLLM）皆透過 NCCL（NVIDIA）或 RCCL（AMD）自動偵測硬體拓撲並決定 All-Reduce 演算法：


## 工作站部署時的關鍵調校要點

在 WRX90 / TRX50 或 EPYC 平台上，若要讓 All-Reduce 發揮最大效能，必須留意以下系統層設定：
 - BIOS 中開啟 Above 4G Decoding 與 Resizable BAR： 這是讓所有 GPU 的完整顯存空間映射到 CPU 位址空間、使 P2P DMA 得以直接定址的必要前提。

 - 檢查 ACS（Access Control Services）設定： Linux 核心預設開啟 PCIe ACS，會強制所有 P2P 流量繞道 CPU 進行安全檢查，導致無法直接透過 PCIe Switch 或 Root Complex 直連。多卡工作站通常需在 BIOS 關閉 ACS 或透過腳本停用，才能解放 P2P 頻寬。

 - 多晶片（Chiplet / NUMA）跨 Die 延遲： Threadripper / EPYC 內部由多個 CCD 與 I/O Die 組成；在雙路（Dual-Socket）主機板上，跨 CPU 插槽（透過 Infinity Fabric / UPI）的 All-Reduce 延遲會大幅上升，因此單路高通道平台（如 WRX90 / 單路 EPYC）在多卡同步上比雙路伺服器更穩定。

 - 消費卡的 P2P 破解或 Custom Kernel 切換： 若在工作站上使用多張不支援原生 P2P 的消費卡（如 RTX 4090/5090），可透過社群開源的 open-gpu-kernel-modules P2P 補丁恢復直連能力，或在啟動 SGLang / vLLM 時根據實測延遲決定是否加上 --disable-custom-all-reduce 改走 NCCL SHM 路徑。


## CUDA Kernel 直接寫入遠端顯存的實際運作
在多卡 LLM 推論（例如 SGLang / vLLM 的 Custom All-Reduce）中，正是利用了 SM 直接寫入遠端顯存 的特性來壓低延遲：

 1. 取得遠端指標（IPC Handle）： GPU 1 分配一塊顯存緩衝區，透過 cudaIpcGetMemHandle() 產生控制代碼；GPU 0 透過 cudaIpcOpenMemHandle() 取得這塊遠端顯存的指標 float* remote_buf。

 2. Kernel 內直接寫入（Push 模式）： 在 CUDA Kernel 內部，執行緒完成局部矩陣運算後，直接執行對 remote_buf[idx] 的賦值操作。

 3. 跨卡記憶體一致性與同步：
    - 由於 PCIe 寫入屬於 Posted Transaction（非阻塞事務），GPU 0 發出寫入封包後就會繼續往下執行，不保證封包已抵達 GPU 1 顯存。
    -  因此，Kernel 必須在寫入完成後執行 __threadfence_system()（系統級記憶體屏障），確保所有發往 PCIe 的寫入請求已送出，接著再向 GPU 1 的狀態旗標位址寫入一個信號（Signal Flag）。
    - GPU 1 上的 Kernel 透過輪詢（Spin-wait）本地的信號旗標，一旦偵測到數值更新，便直接從本地顯存讀取剛收到的資料進行後續計算。

## 為什麼「寫入（Write）」遠比「讀取（Read）」快？

在實際撰寫或調校跨卡 P2P Kernel 時，業界一律採用 Push（GPU 0 主動寫入 GPU 1） 而非 Pull（GPU 1 主動讀取 GPU 0）：
 - PCIe Write 是單向的（Posted）： GPU 0 只要把寫入封包丟上 PCIe 匯流排就能繼續處理下一筆，可充分管線化（Pipelining）並跑滿頻寬。

 - PCIe Read 是雙向阻塞的（Non-Posted）： GPU 1 發出讀取請求後，必須等待請求封包跨越 PCIe 抵達 GPU 0、GPU 0 讀取本地顯存、再將資料封包（Completion TLP）回傳給 GPU 1。一來一回的往返延遲（Round-Trip Latency，約數百奈秒至微秒級）會嚴重卡死執行緒束（Warp）的執行效率。

## kernel视角跟XGMI的相似性
無論底層走的是 PCIe P2P 還是 xGMI（如 Instinct MI300X / Radeon PRO 雙卡橋接），對開發者與 ROCm / CUDA Kernel 來說，執行流程幾乎一致：

 - 統一實體位址映射： 遠端 GPU 的顯存都會透過頁表（Page Table）映射到發起端 GPU 可直接定址的系統實體位址空間（System Physical Address）。
 - Kernel 直接讀寫（Direct Load/Store）： 計算核心（SM 或 CU）只需取得遠端指標（透過 hipIpcOpenMemHandle 或 cudaIpcOpenMemHandle），就能在 Kernel 內部直接用 *remote_ptr = val 將資料推送（Push）到遠端顯存。
 - 同樣偏好 Push（寫入）而非 Pull（讀取）： 兩者都利用非阻塞寫入（Posted Write）來隱藏匯流排延遲，並在寫入後搭配系統級記憶體屏障（__threadfence_system()）與旗標輪詢（Spin-wait）來完成跨卡同步。


| **比較維度** | **PCIe P2P（標準工作站匯流排）** | **xGMI（AMD Infinity Fabric 專用互連）** |
|---|---|---|
| **實體通道與拓撲** | 必須經過主機板的 PCIe 插槽，經由 **CPU Root Complex** 或 **PCIe Switch** 轉發，容易受限於主板走線與共享頻寬。 | **點對點（Point-to-Point）直連通道**（如 OAM 基板上的全互連拓撲或獨立橋接器），完全繞開 PCIe 匯流排與 CPU。 |
| **傳輸協議與封包開銷** | 走標準 **PCIe TLP（事務層封包）**，封包標頭開銷較大，且受限於 PCIe 規範的 Max Payload Size（通常 256B 或 512B）。 | 走 AMD 專有的 **Infinity Fabric 協議（SDF）**，針對 GPU 記憶體事務與細粒度（Cacheline 級別）傳輸最佳化，協議開銷極低。 |
| **頻寬與延遲量級** | PCIe 5.0 x16 單向僅 **64 GB/s**（雙向 128 GB/s），且經過 Root Complex 轉發時延遲較高（微秒級）。 | 單卡總互連頻寬可達 **數百 GB/s**（例如 MI300X 單卡雙向達 896 GB/s），且為直連，延遲大幅低於 PCIe。 |
| **硬體原子操作與一致性** | 跨 PCIe 執行遠端原子操作（如 `atomicAdd`）效能極差，甚至在部分舊晶片組/BIOS 下不支援（需靠軟體模擬）。 | 原生支援高效能的**跨卡硬體原子操作（System-scope Atomics）**與更緊密的記憶體一致性模型。 |


