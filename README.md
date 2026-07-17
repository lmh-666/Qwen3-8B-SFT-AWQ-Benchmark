# Qwen3-8B LoRA + AWQ Benchmark

## 项目简介

本项目完成 Qwen3-8B 从 LoRA 微调、权重合并、AWQ-INT4 量化到 vLLM 推理性能测试的完整工程流程。

主要评测指标包括 TTFT、TPOT、输出吞吐、并发性能、模型大小和服务显存。

## 技术栈

- 模型：Qwen3-8B-Base
- GPU：NVIDIA RTX 4090
- 微调：MS-SWIFT + LoRA
- 量化：LLM Compressor + AWQ W4A16
- 推理：vLLM
- 精度：BF16 / INT4

## 项目流程

1. 中文指令数据清洗与 JSONL 格式转换
2. LoRA 参数高效微调
3. 合并 LoRA adapter 与基础模型
4. AWQ W4A16 权重量化
5. 使用 vLLM 部署 BF16 与 AWQ 模型
6. 对比延迟、吞吐、并发和显存表现

## 数据集

- 正式训练集：1000 条
- 验证集：100 条
- AWQ 校准集：128 条
- 数据格式：ChatML messages JSONL

当前已有性能数据来自 smoke test；正式数据训练与质量评测将在后续补充。

## 模型大小

| 模型 | 大小 |
|---|---:|
| Merged BF16 | 16 GB |
| AWQ-INT4 | 5.7 GB |

AWQ 将模型文件缩小约 64.4%，压缩比约 2.81 倍。

## 性能结果

| Model | C | Success | Failed | Req/s | Output tok/s | TTFT ms | TPOT ms | ITL ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| merged | 1 | 20 | 0 | 0.45 | 56.97 | 89.27 | 16.98 | 16.85 |
| merged | 2 | 20 | 0 | 0.87 | 110.88 | 53.15 | 17.75 | 17.61 |
| merged | 4 | 40 | 0 | 1.64 | 209.60 | 128.35 | 18.22 | 18.07 |
| merged | 8 | 80 | 0 | 3.07 | 392.80 | 178.83 | 19.09 | 18.94 |
| merged | 16 | 160 | 0 | 4.94 | 631.80 | 494.65 | 21.59 | 21.42 |
| awq | 1 | 20 | 0 | 1.10 | 140.94 | 80.16 | 6.52 | 6.46 |
| awq | 2 | 20 | 0 | 2.22 | 284.46 | 51.24 | 6.68 | 6.62 |
| awq | 4 | 40 | 0 | 3.92 | 501.33 | 128.48 | 7.02 | 6.97 |
| awq | 8 | 80 | 0 | 6.81 | 871.34 | 200.43 | 7.66 | 7.61 |
| awq | 16 | 160 | 0 | 10.79 | 1381.52 | 279.22 | 9.44 | 9.38 |

## 显存结果

# Serving VRAM Results

| Model | Workload | Peak VRAM MiB | Peak VRAM GiB |
|---|---|---:|---:|
| Merged BF16 | 512 input / 128 output / C16 | 23189 | 22.65 |
| AWQ-INT4 | 512 input / 128 output / C16 | 23261 | 22.72 |

## Interpretation

Both services were started with `--gpu-memory-utilization 0.90`.
vLLM uses the configured GPU-memory budget for model weights, CUDA
runtime state, execution workspaces, and KV cache allocation.

Therefore, AWQ-INT4 does not necessarily show lower total process VRAM
under the same utilization budget. The memory saved by compressed
weights can be reassigned to KV cache capacity. The observed difference
between 22.65 GiB and 22.72 GiB is treated as runtime variation rather
than evidence that AWQ consumes more model memory.

The directly observed storage reduction is:

- Merged BF16: 16.0 GB
- AWQ-INT4: 5.7 GB
- Storage reduction: approximately 64.4%
- Compression ratio: approximately 2.81x

## 当前结论

- AWQ-INT4 将模型文件从 16 GB 缩小到 5.7 GB。
- 在当前 RTX 4090 和 vLLM 环境中，AWQ 的输出吞吐高于 BF16。
- 并发 1 时，AWQ 输出吞吐约为 BF16 的 2.47 倍。
- 并发 16 时，AWQ 输出吞吐约为 BF16 的 2.19 倍。
- 相同显存预算下，AWQ 节省的权重空间可用于更多 KV Cache。

## 说明

本项目基于现有框架完成端到端复现、部署和性能分析，不宣称自行实现 LoRA、AWQ 或 PagedAttention 算法。

正式 LoRA 训练和质量回归评测完成后，将更新最终结果。
