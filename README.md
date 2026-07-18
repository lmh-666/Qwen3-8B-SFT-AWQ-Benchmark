# Qwen3-8B LoRA + AWQ + vLLM Benchmark

## 项目简介

本项目构建 Qwen3-8B 从中文指令数据处理、LoRA 微调、权重合并、AWQ-INT4 量化到 vLLM 部署与评测的完整工程流程。

项目重点是分析参数高效微调、模型量化、推理吞吐、服务延迟、显存使用与质量回归之间的工程权衡。

## 技术栈

- 基础模型：Qwen3-8B-Base
- GPU：NVIDIA GeForce RTX 4090
- 微调：MS-SWIFT + LoRA
- 量化：LLM Compressor + AWQ W4A16
- 推理：vLLM
- 评测：lm-eval、CEval、Wikitext
- 精度：BF16 / INT4

## 项目流程

1. 清洗中文指令数据并转换为 ChatML messages JSONL
2. 使用 LoRA 完成参数高效微调
3. 选择最佳 checkpoint 并合并 LoRA adapter
4. 使用 128 条训练样本完成 AWQ W4A16 校准
5. 使用 vLLM 部署 Merged BF16 与 AWQ-INT4
6. 测试并发 1、2、4、8、16 下的 TTFT、TPOT 和吞吐
7. 使用 CEval 和 Wikitext 评估量化质量回归

## 数据集

- 正式训练集：1000 条
- 验证集：100 条
- AWQ 校准集：128 条
- 数据格式：ChatML messages JSONL
- 数据来源：AI-ModelScope/alpaca-gpt4-data-zh
- 数据许可：CC BY-NC 4.0

## 核心结果

| 指标 | 结果 |
|---|---:|
| LoRA 可训练参数 | 约 21.82M |
| LoRA 可训练参数比例 | 约 0.266% |
| 正式训练时间 | 8 分 34 秒 |
| 训练峰值显存 | 20.18 GiB |
| Train loss | 1.404 |
| Eval loss | 1.430 |
| Merged BF16 大小 | 16 GB |
| AWQ-INT4 大小 | 5.7 GB |
| 存储缩减 | 约 64.4% |
| 压缩比 | 约 2.81x |

## 正式训练结果

### Formal LoRA Training Result

| Item | Value |
|---|---:|
| Base model | Qwen3-8B-Base |
| Training samples | 1000 |
| Validation samples | 100 |
| Epochs | 1 |
| Optimizer steps | 63 |
| Train loss | 1.404 |
| Eval loss | 1.430 |
| Eval token accuracy | 0.6601 |
| Peak training VRAM | 20.18 GiB |
| Training time | 8 min 34 sec |
| Best checkpoint | checkpoint-60 |
| Final checkpoint | checkpoint-63 |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| Max sequence length | 512 |
| Precision | BF16 |

## 正式量化结果

### Formal AWQ Quantization Result

| Item | Value |
|---|---:|
| Input model | quantize/formal-merged |
| Output model | quantize/formal-awq-int4 |
| Input size | 16 GB |
| Output size | 5.7 GB |
| Weight bits | 4 |
| Group size | 128 |
| Symmetric | true |
| Quantization method | compressed-tensors |
| Quantization status | compressed |
| Ignored module | lm_head |
| Calibration samples | 128 |
| Storage reduction | approximately 64.4% |
| Compression ratio | approximately 2.81x |

## 正式性能测试

### Formal Serving Benchmark

| Model | C | Success | Failed | Req/s | Output tok/s | TTFT ms | TPOT ms | ITL ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Formal Merged BF16 | 1 | 100 | 0 | 0.45 | 57.08 | 83.79 | 16.99 | 16.86 |
| Formal Merged BF16 | 2 | 100 | 0 | 0.84 | 107.22 | 107.05 | 17.95 | 17.81 |
| Formal Merged BF16 | 4 | 100 | 0 | 1.59 | 203.52 | 190.90 | 18.30 | 18.16 |
| Formal Merged BF16 | 8 | 100 | 0 | 2.80 | 357.89 | 297.57 | 19.40 | 19.24 |
| Formal Merged BF16 | 16 | 100 | 0 | 4.57 | 584.49 | 465.69 | 21.57 | 21.40 |
| Formal AWQ-INT4 | 1 | 100 | 0 | 1.11 | 141.67 | 74.75 | 6.52 | 6.47 |
| Formal AWQ-INT4 | 2 | 100 | 0 | 2.22 | 283.99 | 50.89 | 6.69 | 6.64 |
| Formal AWQ-INT4 | 4 | 100 | 0 | 4.27 | 546.75 | 57.99 | 6.91 | 6.86 |
| Formal AWQ-INT4 | 8 | 100 | 0 | 7.76 | 992.71 | 67.31 | 7.29 | 7.24 |
| Formal AWQ-INT4 | 16 | 100 | 0 | 13.03 | 1668.14 | 79.79 | 8.18 | 8.12 |

## 正式质量评测

### Formal Quality Evaluation

| Model | CEval Acc | Wikitext Word PPL | Bits/byte |
|---|---:|---:|---:|
| Base | 0.8232 | 10.9598 | 0.6459 |
| Merged BF16 | 0.8239 | 10.9766 | 0.6464 |
| AWQ-INT4 | 0.7897 | 11.7059 | 0.6637 |

## Analysis

- LoRA merged BF16 versus Base CEval change: +0.07 percentage points.
- AWQ versus Merged BF16 CEval change: -3.42 percentage points (-4.15% relative).
- AWQ Wikitext bits/byte change: +2.68%.
- AWQ Wikitext word perplexity change: +6.64%.

LoRA preserves the evaluated CEval performance, while AWQ-INT4 provides substantial storage and throughput gains with a measurable quality regression.

## 结果图表

### Output Throughput

![Output Throughput](result/formal/figures/throughput.png)

### Time to First Token

![TTFT](result/formal/figures/ttft.png)

### Time per Output Token

![TPOT](result/formal/figures/tpot.png)

### CEval Quality

![CEval](result/formal/figures/ceval.png)

## 主要结论

- LoRA 微调后 CEval 从 82.32% 变为 82.39%，整体基本持平。
- AWQ-INT4 将模型文件从 16 GB 压缩到 5.7 GB，缩减约 64.4%。
- 在当前 RTX 4090 与 vLLM 环境下，AWQ 获得了明显的吞吐提升。
- AWQ 相对 Merged BF16 的 CEval 从 82.39% 下降至 78.97%，下降 3.42 个百分点。
- 量化取得存储和吞吐收益的同时，也带来了可测量的质量回归。
- 相同 `gpu-memory-utilization=0.90` 下，AWQ 节省的权重空间会被 vLLM 用于更多 KV Cache，因此两者总显存接近。

## 项目说明

本项目基于现有框架完成端到端复现、部署和性能分析，不宣称自行实现 LoRA、AWQ 或 PagedAttention 算法。

完整正式实验报告见：[Formal Experiment Report](result/formal/final-report.md)。

环境依赖版本见 `environment/`，正式数据处理、量化、评测和绘图脚本见 `scripts/` 与 `quantize/`。
