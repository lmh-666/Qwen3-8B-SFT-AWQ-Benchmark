# Qwen3-8B Formal Experiment Report

## Training

# Formal LoRA Training Result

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

## Quantization

# Formal AWQ Quantization Result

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

## Serving Benchmark

# Formal Serving Benchmark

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

## Quality Evaluation

# Formal Quality Evaluation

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

## Figures

### Throughput


### TTFT


### TPOT


### CEval


## Conclusion

LoRA preserved the evaluated CEval performance relative to the base model.

AWQ-INT4 reduced the model artifact from approximately 16 GB to 5.7 GB and improved serving throughput, while introducing a measurable quality regression.

The results demonstrate the trade-off among model size, serving throughput, latency, and evaluation quality.
