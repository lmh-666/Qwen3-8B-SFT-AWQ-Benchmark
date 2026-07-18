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
