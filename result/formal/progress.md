# Formal Experiment Progress

Updated: 2026-07-18 13:26:26

## Completed

- Prepared 1000 training samples.
- Prepared 100 validation samples.
- Prepared 128 AWQ calibration samples.
- Completed one-epoch formal LoRA training.
- Selected checkpoint-60 as the best checkpoint.
- Merged the formal LoRA adapter into an independent model.
- Verified formal merged-model inference.

## Training Metrics

| Metric | Value |
|---|---:|
| Train loss | 1.404 |
| Eval loss | 1.430 |
| Eval token accuracy | 0.6601 |
| Training steps | 63 |
| Peak training VRAM | 20.18 GiB |
| Training time | 8 min 34 sec |
| Best checkpoint | checkpoint-60 |

## Artifacts

```text
167M	artifacts/formal-lora-adapter
16G	quantize/formal-merged
1001M	train/formal_output
784K	data/processed/formal_train_1000.jsonl
72K	data/processed/formal_validation_100.jsonl
100K	data/processed/formal_awq_calibration_128.jsonl
```

## Next Step

- Quantize quantize/formal-merged with 128 calibration samples.
- Save output to quantize/formal-awq-int4.
- Run formal quality regression and serving benchmark.
