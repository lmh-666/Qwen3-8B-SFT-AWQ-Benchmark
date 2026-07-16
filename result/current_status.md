# Current Status

## Completed

- Verified RTX 4090 environment.
- Verified Qwen3-8B-Base model files.
- Verified 10-sample JSONL smoke dataset.
- Finished 2-step LoRA smoke test.
- Finished 10-step LoRA smoke training.
- Verified inference with base model + LoRA adapter.

## Key Numbers

- Base model: Qwen3-8B-Base
- Total params: about 8.212B
- LoRA trainable params: 21.8235M
- Trainable ratio: 0.2657%
- Peak training memory: about 15.85 GiB
- Smoke train loss: about 2.973
- GPU: NVIDIA GeForce RTX 4090
- BF16: supported

## Blocked

LoRA merge failed because `/root/autodl-tmp` had insufficient disk space.

Next steps after disk expansion:

1. Merge LoRA weights.
2. Run merged model inference.
3. Run INT8 quantization.
4. Run AWQ-INT4 quantization.
5. Run vLLM benchmark.
6. Generate final comparison tables.
