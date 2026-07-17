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
