# Model Artifact Sizes

| Model | Disk Size | Relative Size | Reduction |
|---|---:|---:|---:|
| LoRA merged BF16 | 16.0 GB | 1.00x | Baseline |
| AWQ-INT4 | 5.7 GB | 0.36x | 64.4% |

AWQ-INT4 reduces the on-disk model artifact from approximately 16.0 GB
to 5.7 GB, corresponding to a 2.81x compression ratio and a 64.4%
storage reduction.
