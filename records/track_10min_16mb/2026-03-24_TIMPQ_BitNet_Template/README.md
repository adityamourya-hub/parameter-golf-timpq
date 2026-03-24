## Record: TIMPQ + BitNet (val_bpb: X.XXXX)

**val_bpb: X.XXXX** (sliding window stride=64, 3-seed mean) | **XX.XX MB** | [Hardware], [Time]s

### Key Innovations

- BitNet-style ternary linear layers (`USE_TERNARY=1`) to increase parameter density.
- TIMPQ mixed-precision post-training quantization (`USE_TIMPQ=1`) using topological sensitivity.
- Custom tokenizer (FineWeb-specific BPE) to improve bytes-per-token.

### Improvements Over Baseline

| Change | Baseline | This | Impact |
|--------|----------|------|--------|
| Ternary linear | INT6 | Ternary | -0.00XX BPB |
| TIMPQ bit assignment | Uniform | Topology-aware | -0.00XX BPB |
| Custom tokenizer | Standard | FineWeb BPE | -0.00XX BPB |

### Results (3 seeds)

| Seed | Steps | val_loss | Sliding BPB (s64) | Artifact |
|------|-------|----------|-------------------|----------|
| 1337 | XXXX  | X.XXXX   | X.XXXX            | XX.XX MB |
| 42   | XXXX  | X.XXXX   | X.XXXX            | XX.XX MB |
| 2024 | XXXX  | X.XXXX   | X.XXXX            | XX.XX MB |

**Mean: X.XXXX | Std: X.XXXX**

### Run Command

```bash
RUN_ID=record_timpq_bitnet \
USE_TERNARY=1 \
USE_TIMPQ=1 \
TIMPQ_CALIB_SENTENCES=200 \
TIMPQ_PERTURBATIONS=5 \
TIMPQ_PERTURB_SCALE=0.01 \
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

### TIMPQ Bit-Width Assignment

- INT8: [X] layers ([X]%)
- INT6: [X] layers ([X]%)
- INT4: [X] layers ([X]%)
- INT2: [X] layers ([X]%)

Calibration: [X] FineWeb sentences, [X] perturbations per layer, Ripser maxdim=1

### Reproducibility

- All three seeds produce artifacts under 16MB after zstd-22.
- TIMPQ calibration is deterministic with fixed RNG seeds.

### Notes

This folder is a template. Replace placeholders with measured values before submission.

Run the status checker at any time to see what still needs to be filled in:

```bash
python analyze_status.py
```

The script exits with code 0 when the submission is complete and code 1 when placeholders remain.
