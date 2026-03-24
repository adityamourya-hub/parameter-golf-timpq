## Record: TIMPQ + BitNet (val_bpb: X.XXXX)

**val_bpb: X.XXXX** (sliding window stride=64, 3-seed mean) | **XX.XX MB** | 8×H100 SXM, ~600s

### Key Innovations

- **LeakyReLU²** activation (`MLP_LEAKY_SLOPE=0.5`): preserves negative gradient flow through the
  MLP while keeping the squaring non-linearity – same technique as the current SOTA entry
  (-0.003 BPB over relu²).
- **BitNet-style ternary linear layers** (`USE_TERNARY=1`): weights constrained to {-1, 0, +1}
  with a learned per-output-channel scale, dramatically improving parameter density under the 16 MB
  artifact cap.
- **TIMPQ mixed-precision post-training quantization** (`USE_TIMPQ=1`): topology-informed
  bit-width assignment; sensitive layers keep INT8, tolerant layers are dropped to INT2.
- **11 transformer layers** (up from the 9-layer baseline), enabled by the extra capacity
  freed by ternary weights.

### Improvements Over Baseline

| Change | Baseline | This | Expected impact |
|--------|----------|------|-----------------|
| Layers | 9 | 11 | -0.01X BPB |
| relu² → LeakyReLU²(0.5) | relu² | LeakyReLU² | -0.003 BPB |
| Ternary linear | INT6 | Ternary | -0.00X BPB |
| TIMPQ bit assignment | Uniform INT8 | Topology-aware | -0.00X BPB |

### Results (3 seeds)

| Seed | Steps | val_loss | Sliding BPB (s64) | Artifact |
|------|-------|----------|-------------------|----------|
| 1337 | XXXX  | X.XXXX   | X.XXXX            | XX.XX MB |
| 42   | XXXX  | X.XXXX   | X.XXXX            | XX.XX MB |
| 2024 | XXXX  | X.XXXX   | X.XXXX            | XX.XX MB |

**Mean: X.XXXX | Std: X.XXXX**

### Running end-to-end

The `run.sh` script handles everything from a fresh environment to trained artifacts:

```bash
# Full 8×H100 leaderboard run (3 seeds, TIMPQ enabled)
bash records/track_10min_16mb/2026-03-24_TIMPQ_BitNet_Template/run.sh

# Single-GPU smoke test (50 steps, no TIMPQ calibration)
N_GPUS=1 SMOKE=1 \
bash records/track_10min_16mb/2026-03-24_TIMPQ_BitNet_Template/run.sh
```

Outputs land in `records/track_10min_16mb/2026-03-24_TIMPQ_BitNet_Template/logs/`.

#### Manual one-liner (single seed, single GPU)

```bash
cd records/track_10min_16mb/2026-03-24_TIMPQ_BitNet_Template
RUN_ID=timpq_bitnet_s1337 \
SEED=1337 \
NUM_LAYERS=11 \
MLP_LEAKY_SLOPE=0.5 \
USE_TERNARY=1 \
USE_TIMPQ=1 \
TIMPQ_CALIB_SENTENCES=200 \
TIMPQ_PERTURBATIONS=5 \
TIMPQ_PERTURB_SCALE=0.01 \
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

### Hyperparameter reference

| Variable | Default | Description |
|----------|---------|-------------|
| `NUM_LAYERS` | 11 | Transformer depth |
| `MLP_LEAKY_SLOPE` | 0.5 | Negative slope for LeakyReLU²; set 0 for relu² |
| `USE_TERNARY` | 0 | Enable BitNet ternary linear layers |
| `USE_TIMPQ` | 0 | Enable topology-informed mixed-precision PTQ |
| `TIMPQ_CALIB_SENTENCES` | 200 | Calibration batch size (sequences) |
| `TIMPQ_PERTURBATIONS` | 5 | Weight perturbations per layer for sensitivity |
| `TIMPQ_PERTURB_SCALE` | 0.01 | Noise magnitude for sensitivity probing |
| `WARMDOWN_ITERS` | 2000 | LR warmdown window |

### TIMPQ Bit-Width Assignment

- INT8: [X] layers ([X]%)
- INT6: [X] layers ([X]%)
- INT4: [X] layers ([X]%)
- INT2: [X] layers ([X]%)

Calibration: 200 FineWeb sentences, 5 perturbations per layer, Ripser maxdim=1.

### Reproducibility

- All three seeds produce artifacts under 16 MB after zlib-9 compression.
- TIMPQ calibration is deterministic with fixed RNG seeds.

### Notes

This folder is a template. Replace placeholders with measured values before submission.

Run the status checker at any time to see what still needs to be filled in:

```bash
python analyze_status.py
```

The script exits with code 0 when the submission is complete and code 1 when placeholders remain.
