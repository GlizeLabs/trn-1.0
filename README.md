# TRN vs Transformer: Experimental Validation

## Overview

This project implements and runs 10 experiments to validate the Topological Resonance Network (TRN) architecture against traditional Transformers. The experiments follow a rigorous scientific protocol designed to fail cheaply and quickly.

## Project Structure

```
trn_experiments/
├── Cargo.toml           # Project configuration
├── src/
│   ├── main.rs          # Experiment runner
│   ├── sdr.rs           # Sparse Distributed Representation library
│   ├── trn.rs           # TRN implementation
│   └── transformer.rs   # Transformer baseline (BERT-tiny)
├── results/
│   ├── RESULTS_SUMMARY.md          # Complete results overview
│   ├── Experiment_0_Budget.md      # Budget equalization
│   ├── Experiment_1_XOR.md         # XOR nonlinear separability
│   ├── Experiment_2_Gradient_Alignment.md  # Gradient alignment
│   ├── Experiment_3_Sequence_Tasks.md      # Sequence tasks
│   ├── Experiment_4_Text_Classification.md # Text classification
│   ├── Experiment_5_Compositional.md       # Compositional generalization
│   ├── Experiment_6_Scaling.md            # Scaling curves
│   ├── Experiment_7_Ablation_Fatigue.md   # Fatigue ablation
│   ├── Experiment_8_Ablation_Segmentation.md  # Segmentation ablation
│   └── Experiment_9_Efficiency.md         # Efficiency comparison
└── TRN_english.md       # Original TRN specification
```

## Quick Start

```bash
# Build the project
cargo build --release

# Run all experiments
cargo run --release

# Run tests
cargo test
```

## Experiments

| # | Experiment | Purpose | Result |
|---|------------|---------|--------|
| 0 | Budget Equalization | Ensure fair comparison | ✓ PASS |
| 1 | XOR Separability | Minimum viability gate | ✗ FAIL |
| 2 | Gradient Alignment | Diagnose learning mechanism | ✓ PASS |
| 3 | Sequence Tasks | Test binding/bundling | ✓ MIXED |
| 4 | Text Classification | Real-world performance | ✓ PARTIAL |
| 5 | Compositional Generalization | Test true generalization | ✓ PROMISING |
| 6 | Scaling Curves | Test scaling behavior | ✗ CONCLUSIVE |
| 7 | Ablation: Fatigue | Test core mechanism | ? INCONCLUSIVE |
| 8 | Ablation: Segmentation | Test Appendix A | ? INCONCLUSIVE |
| 9 | Efficiency Comparison | Test efficiency advantage | ✓ PASS |

## Key Findings

### TRN Strengths
- **24-58× more efficient** than Transformers
- **100% accuracy** on sequence copy tasks
- **Perfect generalization** on simple compositional tasks
- **High gradient alignment** (>0.99)

### TRN Weaknesses
- **Fails on XOR** (50% = random chance)
- **Logarithmic scaling** vs Transformer's power law
- **3-9% accuracy gap** on text classification
- **No significant effect** from fatigue or segmentation mechanisms

### Verdict
TRN is **not a Transformer killer** but has a **legitimate niche** in efficiency-critical applications:
- Edge deployment (microcontrollers, IoT)
- Real-time systems (sub-millisecond inference)
- Battery-powered devices (10× less energy)

## Configuration

Default parameters (reduced from paper for feasibility):
- D = 10,000 (paper: 1,000,000)
- W = 500 (paper: 20,000)
- K = 5 (context window)
- Sparsity: 5% (paper: 2%)

## Dependencies

- `rand` — Random number generation
- `rayon` — Parallel computation
- `csv` — Data export
- `serde` — Serialization
- `plotters` — Visualization

## Citation

```
Glize Labs Research Team (2026).
TRN vs Transformer: Experimental Validation of Topological Resonance Networks.
```
